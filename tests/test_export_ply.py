# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Export compensated Gaussian colors without clipping their SH coefficients."""

import numpy as np
import pytest
import torch

pcu = pytest.importorskip("point_cloud_utils")

from instant_nurec.predict.export_ply import PLYExportGaussians
from instant_nurec.utils.gaussians.utils import C0


@pytest.mark.parametrize("include_attributes", [False, True])
def test_export_preserves_out_of_range_compensated_rgb(tmp_path, include_attributes):
    rgb = torch.tensor([[-.1, .5, 1.2], [.2, -.05, 1.05]])
    path = tmp_path / "compensated.ply"
    road_mask = torch.tensor([1, 0], dtype=torch.uint8)
    sky_mask = torch.tensor([0., 1.])
    normals = torch.tensor([[0., 0., 1.], [-1., 0., 0.]])
    PLYExportGaussians(
        positions=torch.tensor([[0., 0., 1.], [1., 0., 1.]]),
        rotations=torch.tensor([[1., 0., 0., 0.]]).repeat(2, 1),
        scales=torch.full((2, 3), .1),
        densities=torch.full((2, 1), .5),
        rgb=rgb,
        road_mask=road_mask if include_attributes else None,
        sky_mask=sky_mask if include_attributes else None,
        normals=normals if include_attributes else None,
    ).export(path)
    mesh = pcu.TriangleMesh(str(path))
    coefficients = np.stack([mesh.vertex_data.custom_attributes[f"f_dc_{i}"] for i in range(3)], axis=-1)
    np.testing.assert_allclose(coefficients * C0 + .5, rgb.numpy(), rtol=1e-5, atol=1e-7)
    # PLY's byte-valued display colors have one quantization step of tolerance.
    np.testing.assert_allclose(mesh.vertex_data.colors[:, :3] / 255., rgb.clamp(0, 1).numpy(), atol=1/255.)
    if include_attributes:
        np.testing.assert_array_equal(mesh.vertex_data.custom_attributes["road_mask"], road_mask.numpy())
        np.testing.assert_array_equal(mesh.vertex_data.custom_attributes["sky_mask"], sky_mask.numpy())
        np.testing.assert_allclose(mesh.vertex_data.normals, normals.numpy())
