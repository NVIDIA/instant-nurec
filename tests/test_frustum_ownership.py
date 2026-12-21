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

"""Nonlinear frustum regression tests."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ncore.data import (
    BivariateWindshieldModelParameters,
    FThetaCameraModelParameters,
    OpenCVPinholeCameraModelParameters,
    ReferencePolynomial,
    ShutterType,
)
from ncore.sensors import CameraModel

from instant_nurec.predict.primitive_merge import CameraFrustum, build_world_camera_frustums, compute_frustum_ownership_mask
from instant_nurec.utils.sensors.ncore_sensors_converters import CameraModelConverter, DynamicPose, Pose
from instant_nurec.utils.sensors.ray_gen import camera_rays_to_image_points, image_points_to_world_rays_shutter_pose


def actual_ftheta_parameters():
    """Measured PA-front FTheta calibration."""
    return FThetaCameraModelParameters(
        resolution=np.array([784, 448], dtype=np.uint64),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
        external_distortion_parameters=None,
        principal_point=np.array([390.01409912109375, 311.459716796875], dtype=np.float32),
        reference_poly=FThetaCameraModelParameters.PolynomialType.PIXELDIST_TO_ANGLE,
        pixeldist_to_angle_poly=np.array([0, .0025516701862215996, 2.0053894544957984e-8,
                                        -6.270448049683353e-11, 1.2322441244466686e-12, -7.494588810162228e-16], dtype=np.float32),
        angle_to_pixeldist_poly=np.array([0, 391.8413391113281, -.7413339614868164,
                                         .47953516244888306, -11.048978805541992, 3.551039457321167], dtype=np.float32),
        max_angle=1.3477432483900214,
        linear_cde=np.array([1, 0, 0], dtype=np.float32),
    )


def frustum(parameters, *, poses=None):
    return CameraFrustum(
        camera_model=CameraModel.from_parameters(parameters, device="cpu"),
        poses_T_startend=torch.eye(4).repeat(2, 1, 1) if poses is None else poses,
    )


def legacy_corner_contains(view, positions):
    """Original corner approximation for comparison."""
    pose = torch.linalg.inv(view.poses_T_startend[1])
    local = positions @ pose[:3, :3].T + pose[:3, 3]
    local = local / local[:, 2:].abs()
    w, h = view.camera_model.resolution.tolist()
    corners = view.camera_model.pixels_to_camera_rays(torch.tensor([[0, 0], [w, h]], dtype=torch.int32))
    corners = corners / corners[:, 2:]
    return ((local[:, 2] > 0) & (local[:, :2] >= corners[0, :2]).all(dim=1)
            & (local[:, :2] <= corners[1, :2]).all(dim=1))


def test_actual_bridge_point_false_positive_is_rejected_by_default():
    parameters = actual_ftheta_parameters()
    # Deleted bridge point, projected outside chunk2's image.
    pixels = torch.tensor([[145.9319610595703, -88.70303344726562]])
    view = frustum(parameters)
    rays = view.camera_model.image_points_to_camera_rays(pixels)
    assert legacy_corner_contains(view, rays).tolist() == [True]
    assert view.in_frustum(rays).tolist() == [False]


def test_exact_projection_recovers_visible_top_right_rays_outside_legacy_rectangle():
    parameters = actual_ftheta_parameters()
    view = frustum(parameters)
    rays = view.camera_model.image_points_to_camera_rays(torch.tensor([[780.5, 10.5]]))
    assert legacy_corner_contains(view, rays).tolist() == [False]
    assert view.in_frustum(rays).tolist() == [True]


def test_rolling_competitor_cannot_claim_point_outside_midpoint_frustum():
    parameters = actual_ftheta_parameters()
    stationary = frustum(parameters)
    point = stationary.camera_model.image_points_to_camera_rays(torch.tensor([[780.5, 10.5]])) * 10
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[0, 0, 3] = -1.
    moving = frustum(parameters, poses=poses)

    source_poses = torch.eye(4).repeat(2, 1, 1)
    source_poses[:, :3, 3] = point[0] - torch.tensor([0., 0., 30.])
    source = frustum(parameters, poses=source_poses)
    assert not compute_frustum_ownership_mask(0, point, [[source], [stationary]], 5.).item()
    assert compute_frustum_ownership_mask(0, point, [[source], [moving]], 5.).item()


@pytest.mark.parametrize("shutter", [
    ShutterType.ROLLING_TOP_TO_BOTTOM, ShutterType.ROLLING_BOTTOM_TO_TOP,
    ShutterType.ROLLING_LEFT_TO_RIGHT, ShutterType.ROLLING_RIGHT_TO_LEFT,
])
def test_rolling_shutter_uses_midpoint_for_coverage_and_end_for_distance(shutter):
    parameters = replace(actual_ftheta_parameters(), shutter_type=shutter)
    poses = torch.eye(4).repeat(2, 1, 1)
    # Opposite rotations about Z give an identity midpoint rotation.
    poses[0, :2, :2] = torch.tensor([[.8, -.6], [.6, .8]])
    poses[1, :2, :2] = poses[0, :2, :2].T
    poses[:, 0, 3] = torch.tensor([1., 3.])
    view = frustum(parameters, poses=poses)
    pixels = torch.tensor([[.5, 220.5], [783.5, 220.5], [-1., 220.5], [785., 220.5]])
    points = view.camera_model.image_points_to_camera_rays(pixels) * 10 + torch.tensor([2., 0., 0.])
    assert view.in_frustum(points).tolist() == [True, True, False, False]
    torch.testing.assert_close(view.distance_to_center(points), (points - poses[1, :3, 3]).norm(dim=1))


def test_global_shutter_checks_end_pose_and_invalid_or_zero_center_rays():
    parameters = replace(actual_ftheta_parameters(), shutter_type=ShutterType.GLOBAL)
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, :3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    poses[1, :3, 3] = torch.tensor([10., 20., 30.])
    view = frustum(parameters, poses=poses)
    rays = view.camera_model.image_points_to_camera_rays(torch.tensor([[390.5, 311.5], [780.5, 10.5], [146., -89.]]))
    world = (rays * 10) @ poses[1, :3, :3].T + poses[1, :3, 3]
    assert view.in_frustum(world).tolist() == [True, True, False]
    invalid = torch.stack([poses[1, :3, 3], torch.full((3,), float('nan')), torch.full((3,), float('inf'))])
    assert not view.in_frustum(invalid).any()
    assert view.in_frustum(torch.empty(0, 3)).shape == (0,)


def test_exact_uses_camera_angular_domain_for_wide_fisheye_rays():
    parameters = replace(actual_ftheta_parameters(),
                         resolution=np.array([400, 400], dtype=np.uint64),
                         principal_point=np.array([199.5, 199.5], dtype=np.float32),
                         pixeldist_to_angle_poly=np.array([0, 1/75, 0, 0, 0, 0], dtype=np.float32),
                         angle_to_pixeldist_poly=np.array([0, 75, 0, 0, 0, 0], dtype=np.float32), max_angle=2.2)
    angle = torch.tensor(1.8)
    ray = torch.tensor([[torch.sin(angle), 0., torch.cos(angle)]])
    assert ray[0, 2] < 0
    assert frustum(parameters).in_frustum(ray).tolist() == [True]


@pytest.mark.parametrize("distortion", ["none", "radial", "tangential", "thin_prism", "external"])
def test_pinhole_dispatch_retains_fast_test_only_without_distortion(distortion):
    external_distortion = None
    if distortion == "external":
        external_distortion = BivariateWindshieldModelParameters(
            reference_poly=ReferencePolynomial.FORWARD,
            horizontal_poly=np.array([0, 1, 0], dtype=np.float32),
            vertical_poly=np.array([0, 0, 1], dtype=np.float32),
            horizontal_poly_inverse=np.array([0, 1, 0], dtype=np.float32),
            vertical_poly_inverse=np.array([0, 0, 1], dtype=np.float32),
        )
    parameters = OpenCVPinholeCameraModelParameters(
        resolution=np.array([640, 480], dtype=np.uint64), shutter_type=ShutterType.GLOBAL,
        external_distortion_parameters=external_distortion,
        principal_point=np.array([320, 240], dtype=np.float32),
        focal_length=np.array([400, 400], dtype=np.float32),
        radial_coeffs=np.array([.1 if distortion == "radial" else 0, 0, 0, 0, 0, 0], dtype=np.float32),
        tangential_coeffs=np.array([.01 if distortion == "tangential" else 0, 0], dtype=np.float32),
        thin_prism_coeffs=np.array([.01 if distortion == "thin_prism" else 0, 0, 0, 0], dtype=np.float32),
    )
    view = frustum(parameters)
    assert view._use_exact_projection is (distortion != "none")
    points = torch.tensor([[0., 0., 10.], [0., 0., -10.], [50., 50., 1.]])
    assert view.in_frustum(points).tolist() == [True, False, False]
    if distortion == "none":
        assert torch.equal(view.in_frustum(points), legacy_corner_contains(view, points))


@pytest.fixture(params=[
    ((640, 480), (320, 240), (400, 400)),
    ((640, 480), (213.25, 301.75), (512, 256)),
    ((1024, 512), (512, 256), (256, 128)),
], ids=["centered", "off_center", "wide"])
def pinhole_parameters(request):
    resolution, principal_point, focal_length = request.param
    return OpenCVPinholeCameraModelParameters(
        resolution=np.array(resolution, dtype=np.uint64), shutter_type=ShutterType.GLOBAL,
        external_distortion_parameters=None,
        principal_point=np.array(principal_point, dtype=np.float32),
        focal_length=np.array(focal_length, dtype=np.float32),
        radial_coeffs=np.zeros(6, dtype=np.float32),
        tangential_coeffs=np.zeros(2, dtype=np.float32), thin_prism_coeffs=np.zeros(4, dtype=np.float32),
    )


def test_rolling_pinhole_keeps_source_when_row_iteration_would_oscillate(pinhole_parameters):
    parameters = replace(pinhole_parameters, shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM)
    width, height = parameters.resolution.tolist()
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[0, 1, 3] = -.6
    source = frustum(parameters, poses=poses)

    # For the centered camera, iteration visits 120, 300, 210, 255 and misses row 240.
    row = height // 2
    pixel = torch.tensor([[width / 2 + .5, row + .5]])
    ray = source.camera_model.image_points_to_camera_rays(pixel)
    center = torch.lerp(poses[0, :3, 3], poses[1, :3, 3], row / (height - 1))
    point = center + ray / ray[:, 2:]
    other_poses = torch.eye(4).repeat(2, 1, 1)
    other_poses[:, :3, 3] = point[0] - torch.tensor([0., 0., 10.])
    other = frustum(parameters, poses=other_poses)
    assert other.in_frustum(point).item()
    assert compute_frustum_ownership_mask(0, point, [[source], [other]], 5.).item()


@pytest.mark.parametrize("depth", [.125, 8., 1024.])
def test_fast_pinhole_matches_exact_near_all_edges_and_corners(pinhole_parameters, depth):
    view = frustum(pinhole_parameters)
    w, h = pinhole_parameters.resolution.tolist()
    x = torch.tensor([-.75, -.25, .25, .5, w / 2, w - .5, w - .25, w + .25, w + .75])
    y = torch.tensor([-.75, -.25, .25, .5, h / 2, h - .5, h - .25, h + .25, h + .75])
    pixels = torch.cartesian_prod(x, y)
    xy = (pixels - view.camera_model.principal_point) / view.camera_model.focal_length
    points = torch.cat([xy, torch.ones(len(xy), 1)], dim=1) * depth
    expected = ((pixels >= 0) & (pixels < torch.tensor([w, h]))).all(dim=-1)
    assert not view._use_exact_projection
    assert torch.equal(view.in_frustum(points), expected)
    assert torch.equal(view._in_frustum_exact(points), expected)


def test_fast_pinhole_includes_lower_and_excludes_upper_edges(pinhole_parameters):
    # Binary-exact calibration isolates the boundary convention from rounding.
    parameters = replace(pinhole_parameters, focal_length=np.array([256, 128], dtype=np.float32))
    view = frustum(parameters)
    w, h = parameters.resolution.tolist()
    pixels = torch.tensor([[0., h / 2], [w, h / 2], [w / 2, 0.], [w / 2, h],
                           [0., 0.], [w, 0.], [0., h], [w, h]])
    xy = (pixels - view.camera_model.principal_point) / view.camera_model.focal_length
    points = torch.cat([xy, torch.ones(len(xy), 1)], dim=1)
    expected = torch.tensor([True, False, True, False, True, False, False, False])
    assert torch.equal(view.in_frustum(points), expected)
    assert torch.equal(view._in_frustum_exact(points), expected)


def test_fast_pinhole_edges_follow_end_pose(pinhole_parameters):
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[1, :3, :3] = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    poses[1, :3, 3] = torch.tensor([16., -8., 4.])
    view = frustum(pinhole_parameters, poses=poses)
    w, h = pinhole_parameters.resolution.tolist()
    pixels = torch.tensor([[.25, h / 2], [w + .25, h / 2], [w / 2, .25], [w / 2, h + .25]])
    xy = (pixels - view.camera_model.principal_point) / view.camera_model.focal_length
    local = torch.cat([xy, torch.ones(len(xy), 1)], dim=1) * 8
    world = local @ poses[1, :3, :3].T + poses[1, :3, 3]
    assert view.in_frustum(world).tolist() == [True, False, True, False]
    assert torch.equal(view.in_frustum(world), view._in_frustum_exact(local))


def test_fast_pinhole_rejects_behind_zero_and_nonfinite_points(pinhole_parameters):
    view = frustum(pinhole_parameters)
    points = torch.tensor([[0., 0., -1.], [0., 0., 0.], [1., 1., 0.],
                           [float('nan'), 0., 1.], [0., float('inf'), 1.], [0., 0., float('inf')]])
    assert not view.in_frustum(points).any()
    assert not view._in_frustum_exact(points).any()
    assert view.in_frustum(torch.empty(0, 3)).shape == (0,)


@pytest.mark.parametrize("offset, visible", [(.25, True), (-.25, False)])
@pytest.mark.parametrize("edge", ["left", "right", "top", "bottom"])
def test_fast_pinhole_edge_ownership_keeps_the_visible_chunk(pinhole_parameters, offset, visible, edge):
    source = frustum(pinhole_parameters)
    w, h = pinhole_parameters.resolution.tolist()
    pixels = {"left": [offset, h / 2], "right": [w - offset, h / 2],
              "top": [w / 2, offset], "bottom": [w / 2, h - offset]}
    pixel = torch.tensor([pixels[edge]])
    point = source.camera_model.image_points_to_camera_rays(pixel) * 10
    poses = torch.eye(4).repeat(2, 1, 1)
    poses[:, :3, 3] = point[0] - torch.tensor([0., 0., 30.])
    competitor = frustum(pinhole_parameters, poses=poses)
    assert competitor.in_frustum(point).tolist() == [True]
    assert compute_frustum_ownership_mask(0, point, [[source], [competitor]], 5.).tolist() == [visible]
    assert compute_frustum_ownership_mask(1, point, [[source], [competitor]], 5.).tolist() == [not visible]


def test_world_frustums_select_exact_automatically_and_follow_pose_device():
    camera = SimpleNamespace(
        b=1, sensor_model_parameters=[actual_ftheta_parameters()],
        poses_tquat_startend=torch.tensor([[[0., 0., 0., 0., 0., 0., 1.]] * 2]),
    )
    batch = SimpleNamespace(context=[SimpleNamespace(rendering=SimpleNamespace(camera=camera))])
    views = build_world_camera_frustums(batch, [torch.eye(4)])
    assert views[0][0]._use_exact_projection
    assert views[0][0].camera_model.device == torch.device('cpu')


@pytest.fixture
def windshield():
    return BivariateWindshieldModelParameters(
        reference_poly=ReferencePolynomial.BACKWARD,
        horizontal_poly=np.array([.01, 1, 0], dtype=np.float32),
        vertical_poly=np.array([0, 0, 1], dtype=np.float32),
        horizontal_poly_inverse=np.array([-.01, 1, 0], dtype=np.float32),
        vertical_poly_inverse=np.array([0, 0, 1], dtype=np.float32),
    )


def windshield_ftheta(windshield, width, height):
    return replace(actual_ftheta_parameters(), external_distortion_parameters=windshield,
                   resolution=np.array([width, height], dtype=np.uint64),
                   principal_point=np.array([width / 2, height / 2], dtype=np.float32),
                   pixeldist_to_angle_poly=np.array([0, 1/400, 0, 0, 0, 0], dtype=np.float32),
                   angle_to_pixeldist_poly=np.array([0, 400, 0, 0, 0, 0], dtype=np.float32), max_angle=1.5)


@pytest.fixture(params=["pinhole", "ftheta"])
def windshield_camera_parameters(request, windshield):
    if request.param == "pinhole":
        return OpenCVPinholeCameraModelParameters(
            resolution=np.array([640, 480], dtype=np.uint64), shutter_type=ShutterType.GLOBAL,
            external_distortion_parameters=windshield,
            principal_point=np.array([320, 240], dtype=np.float32),
            focal_length=np.array([400, 400], dtype=np.float32),
            radial_coeffs=np.zeros(6, dtype=np.float32),
            tangential_coeffs=np.zeros(2, dtype=np.float32), thin_prism_coeffs=np.zeros(4, dtype=np.float32),
        )
    return windshield_ftheta(windshield, 640, 480)


@pytest.mark.parametrize("reference", [ReferencePolynomial.FORWARD, ReferencePolynomial.BACKWARD])
@pytest.mark.parametrize("edge", [0., 640.])
def test_windshield_ownership_matches_reconstruction_at_image_edges(windshield_camera_parameters, reference, edge):
    parameters = replace(windshield_camera_parameters, external_distortion_parameters=replace(
        windshield_camera_parameters.external_distortion_parameters, reference_poly=reference))
    source = frustum(parameters)
    lens = frustum(replace(parameters, external_distortion_parameters=None))
    point = lens.camera_model.image_points_to_camera_rays(torch.tensor([[edge, 240.]])) * 10
    expected = camera_rays_to_image_points(parameters, point)
    visible = (edge == 640.) == (reference == ReferencePolynomial.BACKWARD)
    assert expected.valid_flag.tolist() == [visible]
    original_projection = source.camera_model.camera_rays_to_image_points(point).image_points.clone()
    assert source.in_frustum(point).tolist() == [visible]
    torch.testing.assert_close(source.camera_model.camera_rays_to_image_points(point).image_points, original_projection)

    poses = torch.eye(4).repeat(2, 1, 1)
    poses[:, :3, 3] = point[0] - torch.tensor([0., 0., 30.])
    competitor = frustum(parameters, poses=poses)
    assert competitor.in_frustum(point).tolist() == [True]
    assert compute_frustum_ownership_mask(0, point, [[source], [competitor]], 5.).tolist() == [visible]


def test_zero_z_windshield_ray_keeps_source_ownership(windshield):
    parameters = windshield_ftheta(windshield, 1280, 800)
    source = frustum(parameters)
    camera = CameraModelConverter.convert(source.camera_model)
    pose = Pose(translation=torch.zeros(3), rotation=torch.tensor([0., 0., 0., 1.]))
    pixel = torch.tensor([[1120.5, 742.5]])
    rays, *_ = image_points_to_world_rays_shutter_pose(
        pixel, camera.projection, camera.external_distortion, camera.resolution,
        camera.shutter_type, DynamicPose(start_pose=pose, end_pose=pose),
    )
    point = rays[:, 3:] * 10
    assert point[0, 2] == 0
    projected = camera_rays_to_image_points(parameters, point)
    assert projected.valid_flag.item()
    torch.testing.assert_close(projected.image_points, pixel, rtol=0, atol=.03)

    poses = torch.eye(4).repeat(2, 1, 1)
    poses[:, :3, 3] = point[0] - torch.tensor([0., 0., 30.])
    competitor = frustum(parameters, poses=poses)
    assert competitor.in_frustum(point).item()
    views = [[source], [competitor]]
    assert compute_frustum_ownership_mask(0, point, views, 5.).item()
    assert not compute_frustum_ownership_mask(1, point, views, 5.).item()


@pytest.mark.parametrize("batch_size", [1, 4])
@pytest.mark.parametrize("rows", ["mixed", "all_invalid", "empty"])
def test_exact_projection_masks_invalid_rows_across_batches(windshield_camera_parameters, monkeypatch, batch_size, rows):
    monkeypatch.setattr("instant_nurec.predict.primitive_merge._FRUSTUM_PROJECTION_BATCH_SIZE", batch_size)
    view = frustum(windshield_camera_parameters)
    points = torch.tensor([[0., 0., 1.], [0., 0., -1.], [10., 10., 1.], [.1, .2, 1.],
                           [0., 0., 0.], [float('nan'), 0., 1.], [0., float('inf'), 1.],
                           [0., 0., float('-inf')], [.2, .1, 1.]])
    expected = torch.zeros(len(points), dtype=torch.bool)
    valid_rows = torch.tensor([0, 1, 2, 3, 8])
    expected[valid_rows] = camera_rays_to_image_points(windshield_camera_parameters, points[valid_rows]).valid_flag
    if rows == "all_invalid":
        points, expected = points[4:8], expected[4:8]
    elif rows == "empty":
        points, expected = points[:0], expected[:0]
    original = points.clone()
    assert torch.equal(view._in_frustum_exact(points), expected)
    torch.testing.assert_close(points, original, equal_nan=True)


def test_ownership_no_longer_drops_point_for_an_out_of_image_competitor():
    # A closer chunk outside the image must not steal ownership.
    parameters = actual_ftheta_parameters()
    competitor = frustum(parameters)
    point = competitor.camera_model.image_points_to_camera_rays(torch.tensor([[145.93196, -88.70303]])) * 10
    owner_poses = torch.eye(4).repeat(2, 1, 1)
    # Place the source camera farther away, facing the point.
    owner_poses[:, :3, 3] = point[0] - torch.tensor([0., 0., 30.])
    owner = frustum(parameters, poses=owner_poses)
    legacy_competitor = SimpleNamespace(
        in_frustum=lambda positions: legacy_corner_contains(competitor, positions),
        distance_to_center=competitor.distance_to_center,
    )
    old = compute_frustum_ownership_mask(0, point, [[owner], [legacy_competitor]], 5.)
    improved = compute_frustum_ownership_mask(0, point, [[owner], [competitor]], 5.)
    assert old.tolist() == [False]
    assert improved.tolist() == [True]
