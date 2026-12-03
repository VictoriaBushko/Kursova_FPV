import math
from types import SimpleNamespace

import pytest

from fpv_course.transform import (
    Pose2D,
    Transform2D,
    normalize_angle,
    pose_from_odometry,
    yaw_from_quaternion,
)


def test_angle_helpers():
    assert normalize_angle(3 * math.pi / 2) == pytest.approx(-math.pi / 2)
    assert normalize_angle(-3 * math.pi / 2) == pytest.approx(math.pi / 2)
    assert normalize_angle(0.3) == pytest.approx(0.3)

    assert yaw_from_quaternion(0.0, 0.0, 0.0, 1.0) == pytest.approx(0.0)
    half = math.sqrt(0.5)
    assert yaw_from_quaternion(0.0, 0.0, half, half) == pytest.approx(math.pi / 2)


def test_transform_basics():
    transform = Transform2D()
    assert transform.apply(1.5, -2.0) == pytest.approx((1.5, -2.0))

    transform = Transform2D(1.0, 2.0, 0.0)
    assert transform.apply(1.0, 1.0) == pytest.approx((2.0, 3.0))

    transform = Transform2D(0.0, 0.0, math.pi / 2)
    assert transform.apply(1.0, 0.0) == pytest.approx((0.0, 1.0))


def test_apply_pose_and_inverse():
    transform = Transform2D(0.0, 0.0, math.pi / 2)
    pose = transform.apply_pose(Pose2D(1.0, 0.0, 3 * math.pi / 4))
    assert pose.x == pytest.approx(0.0)
    assert pose.y == pytest.approx(1.0)
    assert pose.yaw == pytest.approx(-3 * math.pi / 4)

    transform = Transform2D(1.2, -0.7, 0.9)
    x, y = transform.apply(3.0, 4.0)
    back = transform.inverse().apply(x, y)
    assert back == pytest.approx((3.0, 4.0))


def test_messages():
    half = math.sqrt(0.5)
    message = SimpleNamespace(
        transform=SimpleNamespace(
            translation=SimpleNamespace(x=1.0, y=2.0),
            rotation=SimpleNamespace(x=0.0, y=0.0, z=half, w=half),
        )
    )
    transform = Transform2D.from_message(message)
    assert transform.x == 1.0
    assert transform.y == 2.0
    assert transform.yaw == pytest.approx(math.pi / 2)

    message = SimpleNamespace(
        pose=SimpleNamespace(
            pose=SimpleNamespace(
                position=SimpleNamespace(x=1.0, y=-2.0, z=2.0),
                orientation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )
        )
    )
    pose = pose_from_odometry(message)
    assert pose == Pose2D(1.0, -2.0, pytest.approx(0.0))