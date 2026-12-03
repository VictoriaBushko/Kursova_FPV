import math

import pytest

from fpv_course.follower import follow_command
from fpv_course.transform import Pose2D


def test_drives_forward_when_aligned():
    speed, yaw_rate = follow_command(Pose2D(0, 0, 0), (5.0, 0.0), 0.6, 0.5, 0.25)
    assert speed == 0.6
    assert yaw_rate == pytest.approx(0.0)


def test_turns_in_place_when_not_aligned():
    speed, yaw_rate = follow_command(
        Pose2D(0, 0, 0), (0.0, 5.0), 0.6, 0.5, 0.25
    )
    assert speed == 0.0
    assert yaw_rate == pytest.approx(0.5)


def test_yaw_rate_is_limited_and_signed():
    _, left = follow_command(Pose2D(0, 0, 0), (0.0, 5.0), 0.6, 0.5, 0.25)
    _, right = follow_command(Pose2D(0, 0, 0), (0.0, -5.0), 0.6, 0.5, 0.25)
    assert left == pytest.approx(0.5)
    assert right == pytest.approx(-0.5)


def test_small_error_gives_proportional_yaw_rate():
    _, yaw_rate = follow_command(
        Pose2D(0, 0, 0), (5.0, 0.5), 0.6, 0.5, 0.25
    )
    assert yaw_rate == pytest.approx(math.atan2(0.5, 5.0))


def test_takes_shortest_turn_across_pi():
    _, yaw_rate = follow_command(
        Pose2D(0, 0, math.radians(170)), (-5.0, -0.1), 0.6, 0.5, 0.25
    )
    assert yaw_rate > 0.0