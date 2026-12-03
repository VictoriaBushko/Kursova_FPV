import math

from .transform import normalize_angle


def follow_command(pose, target, speed, max_yaw_rate, align_threshold):
    error_x = target[0] - pose.x
    error_y = target[1] - pose.y

    target_yaw = math.atan2(error_y, error_x)
    yaw_error = normalize_angle(target_yaw - pose.yaw)

    yaw_rate = max(-max_yaw_rate, min(max_yaw_rate, yaw_error))

    if abs(yaw_error) > align_threshold:
        return 0.0, yaw_rate

    return speed, yaw_rate