import math
from dataclasses import dataclass


def normalize_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_from_quaternion(x, y, z, w):
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sin_yaw, cos_yaw)


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float


@dataclass(frozen=True)
class Transform2D:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    def apply(self, px, py):
        cos_yaw = math.cos(self.yaw)
        sin_yaw = math.sin(self.yaw)
        return (
            self.x + cos_yaw * px - sin_yaw * py,
            self.y + sin_yaw * px + cos_yaw * py,
        )

    def apply_pose(self, pose):
        x, y = self.apply(pose.x, pose.y)
        return Pose2D(x, y, normalize_angle(pose.yaw + self.yaw))

    def inverse(self):
        cos_yaw = math.cos(self.yaw)
        sin_yaw = math.sin(self.yaw)
        return Transform2D(
            -(cos_yaw * self.x + sin_yaw * self.y),
            -(-sin_yaw * self.x + cos_yaw * self.y),
            -self.yaw,
        )

    @classmethod
    def from_message(cls, message):
        translation = message.transform.translation
        rotation = message.transform.rotation
        return cls(
            translation.x,
            translation.y,
            yaw_from_quaternion(rotation.x, rotation.y, rotation.z, rotation.w),
        )


def pose_from_odometry(message):
    pose = message.pose.pose
    orientation = pose.orientation
    return Pose2D(
        pose.position.x,
        pose.position.y,
        yaw_from_quaternion(
            orientation.x, orientation.y, orientation.z, orientation.w
        ),
    )