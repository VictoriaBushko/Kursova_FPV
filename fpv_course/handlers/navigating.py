from typing import TYPE_CHECKING

from ..flight_state import FlightState
from ..mission import Mission
from ..transform import pose_from_odometry
from .handler import FlightStateHandler

if TYPE_CHECKING:
    from ..flight_test_node import FlightTestNode


class NavigatingHandler(FlightStateHandler):

    def __init__(self):
        self._altitude_wait_since = None

    def handle(self, node: "FlightTestNode") -> None:
        if node.status is None or not node.status.armed:
            node.fail("Drone disarmed unexpectedly during navigation")
            return

        now = node.now_seconds()

        if node.mission is None:
            if not self.altitude_reached(node, now):
                return
            node.mission = Mission(node.config, node.flight_started_at)

        sensors = node.sensors
        transform = sensors.map_to_odom()

        pose = None
        if node.odometry is not None:
            pose = pose_from_odometry(node.odometry)

        step = node.mission.step(
            now,
            pose,
            sensors.grid,
            transform,
            sensors.scan_min,
            sensors.front_min,
            node.odometry_age(now),
            sensors.lidar_age(now),
        )

        for event in step.events:
            node.get_logger().info(event)

        node.publish_velocity(step.vx, step.wz)

        if step.new_path and transform is not None:
            node.publish_path(node.mission.path_in_map(transform))

        if step.failed:
            node.get_logger().error(f"Navigation failed: {step.failed}")
            node.failure = step.failed

        if step.finished or step.failed:
            node.state = FlightState.LANDING

    def altitude_reached(self, node: "FlightTestNode", now: float) -> bool:
        altitude = 0.0
        if node.odometry is not None:
            altitude = node.odometry.pose.pose.position.z

        if altitude >= node.config.min_flight_altitude:
            return True

        if self._altitude_wait_since is None:
            self._altitude_wait_since = now
            node.get_logger().info(
                f"Waiting for altitude {node.config.min_flight_altitude:.1f} m"
            )

        if now - self._altitude_wait_since > node.config.takeoff_timeout:
            node.fail(
                f"Takeoff timeout: altitude {altitude:.2f} m "
                f"below {node.config.min_flight_altitude:.1f} m"
            )

        return False