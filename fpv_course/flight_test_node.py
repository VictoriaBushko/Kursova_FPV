from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, TwistStamped
from std_srvs.srv import Trigger
from ardupilot_msgs.msg import Status
from ardupilot_msgs.srv import ArmMotors, ModeSwitch, Takeoff

from .flight_state import FlightState
from .handlers import HANDLERS
from .metrics import append_csv, write_trajectory
from .params import declare_config, read_config
from .sensors import Sensors


class FlightTestNode(Node):
    GUIDED_MODE = 4
    LAND_MODE = 9

    TAKEOFF_ALTITUDE = 2.0
    HOVER_DURATION = 30.0

    def __init__(self):
        super().__init__("flight_test")

        declare_config(self)
        self.config = read_config(self)

        self.state = FlightState.WAITING_FOR_SYSTEM
        self.request_in_progress = False
        self.status = None
        self.odometry = None
        self.odometry_time = None
        self.hover_started_at = None
        self.flight_started_at = None
        self.mission = None
        self.failure = ""
        self.result_written = False

        self._handlers = HANDLERS

        self.status_subscription = self.create_subscription(
            Status,
            "/ap/v1/status",
            self.status_callback,
            10,
        )

        self.odometry_subscription = self.create_subscription(
            Odometry,
            "/odometry",
            self.odometry_callback,
            10,
        )

        self.sensors = Sensors(self, self.config)

        self.velocity_publisher = self.create_publisher(
            TwistStamped,
            "/ap/v1/cmd_vel",
            10,
        )

        path_qos = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL
        )
        self.path_publisher = self.create_publisher(
            Path,
            "/planned_path",
            path_qos,
        )

        self.prearm_client = self.create_client(
            Trigger,
            "/ap/v1/prearm_check",
        )

        self.mode_client = self.create_client(
            ModeSwitch,
            "/ap/v1/mode_switch",
        )

        self.arm_client = self.create_client(
            ArmMotors,
            "/ap/v1/arm_motors",
        )

        self.takeoff_client = self.create_client(
            Takeoff,
            "/ap/v1/experimental/takeoff",
        )

        self.timer = self.create_timer(0.2, self.control_loop)

        self.get_logger().info("Flight test node started")
        self.get_logger().info(
            f"Experiment {self.config.experiment}: "
            f"variant {self.config.variant}, "
            f"speed {self.config.base_speed} m/s, "
            f"safe distance {self.config.safe_distance} m"
        )
        self.get_logger().info("Waiting for ArduPilot and ROS services...")

    def now_seconds(self):
        return self.get_clock().now().nanoseconds / 1e9

    def status_callback(self, message):
        self.status = message

    def odometry_callback(self, message):
        self.odometry = message
        self.odometry_time = self.now_seconds()

    def odometry_age(self, now):
        if self.odometry_time is None:
            return float("inf")
        return now - self.odometry_time

    def services_ready(self):
        return (
            self.prearm_client.service_is_ready()
            and self.mode_client.service_is_ready()
            and self.arm_client.service_is_ready()
            and self.takeoff_client.service_is_ready()
        )

    def control_loop(self):
        if (
            self.state is FlightState.TAKING_OFF
            and self.flight_started_at is None
        ):
            self.flight_started_at = self.now_seconds()

        handler = self._handlers.get(self.state)
        if handler is not None:
            handler.handle(self)

    def call_mode_switch(self, mode, callback):
        self.request_in_progress = True

        request = ModeSwitch.Request()
        request.mode = mode

        future = self.mode_client.call_async(request)
        future.add_done_callback(callback)

        self.get_logger().info(f"Requesting flight mode {mode}")

    def publish_velocity(self, forward_speed, yaw_rate):
        command = TwistStamped()
        command.header.stamp = self.get_clock().now().to_msg()
        command.header.frame_id = "base_link"
        command.twist.linear.x = float(forward_speed)
        command.twist.angular.z = float(yaw_rate)
        self.velocity_publisher.publish(command)

    def publish_path(self, points):
        path = Path()
        path.header.stamp = self.get_clock().now().to_msg()
        path.header.frame_id = "map"

        for x, y in points:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.orientation.w = 1.0
            path.poses.append(pose)

        self.path_publisher.publish(path)

    def fail(self, message):
        self.get_logger().error(message)

        if not self.failure:
            self.failure = message

        airborne = self.status is not None and self.status.flying
        landing = self.state in (
            FlightState.LANDING,
            FlightState.WAITING_FOR_LANDING,
        )

        if airborne and not landing:
            self.publish_velocity(0.0, 0.0)
            self.get_logger().warning("Switching to safe landing")
            self.state = FlightState.LANDING
            return

        self.state = FlightState.ERROR

    def write_result(self):
        if self.result_written or self.mission is None:
            return

        self.result_written = True

        landed = self.state is FlightState.FINISHED
        self.mission.finish(self.now_seconds(), landed)

        row = self.mission.metrics.to_row()
        self.get_logger().info(f"Metrics: {row}")

        try:
            append_csv(self.config.results_csv, row)
            if landed:
                write_trajectory(
                    self.config.results_csv,
                    self.config.experiment,
                    self.mission.metrics.samples,
                )
        except OSError as error:
            self.get_logger().error(f"Could not write results: {error}")