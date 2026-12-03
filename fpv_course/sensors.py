import math

from nav_msgs.msg import OccupancyGrid
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from .grid import GridMap
from .safety import min_scan_distance, sector_min_distance
from .transform import Transform2D

MAP_FRAME = "map"
ODOM_FRAME = "odom"


class Sensors:

    def __init__(self, node, config):
        self._node = node
        self._config = config

        self.grid = None
        self.scan_min = None
        self.front_min = None
        self._scan_time = None

        map_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)

        node.create_subscription(OccupancyGrid, "/map", self._on_map, map_qos)
        node.create_subscription(
            LaserScan, "/scan", self._on_scan, qos_profile_sensor_data
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, node)

    def _on_map(self, message):
        self.grid = GridMap.from_occupancy(message)

    def _on_scan(self, message):
        config = self._config
        self._scan_time = self._node.now_seconds()
        self.scan_min = min_scan_distance(
            message.ranges, config.lidar_range_min, config.lidar_range_max
        )
        self.front_min = sector_min_distance(
            message.ranges,
            message.angle_min,
            message.angle_increment,
            0.0,
            math.radians(config.front_half_angle_deg),
            config.lidar_range_min,
            config.lidar_range_max,
        )

    def lidar_age(self, now):
        if self._scan_time is None:
            return math.inf
        return now - self._scan_time

    def map_to_odom(self):
        try:
            message = self._tf_buffer.lookup_transform(
                MAP_FRAME, ODOM_FRAME, Time()
            )
        except TransformException:
            return None
        return Transform2D.from_message(message)