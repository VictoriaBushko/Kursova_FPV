from dataclasses import asdict

from .mission import MissionConfig


def declare_config(node):
    defaults = asdict(MissionConfig())
    route = defaults.pop("route")

    node.declare_parameter("route_dx", [float(point[0]) for point in route])
    node.declare_parameter("route_dy", [float(point[1]) for point in route])

    for name, value in defaults.items():
        node.declare_parameter(name, value)


def read_config(node):
    names = [name for name in asdict(MissionConfig()) if name != "route"]
    values = {name: node.get_parameter(name).value for name in names}

    route_dx = list(node.get_parameter("route_dx").value)
    route_dy = list(node.get_parameter("route_dy").value)

    if len(route_dx) != len(route_dy):
        raise ValueError("route_dx and route_dy must have the same length")

    route = tuple(zip(route_dx, route_dy))
    return MissionConfig(route=route, **values)