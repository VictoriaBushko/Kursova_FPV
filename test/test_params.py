from dataclasses import asdict
from types import SimpleNamespace

import pytest

from fpv_course.mission import MissionConfig
from fpv_course.params import declare_config, read_config


class FakeNode:

    def __init__(self, overrides=None):
        self.declared = {}
        self.overrides = overrides or {}

    def declare_parameter(self, name, value):
        self.declared[name] = value

    def get_parameter(self, name):
        value = self.overrides.get(name, self.declared[name])
        return SimpleNamespace(value=value)


def test_declares_every_config_field():
    node = FakeNode()
    declare_config(node)
    expected = set(asdict(MissionConfig())) - {"route"}
    expected |= {"route_dx", "route_dy"}
    assert set(node.declared) == expected


def test_defaults_round_trip_to_default_config():
    node = FakeNode()
    declare_config(node)
    assert read_config(node) == MissionConfig()


def test_overrides_are_applied():
    node = FakeNode(
        {
            "base_speed": 0.4,
            "safe_distance": 0.8,
            "route_sign": 1.0,
            "experiment": "T5a",
            "unknown_cost": 3.0,
        }
    )
    declare_config(node)
    config = read_config(node)
    assert config.base_speed == 0.4
    assert config.safe_distance == 0.8
    assert config.route_sign == 1.0
    assert config.experiment == "T5a"
    assert config.unknown_cost == 3.0


def test_route_is_built_from_two_arrays():
    node = FakeNode({"route_dx": [1.0, 2.0], "route_dy": [0.5, -0.5]})
    declare_config(node)
    config = read_config(node)
    assert config.route == ((1.0, 0.5), (2.0, -0.5))


def test_route_arrays_of_different_length_are_rejected():
    node = FakeNode({"route_dx": [1.0, 2.0], "route_dy": [0.5]})
    declare_config(node)
    with pytest.raises(ValueError):
        read_config(node)


def test_invalid_value_is_rejected_by_config_validation():
    node = FakeNode({"variant": "Z"})
    declare_config(node)
    with pytest.raises(ValueError):
        read_config(node)