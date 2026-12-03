#!/usr/bin/env bash
set -e

ARDU_WS="${ARDU_WS:-$HOME/ardu_ws}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="$SCRIPT_DIR/../config/slam.yaml"

source /opt/ros/humble/setup.bash
source "$ARDU_WS/install/setup.bash"

exec ros2 launch slam_toolbox online_async_launch.py \
  slam_params_file:="$CONFIG" use_sim_time:=true