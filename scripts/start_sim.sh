#!/usr/bin/env bash
set -e

ARDU_WS="${ARDU_WS:-$HOME/ardu_ws}"

source /opt/ros/humble/setup.bash
source "$ARDU_WS/install/setup.bash"
source "$HOME/.bashrc" 2>/dev/null || true
export SDF_PATH="${GZ_SIM_RESOURCE_PATH:-}"
if [ -z "$SDF_PATH" ]; then
  echo "Увага: GZ_SIM_RESOURCE_PATH порожній, моделі Gazebo можуть не знайтись."
fi

GUI=true
RVIZ=false
for arg in "$@"; do
  case "$arg" in
    --headless) GUI=false ;;
    --rviz)     RVIZ=true ;;
    *) echo "Невідомий параметр: $arg"; exit 1 ;;
  esac
done

echo "Запуск симуляції (gui=$GUI, rviz=$RVIZ). Зупинка: Ctrl+C."
exec ros2 launch ardupilot_gz_bringup iris_maze.launch.py \
  use_gz_sim_gui:=$GUI rviz:=$RVIZ