#!/usr/bin/env bash

for pattern in "ros2 launch" "flight_test" "gz sim" "ruby" "arducopter" "micro_ros_agent" "rviz2"; do
  if pkill -f "$pattern" 2>/dev/null; then
    echo "зупинено: $pattern"
  fi
done

sleep 2
left=$(pgrep -fa "gz sim|arducopter|micro_ros_agent|rviz2|flight_test" || true)
if [ -n "$left" ]; then
  echo "Лишились процеси:"
  echo "$left"
  exit 1
fi
echo "Усе зупинено."