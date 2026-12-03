#!/usr/bin/env bash
set -e

X="${1:?Використання: spawn_obstacle.sh X Y [назва]}"
Y="${2:?Використання: spawn_obstacle.sh X Y [назва]}"
NAME="${3:-obstacle}"
SIZE="${SIZE:-0.5}"
HEIGHT="${HEIGHT:-3.0}"
WORLD="${WORLD:-maze}"

HALF="$(awk "BEGIN {print $HEIGHT / 2}")"

SDF="<sdf version='1.9'><model name='$NAME'><static>true</static><pose>$X $Y $HALF 0 0 0</pose><link name='link'><collision name='collision'><geometry><box><size>$SIZE $SIZE $HEIGHT</size></box></geometry></collision><visual name='visual'><geometry><box><size>$SIZE $SIZE $HEIGHT</size></box></geometry><material><ambient>0.8 0.1 0.1 1</ambient><diffuse>0.8 0.1 0.1 1</diffuse></material></visual></link></model></sdf>"

source /opt/ros/humble/setup.bash 2>/dev/null || true

gz service -s "/world/$WORLD/create" \
  --reqtype gz.msgs.EntityFactory \
  --reptype gz.msgs.Boolean \
  --timeout 5000 \
  --req "sdf: \"$SDF\" name: \"$NAME\" allow_renaming: true"

echo "Перешкода '$NAME' створена в точці ($X, $Y)."