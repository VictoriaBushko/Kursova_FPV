#!/usr/bin/env bash

WS="${WS:-$HOME/fpv_labs}"
ARDU_WS="${ARDU_WS:-$HOME/ardu_ws}"
WAIT="${1:-20}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/../logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/check_$(date +%Y%m%d_%H%M%S).log"

source /opt/ros/humble/setup.bash
source "$ARDU_WS/install/setup.bash"
source "$WS/install/setup.bash"

PASSED=0
FAILED=0

report() {
  if [ "$1" -eq 0 ]; then
    echo "[OK]    $2"
    PASSED=$((PASSED + 1))
  else
    echo "[ПОМИЛКА] $2"
    FAILED=$((FAILED + 1))
  fi
}

check_topic_listed() {
  ros2 topic list 2>/dev/null | grep -qx "$1"
  report $? "тема $1 існує"
}

check_topic_data() {
  timeout "$WAIT" ros2 topic echo --once "$1" >/dev/null 2>&1
  report $? "тема $1 публікує дані"
}

check_service_listed() {
  ros2 service list 2>/dev/null | grep -qx "$1"
  report $? "сервіс $1 доступний"
}

check_transform() {
  timeout "$WAIT" ros2 run tf2_ros tf2_echo "$1" "$2" 2>/dev/null | grep -m1 -q "Translation"
  report $? "трансформація $1 -> $2 доступна"
}

check_prearm() {
  out=$(ros2 service call /ap/v1/prearm_check std_srvs/srv/Trigger "{}" 2>/dev/null || true)
  grep -q "success=True" <<<"$out"
  report $? "ArduPilot пройшов перевірку prearm"
}

run_checks() {
  echo "Перевірка системи (очікування до $WAIT с на кожну перевірку)"
  for topic in /ap/v1/status /odometry /scan /map /tf /clock /ap/v1/cmd_vel; do
    check_topic_listed "$topic"
  done
  for topic in /ap/v1/status /odometry /scan /map /clock; do
    check_topic_data "$topic"
  done
  for service in /ap/v1/prearm_check /ap/v1/mode_switch /ap/v1/arm_motors /ap/v1/experimental/takeoff; do
    check_service_listed "$service"
  done
  check_transform odom base_link
  check_transform map odom
  check_transform base_link base_scan
  check_prearm
  echo "Успішно: $PASSED, помилок: $FAILED"
  if [ "$FAILED" -eq 0 ]; then
    echo "T1: система готова до виконання місії"
  else
    echo "T1: система НЕ готова до виконання місії"
  fi
}

run_checks 2>&1 | tee "$LOG_FILE"
exit "$(grep -c '^\[ПОМИЛКА\]' "$LOG_FILE")"