#!/usr/bin/env bash
set -e

WS="${WS:-$HOME/fpv_labs}"
ARDU_WS="${ARDU_WS:-$HOME/ardu_ws}"
TIMEOUT="${1:-600}"
if [ "$#" -gt 0 ]; then
  shift
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$SCRIPT_DIR/../logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/flight_$(date +%Y%m%d_%H%M%S).log"

source /opt/ros/humble/setup.bash
source "$ARDU_WS/install/setup.bash"
source "$WS/install/setup.bash"

echo "Очікування готовності ArduPilot (до $TIMEOUT с)..."
start=$SECONDS
while true; do
  out=$(ros2 service call /ap/v1/prearm_check std_srvs/srv/Trigger "{}" 2>/dev/null || true)
  if grep -q "success=True" <<<"$out"; then
    break
  fi
  if (( SECONDS - start > TIMEOUT )); then
    echo "Тайм-аут: ArduPilot не став готовим."
    exit 1
  fi
  echo "  ще не готово..."
  sleep 5
done

echo "ArduPilot готовий. Запуск польоту. Журнал: $LOG_FILE"
cd "$SCRIPT_DIR/.."
ros2 run fpv_course flight_test --ros-args --params-file "$SCRIPT_DIR/../config/params.yaml" "$@" 2>&1 | tee "$LOG_FILE"
exit "${PIPESTATUS[0]}"