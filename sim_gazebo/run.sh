#!/usr/bin/env bash
# Start the beach world + our drone + PID controller (+ tuner window, wind arrows) in WSL.
#   ./run.sh                 Gazebo 3D window + tuner window
#   ./run.sh --headless      no windows (server only; the nadir camera still renders)
#   ./run.sh --mission [--headless] [--wind 4]   fly the survey CSV once, write results, then stop
cd "$(dirname "$0")" || exit 1
source env.sh

HEADLESS=0; MISSION=0; WIND=0; EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --headless) HEADLESS=1 ;;
    --mission) MISSION=1 ;;
    --wind) WIND="$2"; shift ;;
    *) EXTRA+=("$1") ;;
  esac
  shift
done

# stop leftovers from a previous run (incl. its GUI)
pkill -f "gz sim.*beach_survey" 2>/dev/null
pkill -f "[g]z sim (gui|server)" 2>/dev/null
pkill -f "controller/pid_tuner.py" 2>/dev/null
pkill -f "controller/tuner_window.py" 2>/dev/null
pkill -f "controller/wind_viz.py" 2>/dev/null
sleep 1
pkill -9 -f "[g]z sim (gui|server)" 2>/dev/null

if [ $HEADLESS -eq 1 ]; then
  gz sim -s -r --headless-rendering worlds/beach_survey.sdf > /tmp/greenathon_gz.log 2>&1 &
else
  gz sim -r worlds/beach_survey.sdf > /tmp/greenathon_gz.log 2>&1 &
fi
GZ=$!
sleep 4
renice -n 10 -p $(pgrep -f "[g]z sim gui") >/dev/null 2>&1
python3 -u controller/pid_tuner.py &
CTL=$!
PIDS="$CTL"
if [ $HEADLESS -eq 0 ]; then
  nice -n 10 python3 controller/wind_viz.py &
  PIDS="$PIDS $!"
  if [ $MISSION -eq 0 ]; then
    nice -n 10 python3 controller/tuner_window.py &
    PIDS="$PIDS $!"
  fi
fi

cleanup() { kill $PIDS 2>/dev/null; pkill -P $GZ 2>/dev/null; kill $GZ 2>/dev/null; }
trap cleanup EXIT INT TERM

if [ $MISSION -eq 1 ]; then
  python3 -u tools/run_mission.py --wind "$WIND" "${EXTRA[@]}"
  exit $?
fi
wait -n $GZ $CTL
