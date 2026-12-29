#!/usr/bin/env bash
# ROS 2 の実験をまとめて回す(WSL の Ubuntu の中で実行する)。結果は、テーマの outputs/ros2/ に CSV で出る。
#
#     wsl -d Ubuntu-24.04 -- bash /mnt/<...>/themes/005_humanoid-society/ros2/run_experiments.sh [localization|link|all] [繰り返しの回数]
set -eo pipefail
HERE="${HUMANOID_ROS2_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"      # 写しを実行するときは、元のフォルダを HUMANOID_ROS2_DIR で渡す
OUT="$HERE/../outputs/ros2"
WHAT="${1:-all}"
RUNS="${2:-3}"
BUILD="$HOME/humanoid_ws"            # ビルドは WSL の中のディスクで行う(Windows 側のフォルダは遅い)
mkdir -p "$OUT" "$BUILD"
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=57 ROS_LOCALHOST_ONLY=1
cd "$BUILD"
colcon build --base-paths "$HERE/ws/src" --symlink-install > "$BUILD/build.log" 2>&1 || { tail -n 30 "$BUILD/build.log"; exit 1; }
source "$BUILD/install/setup.bash"

if [ "$WHAT" = "localization" ] || [ "$WHAT" = "all" ]; then
    for sensors in legs legs_imu legs_imu_gnss all; do
        for seed in $(seq 1 "$RUNS"); do
            f="$BUILD/loc_${sensors}_${seed}.csv"
            timeout 600 ros2 launch humanoid_sim localization.launch.py sensors:=$sensors seed:=$seed csv:=$f > "$BUILD/loc.log" 2>&1 || true
            cp "$f" "$OUT/" 2>/dev/null || echo "失敗: $sensors $seed"
            echo "localization $sensors $seed: $(wc -l < "$f" 2>/dev/null) 行"
        done
    done
fi

if [ "$WHAT" = "link" ] || [ "$WHAT" = "all" ]; then
    f="$BUILD/link.csv"
    rm -f "$f"
    run() { timeout 900 ros2 launch humanoid_sim link.launch.py csv:=$f "$@" > "$BUILD/link.log" 2>&1 || true; }
    for seed in $(seq 1 "$RUNS"); do
        run mode:=auto seed:=$seed
        for delay in 20 100 300 1000 3000; do
            run mode:=assist delay_ms:=$delay seed:=$seed
        done
        for loss in 0.0 0.05 0.2 0.5; do
            run mode:=teleop delay_ms:=100 loss:=$loss seed:=$seed
            run mode:=assist delay_ms:=100 loss:=$loss seed:=$seed
        done
        for outage in 1 4; do
            run mode:=teleop delay_ms:=100 outage_per_min:=$outage outage_s:=5 seed:=$seed
            run mode:=assist delay_ms:=100 outage_per_min:=$outage outage_s:=5 seed:=$seed
        done
        echo "link seed $seed: $(wc -l < "$f") 行"
    done
    cp "$f" "$OUT/link.csv"
fi
echo "完了: $OUT"
