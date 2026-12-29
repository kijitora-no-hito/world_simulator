# ROS 2 の環境と実験(テーマ005)

自己位置の推定と、遠隔の手助けの通信を、ROS 2 で確かめる。この PC では、WSL2 の Ubuntu 24.04 に ROS 2 Jazzy を入れて動かした(2026-12-29)。

## 入っているもの

- `setup_ros2.sh`: Ubuntu 24.04 に ROS 2 Jazzy と、Nav2・slam_toolbox・robot_localization・ros2_control・Gazebo との連携を入れる。
- `ws/src/humanoid_sim/`: 実験用の ROS 2 パッケージ(Python)。
  - `world_sim`: 買い物の道のり(家 → 道 → 店 → 道 → 家、約 1.6 km)を歩くロボットの本当の動きと、センサーの値(脚の動き、慣性センサー、衛星測位、カメラでの地図との照合)を作る。
  - `evaluator`: 推定した位置と本当の位置を比べて CSV に書く。
  - `relay`: 無線の回線の模擬(遅れ・取りこぼし・切断)。`walker`: 遠隔の手助けを受けながら歩くロボット。`operator`: 遠隔で見守る人。
  - `launch/localization.launch.py`: robot_localization の拡張カルマンフィルタで位置を推定する実験。
  - `launch/link.launch.py`: 回線の条件を変えて、歩き終えるまでの時間を測る実験。
- `run_experiments.sh`: 上の 2 つの実験を、条件と乱数の種を変えてまとめて回す。結果は `../outputs/ros2/` に CSV で出る。

## 手順

### 1. WSL2 を入れる(管理者権限が要る。1 回だけ)

スタートメニューで「PowerShell」を右クリックし、「管理者として実行」で開いて、`wsl --install` を実行し、Windows を再起動する。

### 2. Ubuntu 24.04 を入れる(管理者権限は要らない)

```
wsl --install -d Ubuntu-24.04 --no-launch
```

### 3. ROS 2 を入れる(リポジトリの直下で。20 分ほど、数 GB)

```
wsl -d Ubuntu-24.04 -u root -- bash -c "sed 's/\r$//' $(wsl -d Ubuntu-24.04 wslpath -a themes/005_humanoid-society/ros2/setup_ros2.sh) | bash"
```

### 4. 実験を回す(約 1 時間)

```
wsl -d Ubuntu-24.04 -u root -- bash -c "sed 's/\r$//' $(wsl -d Ubuntu-24.04 wslpath -a themes/005_humanoid-society/ros2/run_experiments.sh) > /root/run_experiments.sh && HUMANOID_ROS2_DIR=$(wsl -d Ubuntu-24.04 wslpath -a themes/005_humanoid-society/ros2) bash /root/run_experiments.sh all 3"
```

そのあと、テーマのフォルダで `run.py` を実行すると、結果が `outputs/report.md` に入る。

## 注意

- 通信の実験は、実際の時間を 5 倍に早回しして測っている。ほかの重い処理と同時に回すと、遅れの大きさがずれる。
- 自己位置の実験は、計算の中の時刻(`/clock`)で進むので、PC の速さには左右されない。
- ロボットは本当の位置を使って道をたどる。推定の誤差で道をそれる効果は入れていない。
- センサーの誤差の大きさ(歩幅のずれ、足の滑り、衛星測位の誤差、地図との照合の成功率)は置き値である。
