#!/usr/bin/env bash
# WSL2 の Ubuntu 24.04 に、ROS 2 Jazzy と、このテーマで使う部品を入れる。
#
# 使い方(Windows の側から。root で実行するので、パスワードは要らない):
#     wsl -d Ubuntu-24.04 -u root -- bash /mnt/d/.../themes/005_humanoid-society/ros2/setup_ros2.sh
#
# 入れるもの: ROS 2 Jazzy(基本の部品)、Nav2、slam_toolbox、robot_localization、ros2_control、Gazebo との連携(ros_gz)。
# 何度実行してもよい(入っているものは飛ばされる)。
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

. /etc/os-release
if [ "${VERSION_ID}" != "24.04" ]; then
    echo "Ubuntu 24.04 を想定している(いまは ${VERSION_ID})。ROS 2 Jazzy は 24.04 向け。" >&2
    exit 1
fi

apt-get update
apt-get install -y software-properties-common curl locales
locale-gen en_US en_US.UTF-8 ja_JP.UTF-8
add-apt-repository -y universe

# ROS 2 の配布元を登録する(公式の手順: 鍵と apt の設定を入れるパッケージ)
if [ ! -f /etc/apt/sources.list.d/ros2.sources ] && [ ! -f /etc/apt/sources.list.d/ros2.list ]; then
    VER=$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest | grep -F '"tag_name"' | awk -F'"' '{print $4}')
    curl -L -o /tmp/ros2-apt-source.deb "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${VER}/ros2-apt-source_${VER}.${UBUNTU_CODENAME}_all.deb"
    dpkg -i /tmp/ros2-apt-source.deb
fi

apt-get update
apt-get install -y ros-jazzy-ros-base ros-dev-tools python3-colcon-common-extensions \
    ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox ros-jazzy-robot-localization \
    ros-jazzy-ros2-control ros-jazzy-ros2-controllers ros-jazzy-ros-gz ros-jazzy-xacro ros-jazzy-rviz2

# どのユーザーでも ROS 2 が使えるようにする
if ! grep -q "ros/jazzy/setup.bash" /etc/bash.bashrc; then
    echo "source /opt/ros/jazzy/setup.bash" >> /etc/bash.bashrc
fi

set +u      # ROS 2 の設定は、未定義の変数を参照する
. /opt/ros/jazzy/setup.bash
echo "ROS_DISTRO=${ROS_DISTRO}"
ros2 pkg list | grep -c . | xargs echo "入っているパッケージの数:"
