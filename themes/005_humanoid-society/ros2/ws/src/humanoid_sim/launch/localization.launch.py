"""自己位置の推定の実験。sensors で、推定に使うセンサーの組を選ぶ。

    ros2 launch humanoid_sim localization.launch.py sensors:=all seed:=1 csv:=/tmp/out.csv
sensors: legs(脚だけ)/ legs_imu(+ 慣性センサー)/ legs_imu_gnss(+ 衛星測位)/ all(+ カメラでの地図との照合)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

F, T = False, True


def setup(context):
    sensors = LaunchConfiguration("sensors").perform(context)
    seed = int(LaunchConfiguration("seed").perform(context))
    ekf = {"use_sim_time": True, "frequency": 20.0, "two_d_mode": True, "publish_tf": False, "map_frame": "map", "odom_frame": "odom", "base_link_frame": "base_link",
           "world_frame": "odom", "sensor_timeout": 0.5,
           "odom0": "/leg_odom", "odom0_queue_size": 20,
           # 並びは x y z roll pitch yaw vx vy vz vroll vpitch vyaw ax ay az。脚からは前後の速さ(と、慣性センサーが無いときは向きの変化)を使う
           "odom0_config": [F, F, F, F, F, F, T, T, F, F, F, sensors == "legs", F, F, F]}
    if sensors != "legs":
        ekf.update({"imu0": "/imu", "imu0_queue_size": 20, "imu0_config": [F, F, F, F, F, F, F, F, F, F, F, T, F, F, F]})
    if sensors in ("legs_imu_gnss", "all"):
        ekf.update({"pose0": "/gnss", "pose0_config": [T, T, F, F, F, F, F, F, F, F, F, F, F, F, F]})
    if sensors == "all":
        ekf.update({"pose1": "/visual_fix", "pose1_config": [T, T, F, F, F, T, F, F, F, F, F, F, F, F, F]})
    world = Node(package="humanoid_sim", executable="world_sim", parameters=[{"seed": seed, "speedup": float(LaunchConfiguration("speedup").perform(context))}], output="log")
    return [world,
            Node(package="robot_localization", executable="ekf_node", name="ekf_filter_node", parameters=[ekf], output="log"),
            Node(package="humanoid_sim", executable="evaluator", parameters=[{"csv": LaunchConfiguration("csv").perform(context)}], output="log"),
            RegisterEventHandler(OnProcessExit(target_action=world, on_exit=[EmitEvent(event=Shutdown())]))]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument("sensors", default_value="all"), DeclareLaunchArgument("seed", default_value="1"),
                              DeclareLaunchArgument("speedup", default_value="20.0"), DeclareLaunchArgument("csv", default_value="/tmp/localization.csv"),
                              OpaqueFunction(function=setup)])
