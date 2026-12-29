"""遠隔の手助けの通信の実験。

    ros2 launch humanoid_sim link.launch.py mode:=assist delay_ms:=300 loss:=0.05 csv:=/tmp/link.csv
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

ARGS = {"mode": "assist", "delay_ms": "100.0", "loss": "0.0", "outage_per_min": "0.0", "outage_s": "5.0", "seed": "1", "time_scale": "5.0", "csv": "/tmp/link.csv"}


def setup(context):
    a = {k: LaunchConfiguration(k).perform(context) for k in ARGS}
    link = {"delay_ms": float(a["delay_ms"]), "loss": float(a["loss"]), "outage_per_min": float(a["outage_per_min"]), "outage_s": float(a["outage_s"]), "seed": int(a["seed"])}
    scale = {"time_scale": float(a["time_scale"])}
    walker = Node(package="humanoid_sim", executable="walker", parameters=[dict(link, mode=a["mode"], csv=a["csv"], **scale)], output="log")
    return [walker,
            Node(package="humanoid_sim", executable="relay", parameters=[dict(link, **scale)], output="log"),
            Node(package="humanoid_sim", executable="operator", parameters=[scale], output="log"),
            RegisterEventHandler(OnProcessExit(target_action=walker, on_exit=[EmitEvent(event=Shutdown())]))]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()] + [OpaqueFunction(function=setup)])
