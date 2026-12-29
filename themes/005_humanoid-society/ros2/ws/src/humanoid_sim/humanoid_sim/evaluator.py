"""推定した位置(/odometry/filtered)と本当の位置(/truth)を比べて、CSV に書くノード。"""

import csv
import math

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Bool


class Evaluator(Node):
    def __init__(self):
        super().__init__("evaluator")
        path = self.declare_parameter("csv", "/tmp/localization.csv").value
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["t", "zone", "x", "y", "x_est", "y_est", "error_m", "distance_m"])
        self.truth, self.dist, self.last = None, 0.0, None
        self.create_subscription(Odometry, "/truth", self.on_truth, 50)
        self.create_subscription(Odometry, "/odometry/filtered", self.on_est, 50)
        self.create_subscription(Bool, "/done", self.on_done, 1)

    def on_truth(self, m):
        p = m.pose.pose.position
        if self.last is not None:
            self.dist += math.hypot(p.x - self.last[0], p.y - self.last[1])
        self.last = (p.x, p.y)
        self.truth = (m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, m.child_frame_id, p.x, p.y)

    def on_est(self, m):
        if self.truth is None:
            return
        t, zone, x, y = self.truth
        p = m.pose.pose.position
        self.w.writerow([f"{t:.2f}", zone, f"{x:.3f}", f"{y:.3f}", f"{p.x:.3f}", f"{p.y:.3f}", f"{math.hypot(p.x - x, p.y - y):.3f}", f"{self.dist:.1f}"])

    def on_done(self, _):
        self.f.flush()
        raise SystemExit


def main():
    rclpy.init()
    node = Evaluator()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    node.f.close()
    node.destroy_node()


if __name__ == "__main__":
    main()
