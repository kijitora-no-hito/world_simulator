"""遠隔で見守る人の役。10 Hz で「つながっている」合図を送り、ロボットから判断を求められたら、考える時間のあとに返事をする。"""

import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class Operator(Node):
    def __init__(self):
        super().__init__("operator")
        g = lambda n, d: self.declare_parameter(n, d).value      # noqa: E731
        self.scale, self.think = g("time_scale", 5.0), g("think_s", 5.0)
        self.pub = self.create_publisher(String, "/down_in", 50)
        self.create_subscription(String, "/up_out", self.on_request, 50)
        self.pending, self.answered = {}, set()
        self.create_timer(0.1 / self.scale, self.beat)

    def on_request(self, m):
        if m.data.startswith("ask:") and m.data not in self.pending and m.data not in self.answered:
            self.pending[m.data] = time.monotonic() + self.think / self.scale
        elif m.data in self.answered:                 # 返事が届かなかったらしいので、もう一度送る
            self.pub.publish(String(data="ok:" + m.data[4:]))

    def beat(self):
        self.pub.publish(String(data="beat"))
        now = time.monotonic()
        for key in [k for k, t in self.pending.items() if t <= now]:
            del self.pending[key]
            self.answered.add(key)
            self.pub.publish(String(data="ok:" + key[4:]))


def main():
    rclpy.init()
    node = Operator()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    node.destroy_node()


if __name__ == "__main__":
    main()
