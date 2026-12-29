"""無線の回線を模したノード。受け取ったメッセージを、遅らせ、一定の割合で捨て、ときどき切断して、流し直す。

時間は time_scale 倍に早回しする(遅れ 200 ms、早回し 5 倍なら、実際には 40 ms 遅らせる)。
"""

import random
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class Relay(Node):
    def __init__(self):
        super().__init__("relay")
        g = lambda n, d: self.declare_parameter(n, d).value      # noqa: E731
        self.scale = g("time_scale", 5.0)
        self.delay, self.loss = g("delay_ms", 100.0) / 1000.0 / self.scale, g("loss", 0.0)
        self.outage_rate, self.outage_len = g("outage_per_min", 0.0) / 60.0 * self.scale, g("outage_s", 5.0) / self.scale
        self.rng = random.Random(g("seed", 1))
        self.queue, self.outage_until = [], 0.0
        self.pubs = {}
        for src, dst in (("/up_in", "/up_out"), ("/down_in", "/down_out")):
            self.pubs[src] = self.create_publisher(String, dst, 50)
            self.create_subscription(String, src, lambda m, s=src: self.on_msg(s, m), 50)
        self.create_timer(0.001, self.tick)

    def on_msg(self, src, m):
        now = time.monotonic()
        if now < self.outage_until or self.rng.random() < self.loss:
            return
        self.queue.append((now + self.delay, src, m))

    def tick(self):
        now = time.monotonic()
        if now >= self.outage_until and self.rng.random() < self.outage_rate * 0.001:
            self.outage_until = now + self.outage_len
        while self.queue and self.queue[0][0] <= now:
            _, src, m = self.queue.pop(0)
            self.pubs[src].publish(m)


def main():
    rclpy.init()
    node = Relay()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    node.destroy_node()


if __name__ == "__main__":
    main()
