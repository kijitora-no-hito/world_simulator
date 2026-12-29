"""遠隔の手助けを受けながら歩くロボットの役。

mode:
  teleop   つながっている合図が 0.3 秒とだえたら止まる(人が遠隔で操縦している想定)
  assist   ふだんは自分で歩き、判断の要る所(一定の距離ごと)でだけ人に聞いて、返事が来るまで立って待つ
  auto     人に頼らない(比べる基準)
歩き終えたら、かかった時間と止まっていた時間を CSV に 1 行足して終わる。
"""

import csv
import os
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class Walker(Node):
    def __init__(self):
        super().__init__("walker")
        g = lambda n, d: self.declare_parameter(n, d).value      # noqa: E731
        self.mode, self.scale = g("mode", "assist"), g("time_scale", 5.0)
        self.goal, self.v = g("distance_m", 200.0), g("walk_speed", 1.0)
        self.every, self.stale, self.retry = g("ask_every_m", 25.0), g("stale_s", 0.3), g("retry_s", 2.0)
        self.csv = g("csv", "/tmp/link.csv")
        self.tag = {k: g(k, d) for k, d in (("delay_ms", 100.0), ("loss", 0.0), ("outage_per_min", 0.0), ("outage_s", 5.0), ("seed", 1))}
        self.pub = self.create_publisher(String, "/up_in", 50)
        self.create_subscription(String, "/down_out", self.on_msg, 50)
        self.x, self.t, self.wait, self.stops, self.asked, self.next_ask = 0.0, 0.0, 0.0, 0, 0, self.every
        self.waiting, self.last_beat, self.last_send, self.moving = None, time.monotonic(), 0.0, True
        self.dt = 0.02
        self.start = time.monotonic() + 1.0 / self.scale * 2          # つながるまで少し待つ
        self.create_timer(self.dt / self.scale, self.tick)

    def on_msg(self, m):
        if m.data == "beat":
            self.last_beat = time.monotonic()
        elif self.waiting is not None and m.data == "ok:" + self.waiting:
            self.waiting = None

    def tick(self):
        now = time.monotonic()
        if now < self.start:
            return
        self.t += self.dt
        move = True
        if self.mode == "teleop":
            move = (now - self.last_beat) * self.scale < self.stale
        elif self.mode == "assist":
            if self.waiting is None and self.x >= self.next_ask:
                self.asked += 1
                self.waiting, self.next_ask, self.last_send = str(self.asked), self.next_ask + self.every, 0.0
            if self.waiting is not None:
                move = False
                if (now - self.last_send) * self.scale >= self.retry:
                    self.pub.publish(String(data="ask:" + self.waiting))
                    self.last_send = now
        if move:
            self.x += self.v * self.dt
        else:
            self.wait += self.dt
            if self.moving:
                self.stops += 1
        self.moving = move
        if self.x >= self.goal or self.t > 3600:
            new = not os.path.exists(self.csv)
            with open(self.csv, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["mode", "delay_ms", "loss", "outage_per_min", "outage_s", "seed", "distance_m", "time_s", "wait_s", "stops", "asked", "finished"])
                w.writerow([self.mode, self.tag["delay_ms"], self.tag["loss"], self.tag["outage_per_min"], self.tag["outage_s"], self.tag["seed"],
                            round(self.x, 1), round(self.t, 1), round(self.wait, 1), self.stops, self.asked, int(self.x >= self.goal)])
            raise SystemExit


def main():
    rclpy.init()
    node = Walker()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    node.destroy_node()


if __name__ == "__main__":
    main()
