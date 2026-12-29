"""買い物の道のりを歩くロボットの「本当の動き」と、センサーの値を作るノード。

家(屋内)→ 道(屋外)→ 店(屋内)→ 道 → 家 と歩く。本当の位置は誤差なしで進め、そこから次を作って流す。
  /leg_odom   脚の動きから求めた速さと向きの変化(歩幅の誤差、足の滑り)
  /imu        角速度(ゆっくり動く偏りつき)
  /gnss       衛星測位の位置(屋外だけ。建物の近くでは誤差が大きい)
  /visual_fix カメラで地図と照合して得た位置と向き(地図のある場所の近くで、ときどき)
  /truth      本当の位置(評価用)   /clock  計算の中の時刻   /done  歩き終えた合図
ロボットは本当の位置を使って道をたどる(推定の誤差で道をそれる効果は入れていない)。
"""

import math
import random

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool

# 道のり [m]。(x, y, 場所)。場所: home / street / canyon(建物にはさまれた道)/ shop
ROUTE = [(0, 0, "home"), (8, 0, "home"), (8, 6, "home"), (14, 6, "street"), (120, 6, "street"), (120, 150, "canyon"), (300, 150, "canyon"), (300, 330, "street"),
         (420, 330, "street"), (420, 338, "shop"), (450, 338, "shop"), (450, 352, "shop"), (424, 352, "shop"), (424, 338, "shop"), (420, 330, "street"),
         (300, 330, "street"), (300, 150, "canyon"), (120, 150, "canyon"), (120, 6, "street"), (14, 6, "street"), (8, 6, "home"), (8, 0, "home"), (0, 0, "home")]


def stamp(msg_time, t: float):
    msg_time.sec = int(t)
    msg_time.nanosec = int((t - int(t)) * 1e9)


class WorldSim(Node):
    def __init__(self):
        super().__init__("world_sim")
        g = lambda n, d: self.declare_parameter(n, d).value      # noqa: E731
        self.rng = random.Random(g("seed", 1))
        self.dt, self.speedup = 1.0 / g("rate_hz", 20.0), g("speedup", 20.0)
        self.v = g("walk_speed", 1.0)
        self.p = {k: g(k, d) for k, d in (("step_scale_sd", 0.03), ("leg_v_noise", 0.05), ("leg_w_noise", 0.08), ("slip_per_s", 0.02), ("slip_gain", 0.3), ("slip_s", 0.6),
                                          ("gyro_noise", 0.01), ("gyro_bias_walk", 5.0e-6), ("gnss_sd_open", 3.0), ("gnss_sd_canyon", 10.0), ("gnss_hz", 1.0),
                                          ("visual_hz", 0.5), ("visual_sd", 0.3), ("visual_yaw_sd", 0.05), ("visual_prob_home", 0.8), ("visual_prob_shop", 0.3), ("visual_prob_street", 0.1))}
        self.pub = {"clock": self.create_publisher(Clock, "/clock", 10), "odom": self.create_publisher(Odometry, "/leg_odom", 50), "imu": self.create_publisher(Imu, "/imu", 50),
                    "gnss": self.create_publisher(PoseWithCovarianceStamped, "/gnss", 10), "vis": self.create_publisher(PoseWithCovarianceStamped, "/visual_fix", 10),
                    "truth": self.create_publisher(Odometry, "/truth", 50), "done": self.create_publisher(Bool, "/done", 1)}
        self.t, self.x, self.y, self.yaw, self.seg = 0.0, 0.0, 0.0, 0.0, 0
        self.scale = 1.0 + self.rng.gauss(0.0, self.p["step_scale_sd"])      # 歩幅の見積もりのずれ(その日のあいだ一定)
        self.bias, self.slip_left, self.next_gnss, self.next_vis, self.finished = 0.0, 0.0, 0.0, 0.0, 0
        self.wait_ticks = int(g("start_delay_s", 4.0) / (self.dt / self.speedup))      # 推定のノードが立ち上がるまで、歩き出さずに待つ
        self.timer = self.create_timer(self.dt / self.speedup, self.tick)

    def tick(self):
        if self.wait_ticks > 0:
            self.wait_ticks -= 1
            return
        if self.finished:
            self.finished += 1
            self.pub["done"].publish(Bool(data=True))
            if self.finished > 20:
                raise SystemExit
            return
        p, dt, rng = self.p, self.dt, self.rng
        tx, ty, zone = ROUTE[self.seg + 1]
        zone = ROUTE[self.seg][2] if ROUTE[self.seg][2] != "street" else zone
        want = math.atan2(ty - self.y, tx - self.x)
        err = math.atan2(math.sin(want - self.yaw), math.cos(want - self.yaw))
        w = max(-1.5, min(1.5, 3.0 * err))
        v = self.v if abs(err) < 0.5 else 0.2
        self.yaw += w * dt
        self.x += v * math.cos(self.yaw) * dt
        self.y += v * math.sin(self.yaw) * dt
        self.t += dt
        if math.hypot(tx - self.x, ty - self.y) < 0.4:
            self.seg += 1
            if self.seg >= len(ROUTE) - 1:
                self.finished = 1
                return
        c = Clock()
        stamp(c.clock, self.t)
        self.pub["clock"].publish(c)

        if self.slip_left <= 0 and rng.random() < p["slip_per_s"] * dt:
            self.slip_left = p["slip_s"]
        slip = 1.0 + p["slip_gain"] if self.slip_left > 0 else 1.0       # 足が滑ると、脚は実際より多く進んだと思う
        self.slip_left -= dt
        od = Odometry()
        stamp(od.header.stamp, self.t)
        od.header.frame_id, od.child_frame_id = "odom", "base_link"
        od.twist.twist.linear.x = v * self.scale * slip + rng.gauss(0.0, p["leg_v_noise"])
        od.twist.twist.angular.z = w + rng.gauss(0.0, p["leg_w_noise"])
        cov = [0.0] * 36
        cov[0], cov[7], cov[35] = 0.05 ** 2, 0.02 ** 2, p["leg_w_noise"] ** 2
        od.twist.covariance = cov
        self.pub["odom"].publish(od)

        self.bias += rng.gauss(0.0, p["gyro_bias_walk"]) * math.sqrt(dt)
        im = Imu()
        stamp(im.header.stamp, self.t)
        im.header.frame_id = "base_link"
        im.angular_velocity.z = w + self.bias + rng.gauss(0.0, p["gyro_noise"])
        im.angular_velocity_covariance = [0.0] * 8 + [p["gyro_noise"] ** 2]
        im.orientation_covariance = [-1.0] + [0.0] * 8
        self.pub["imu"].publish(im)

        if self.t >= self.next_gnss:
            self.next_gnss += 1.0 / p["gnss_hz"]
            if zone in ("street", "canyon"):
                sd = p["gnss_sd_open"] if zone == "street" else p["gnss_sd_canyon"]
                self.pub["gnss"].publish(self.pose(self.x + rng.gauss(0, sd), self.y + rng.gauss(0, sd), None, sd, 0.0))
        if self.t >= self.next_vis:
            self.next_vis += 1.0 / p["visual_hz"]
            prob = {"home": p["visual_prob_home"], "shop": p["visual_prob_shop"]}.get(zone, p["visual_prob_street"])
            if rng.random() < prob:
                sd = p["visual_sd"]
                self.pub["vis"].publish(self.pose(self.x + rng.gauss(0, sd), self.y + rng.gauss(0, sd), self.yaw + rng.gauss(0, p["visual_yaw_sd"]), sd, p["visual_yaw_sd"]))

        tr = Odometry()
        stamp(tr.header.stamp, self.t)
        tr.header.frame_id, tr.child_frame_id = "odom", zone
        tr.pose.pose.position.x, tr.pose.pose.position.y = self.x, self.y
        tr.pose.pose.orientation.z, tr.pose.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        self.pub["truth"].publish(tr)

    def pose(self, x, y, yaw, sd, yaw_sd):
        m = PoseWithCovarianceStamped()
        stamp(m.header.stamp, self.t)
        m.header.frame_id = "odom"
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        yaw = 0.0 if yaw is None else yaw
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        cov = [0.0] * 36
        cov[0], cov[7], cov[35] = sd ** 2, sd ** 2, max(yaw_sd, 1e-3) ** 2
        m.pose.covariance = cov
        return m


def main():
    rclpy.init()
    node = WorldSim()
    try:
        rclpy.spin(node)
    except (SystemExit, KeyboardInterrupt):
        pass
    node.destroy_node()


if __name__ == "__main__":
    main()
