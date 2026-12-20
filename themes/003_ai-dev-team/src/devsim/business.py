"""開発の外側: 営業、納品後の保守、そして 1 人で請け負う開発者の 3 年間。

- lifecycle_cost(): 案件 1 件について、営業と保守の手間を開発の結果に足す(体制どうしの比較用)。
- SoloBusiness: 1 人の開発者が、営業して案件を取り、複数の案件をかけ持ちし、納品後の不具合に対応する。
  案件ごとの開発は model.Simulation をそのまま動かし、本人の 1 時間をどの案件に使うかだけをここで決める
  (本人がいない間も、エージェントは動き続ける)。
- 型(archetype)は 2 種類ある。(1) 経験者: IT 企業で開発と営業の経験があり、人脈と知名度があって、最初からふつうに仕事が来る人。
  営業は「決まった時間をかければ受注できる」と置く。(2) 未経験から始める人(market: crowd): 実績も人脈もなく、
  公募の小さな仕事に応募する。応募 1 件ごとに、通るかどうかを乱数で決める(通る確率 = 基準の確率 × 評判)。
  最初に講座の代金を払う、1 件も取れないままやめる、といった経過もここで扱う。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .model import HOURS_PER_MONTH, Simulation


def standard_months(pm: float) -> float:
    """JUAS の標準工期(顧客が「これくらいかかる」と思っている期間の目安)。"""
    return 3.23 * pm ** (1 / 3)


def sales_hours_per_win(pm: float, S: dict) -> float:
    """受注 1 件を取るのにかかる営業の時間(失注した提案の分を含む)。"""
    return (S["base_h"] + S["frac_of_work"] * pm * HOURS_PER_MONTH) / S["win_rate"]


def lifecycle_cost(cfg: dict, r: dict, nominal_pm: float, ai_share: float, style_rigor: float) -> dict:
    """開発の結果 r に、営業と保守(納品後 years 年)の手間と費用を足す。

    保守は 2 つに分ける。(1) 残存バグへの対応: 件数に比例。エージェントが書いて人がよく読んでいないコードは直しにくい。
    (2) 機能の追加・変更への対応: 規模に比例。既存コードの改修なので、AI の効き目は小さい。
    """
    B, c = cfg["business"], cfg["cost"]
    S, Mt = B["sales"], B["maintenance"]
    sales_h = sales_hours_per_win(nominal_pm, S) * (1 - S["ai_share"] * ai_share)
    unfamiliar = 1.0 + Mt["unfamiliar_factor"] * ai_share * max(0.0, 1.0 - style_rigor)
    corrective_h = r["n_escaped"] * Mt["incident_h"] * unfamiliar * Mt["surface_share"] / (1 - Mt["regress"])
    enhance_h = nominal_pm * HOURS_PER_MONTH * Mt["enhance_per_year"] * Mt["years"] * (1 - Mt["ai_gain_existing"] * ai_share)
    maint_h = corrective_h + enhance_h
    dev_h = r["human_pm"] * HOURS_PER_MONTH
    total_h = sales_h + dev_h + maint_h
    return {"sales_pm": sales_h / HOURS_PER_MONTH, "maint_pm": maint_h / HOURS_PER_MONTH, "corrective_pm": corrective_h / HOURS_PER_MONTH,
            "life_pm": total_h / HOURS_PER_MONTH, "life_cost": total_h / HOURS_PER_MONTH * c["human_yen_month"] + r["cost_ai"],
            "life_months": r["months"] + S["lead_months"]}


@dataclass
class Contract:
    id: int
    pm: float
    existing: bool
    price: float
    quoted_h: float
    sim: Simulation
    t_start: float
    state: str = "dev"              # dev → warranty → closed / cancelled
    t_done: float | None = None
    agent_hours_billed: float = 0.0
    late_h: float = 0.0


@dataclass
class Month:
    cash: float = 0.0
    ai_cost: float = 0.0
    hours: dict = field(default_factory=dict)
    won: int = 0
    delivered: int = 0
    late: int = 0
    cancelled: int = 0
    incidents: int = 0
    active: int = 0
    backlog_h: float = 0.0


class SoloBusiness:
    """1 人で請け負う開発者の経過。1 ステップ = 本人の稼働 1 時間。"""

    def __init__(self, cfg: dict, key: str, seed: int, estimates: dict | None = None):
        self.cfg = cfg
        self.B = B = cfg["business"]
        self.arch = A = B["solo"]["archetypes"][key]
        self.key = key
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.estimates = estimates or {}
        self.t = 0.0
        self.contracts: list[Contract] = []
        self.incidents: list[tuple[float, float]] = []       # (起きる時刻, 対応にかかる時間)
        self.incident_left = 0.0
        self.sales_left = 0.0
        self.pending: dict | None = None                     # いま営業している案件
        self.start_at: list[tuple[float, dict]] = []         # 受注済みで開始待ち
        self.So = {**B["solo"], **A.get("solo_over", {})}    # 型ごとの上書き(請負の単価、評判の上限、新規/既存の割合 など)
        self.S = {**B["sales"], **A.get("sales_over", {})}   # 営業の設定の上書き
        self.crowd = A.get("crowd")                          # 公募に応募して仕事を取る型(未経験から始める人)の設定。無ければ経験者
        self.reputation = float(A.get("reputation0", 1.0))
        self.upfront_cost = float(A.get("upfront_cost", 0.0))
        self.seat_yen = float(A.get("seat_yen_month", cfg["ai"]["seat_yen_month"])) if A["ai"] else 0.0
        self.quit_month: float | None = None                 # 1 件も取れないまま、やめた月
        self.first_win_month: float | None = None
        self.n_proposals = 0
        self.proposals_this_month = 0
        self.current: Contract | None = None
        self.block_left = 0.0
        self.months: list[Month] = []
        self.log: list[tuple[float, str]] = []
        self.n_id = 0
        self.big_taken = False
        style = cfg["styles"][A["style"]]["ai"] if A["ai"] else {}
        self.ai_over = {**style, **A.get("ai_over", {})}
        self.team = {"humans": 1, "ai_users": 1 if A["ai"] else 0, "agents_per_user": A.get("agents", 0)}

    # ------------------------------------------------------------ 営業

    def _phase(self) -> dict:
        """いまの時期に狙う案件(「調子に乗って大きな仕事を取りにいく」などの切り替え)。"""
        month = self.t / HOURS_PER_MONTH
        ph = self.arch["phases"][0]
        for p in self.arch["phases"]:
            if month >= p["from_month"]:
                ph = p
        return ph

    def _quote_months(self, pm: float, existing: bool, parallel: int) -> float:
        """見積もる納期。堅実な人は自分の実績から、強気な人は「標準工期の何分の 1」で言う。"""
        A = self.arch
        if A["quote"]["mode"] == "claimed":
            return standard_months(pm) / A["quote"]["speedup"]
        est = self.estimates[(pm, existing)]
        return est * A["quote"]["buffer"] * (1.0 + A["quote"]["parallel_pad"] * (parallel - 1))

    def _seek(self) -> None:
        ph = self._phase()
        active = sum(1 for c in self.contracts if c.state == "dev") + len(self.start_at)
        if self.pending is not None or active >= ph["parallel"] + 1:      # 次の 1 件までは先に取っておく(手が空いてから探すと間が空く)
            return
        if self.quit_month is not None:
            return
        S = self.S
        if self.crowd:
            Cw = self.crowd
            if self.first_win_month is None and self.t / HOURS_PER_MONTH >= Cw.get("give_up_months", 1e9):
                self.quit_month = self.t / HOURS_PER_MONTH           # 1 件も取れないまま、やめる
                self.log.append((self.t, f"撤退: {self.n_proposals} 件応募して、1 件も取れなかった"))
                return
            if self.proposals_this_month >= Cw["proposals_per_month"]:
                return                                                # 今月は、応募できる公募がもう無い
            pm = float(self.rng.choice(ph["sizes"]))
            existing = bool(self.rng.random() < self.So["existing_share"])
            self.pending = {"pm": pm, "existing": existing, "quote": self._quote_months(pm, existing, ph["parallel"])}
            self.sales_left = Cw["proposal_h"]
            self.proposals_this_month += 1
            self.n_proposals += 1
            return
        pm = float(self.rng.choice(ph["sizes"]))
        big = self.arch.get("big")
        if big and not self.big_taken and self.t / HOURS_PER_MONTH >= big["from_month"]:
            pm, self.big_taken = float(big["pm"]), True
        existing = bool(self.rng.random() < self.So["existing_share"])
        quote = self._quote_months(pm, existing, ph["parallel"])
        if quote > standard_months(pm) * self.So["quote_tolerance"]:
            # 顧客が待てる期間を超える見積もりは通らない。小さい案件に切り替える
            pm = float(min(ph["sizes"]))
            quote = self._quote_months(pm, existing, ph["parallel"])
        appeal = self.arch.get("appeal", 1.0)
        self.pending = {"pm": pm, "existing": existing, "quote": quote}
        self.sales_left = sales_hours_per_win(pm, S) / (self.reputation * appeal) * (1 - S["ai_share"] * (1 if self.arch["ai"] else 0))

    def _won(self) -> None:
        p, S = self.pending, self.S
        self.pending = None
        if self.crowd:                                           # 応募が通るかどうか。評判(実績・知名度)が上がるほど通りやすい
            if self.rng.random() >= min(1.0, self.crowd["win_rate"] * self.reputation * self.arch.get("appeal", 1.0)):
                return
            if self.first_win_month is None:
                self.first_win_month = self.t / HOURS_PER_MONTH
        self.start_at.append((self.t + S["lead_months"] * HOURS_PER_MONTH * float(self.rng.uniform(0.5, 1.5)), p))
        self.months[-1].won += 1

    def _start(self, p: dict) -> None:
        cfg, A = self.cfg, self.arch
        price = p["pm"] * self.So["price_per_pm"] * A.get("price_factor", 1.0)
        sim = Simulation(cfg, self.So["genre"], p["pm"], p["existing"], self.team, int(self.rng.integers(1 << 30)), {"ai": self.ai_over})
        c = Contract(self.n_id, p["pm"], p["existing"], price, p["quote"] * HOURS_PER_MONTH, sim, self.t)
        self.n_id += 1
        self.contracts.append(c)
        self.log.append((self.t, f"開始: {p['pm']:.0f} 人月の案件({'既存' if p['existing'] else '新規'})。約束の納期 {p['quote']:.1f} か月、{price / 1e4:.0f} 万円"))

    # ------------------------------------------------------------ 納品・解約・保守

    def _delivered(self, c: Contract) -> None:
        So, m = self.So, self.months[-1]
        c.state, c.t_done = "warranty", self.t
        late_h = max(0.0, (self.t - c.t_start) - c.quoted_h)
        c.late_h = late_h
        damages = c.price * So["late_rate_year"] * late_h / (HOURS_PER_MONTH * 12)
        m.cash += c.price - min(damages, c.price)
        m.delivered += 1
        if late_h > So["late_tolerance"] * c.quoted_h:
            m.late += 1
            self.reputation = max(So["rep_min"], self.reputation * So["rep_late"])
        else:
            self.reputation = min(So["rep_max"], self.reputation * So["rep_ontime"])
        self.log.append((self.t, f"検収: {c.pm:.0f} 人月の案件。{(self.t - c.t_start) / HOURS_PER_MONTH:.1f} か月(約束 {c.quoted_h / HOURS_PER_MONTH:.1f})"
                                 + (f"、遅延 {late_h / HOURS_PER_MONTH:.1f} か月" if late_h > 0 else "") + f"。入金 {(c.price - min(damages, c.price)) / 1e4:.0f} 万円"))
        # 残存バグは、保証期間のあいだに不具合として表に出る
        Mt = {**self.B["maintenance"], **self.arch.get("maintenance_over", {})}
        n = int(self.rng.binomial(c.sim.result()["n_escaped"], Mt["surface_share"]))
        unfamiliar = 1.0 + Mt["unfamiliar_factor"] * (1 if self.arch["ai"] else 0) * max(0.0, 1.0 - self.ai_over.get("rigor", 1.0))
        for _ in range(n):
            when = self.t + float(self.rng.exponential(Mt["surface_mean_months"])) * HOURS_PER_MONTH
            if when < self.t + So["warranty_months"] * HOURS_PER_MONTH:
                self.incidents.append((when, Mt["incident_h"] * unfamiliar / (1 - Mt["regress"]) * float(self.rng.lognormal(0.0, 0.5))))
        self.incidents.sort()

    def _check_cancel(self) -> None:
        """月に 1 回: 約束を大きく過ぎた案件は、顧客が解約することがある(入金なし)。"""
        So = self.So
        for c in self.contracts:
            if c.state == "dev" and (self.t - c.t_start) > c.quoted_h * (1 + So["cancel_grace"]) and self.rng.random() < So["cancel_prob_month"]:
                c.state = "cancelled"
                self.months[-1].cancelled += 1
                self.reputation = max(So["rep_min"], self.reputation * So["rep_cancel"])
                self.log.append((self.t, f"解約: {c.pm:.0f} 人月の案件。{(self.t - c.t_start) / HOURS_PER_MONTH:.1f} か月たっても終わらず(約束 {c.quoted_h / HOURS_PER_MONTH:.1f})。入金なし"))
                if self.current is c:
                    self.current = None

    # ------------------------------------------------------------ 1 時間

    def _choose(self) -> tuple[str, Contract | None]:
        if self.incident_left > 1e-9:
            return "incident", None
        dev = [c for c in self.contracts if c.state == "dev"]
        if self.current is not None and self.current.state == "dev" and self.block_left > 0 and self.current.sim.human_backlog() > 1e-9:
            return "project", self.current
        waiting = [c for c in dev if c.sim.human_backlog() > 1e-9]
        if waiting:
            c = min(waiting, key=lambda c: c.t_start + c.quoted_h)      # 納期の近い順
            return "project", c
        if self.sales_left > 1e-9:
            return "sales", None
        return "idle", None

    def step(self) -> None:
        if self.t % HOURS_PER_MONTH == 0:
            self.months.append(Month(hours={k: 0.0 for k in ("project", "incident", "sales", "idle", "switch")}))
            self.proposals_this_month = 0
            if self.t == 0 and self.upfront_cost:
                self.months[-1].cash -= self.upfront_cost         # 始める前に払う講座・教材の代金
                self.log.append((0.0, f"講座・教材の代金 {self.upfront_cost / 1e4:.0f} 万円を払う"))
            if self.t > 0:
                self._check_cancel()
        m = self.months[-1]
        while self.start_at and self.start_at[0][0] <= self.t and sum(1 for c in self.contracts if c.state == "dev") < self._phase()["parallel"]:
            self._start(self.start_at.pop(0)[1])
        while self.incidents and self.incidents[0][0] <= self.t:
            self.incident_left += self.incidents.pop(0)[1]
            m.incidents += 1
            So = self.So                                         # 納品後の不具合は、評判(次の仕事の取りやすさ)を下げる
            self.reputation = max(So["rep_min"], self.reputation * So.get("rep_incident", 1.0))
        self._seek()
        kind, c = self._choose()
        avail = 1.0
        if kind == "project":
            if c is not self.current:
                lost = self.So["switch_h"] if self.current is not None else 0.0     # 頭の切り替え
                avail -= lost
                m.hours["switch"] += lost
                self.current, self.block_left = c, self.So["min_block_h"]
            self.block_left -= 1.0
            m.hours["project"] += avail
        elif kind == "incident":
            self.incident_left = max(0.0, self.incident_left - 1.0)
            m.hours["incident"] += 1.0
            self.current = None
        elif kind == "sales":
            self.sales_left -= 1.0
            m.hours["sales"] += 1.0
            if self.sales_left <= 1e-9:
                self._won()
        else:
            m.hours["idle"] += 1.0
        for x in self.contracts:
            if x.state != "dev":
                continue
            x.sim.avail[0] = avail if x is c else 0.0
            x.sim.step()
            if x.sim.finished:
                self._delivered(x)
        self.t += 1.0

    def run(self, months: int | None = None) -> dict:
        months = months or self.So["months"]
        ai = self.cfg["ai"]
        last_agent = 0.0
        for _ in range(months):
            for _ in range(int(HOURS_PER_MONTH)):
                self.step()
            m = self.months[-1]
            total_agent = sum(c.sim.agent_hours for c in self.contracts)
            seat = 0.0 if self.quit_month is not None else self.seat_yen                # やめたあとは、AI の席の料金も払わない
            m.ai_cost = seat + (total_agent - last_agent) * ai["agent_hour_yen"]
            last_agent = total_agent
            m.active = sum(1 for c in self.contracts if c.state == "dev")
            m.backlog_h = sum(c.sim.human_backlog() for c in self.contracts if c.state == "dev") + self.incident_left
        return self.summary()

    def summary(self) -> dict:
        ms = self.months
        profit = np.array([m.cash - m.ai_cost for m in ms])
        roll = np.convolve(profit, np.ones(3) / 3, mode="valid") if len(profit) >= 3 else profit
        hours = {k: sum(m.hours[k] for m in ms) for k in ms[0].hours}
        return {"profit": profit.tolist(), "cash": [m.cash for m in ms], "total": float(profit.sum()), "cash_total": float(sum(m.cash for m in ms)), "ai_cost_total": float(sum(m.ai_cost for m in ms)), "peak3": float(roll.max()), "peak3_month": int(roll.argmax()) + 3,
                "last12": float(profit[-12:].mean()), "first12": float(profit[:12].mean()), "delivered": sum(m.delivered for m in ms), "late": sum(m.late for m in ms),
                "cancelled": sum(m.cancelled for m in ms), "won": sum(m.won for m in ms), "incidents": sum(m.incidents for m in ms),
                "hours": hours, "backlog_h": [m.backlog_h for m in ms], "active": [m.active for m in ms], "reputation": self.reputation,
                "unfinished": sum(1 for c in self.contracts if c.state == "dev"), "quit_month": self.quit_month, "first_win_month": self.first_win_month,
                "n_proposals": self.n_proposals, "upfront_cost": self.upfront_cost, "reputation_end": self.reputation, "log": [(t / HOURS_PER_MONTH, s) for t, s in self.log]}


def solo_estimates(cfg: dict, key: str, n: int = 4) -> dict:
    """堅実な人の見積もりの元: その人の進め方で、案件を 1 件だけ抱えたときにかかる期間(規模・新規/既存ごと)。"""
    B = cfg["business"]
    A = B["solo"]["archetypes"][key]
    style = cfg["styles"][A["style"]]["ai"] if A["ai"] else {}
    over = {"ai": {**style, **A.get("ai_over", {})}}
    genre = {**B["solo"], **A.get("solo_over", {})}["genre"]
    team = {"humans": 1, "ai_users": 1 if A["ai"] else 0, "agents_per_user": A.get("agents", 0)}
    sizes = sorted({float(s) for p in A["phases"] for s in p["sizes"]})
    out = {}
    for pm in sizes:
        for existing in (False, True):
            runs = [Simulation(cfg, genre, pm, existing, team, cfg["seed"] + 1000 + i, over).run(max_hours=HOURS_PER_MONTH * 12 * 10)["months"] for i in range(n)]
            out[(pm, existing)] = float(np.mean(runs))
    return out
