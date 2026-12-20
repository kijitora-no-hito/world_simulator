"""ソフトウェア開発チームのマルチエージェントシミュレーション。

人(Human)と AI エージェント(Agent)が、作業(Task)を取り合って進める。1 ステップ = 人の稼働 1 時間。

作業 1 件は次の工程を順に通る。かっこ内は誰がやるか。

    仕様・設計(人) → [顧客の回答待ち] → 実装(人、または 人が指示 → エージェント)
      → [エージェントが失敗したら人が立て直す] → [エージェントの成果を持ち主が確認]
      → 相互レビュー(持ち主以外の人) → 検証(自動化できる分はエージェント、残りは人)
      → [遊んでみて作り直し] → 完了

実装で欠陥が混入し、確認・レビュー・検証で確率的に見つかる。見つかれば手直しの工程が入る。
見つからなかった欠陥は「残存」として数える。同じモジュールで並行する作業が多いほど、衝突の手直しが増える。
人は、チームの人数に応じた割合の時間を調整(会議・連絡)に取られる。

この段階では「人が仕事を選ぶ順番」は固定の方針(下流の仕事を先に片づける)で、学習や交渉はしない。
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

HOURS_PER_MONTH = 160.0   # 1 人月 = 20 日 × 8 時間
HUMAN_KINDS = ("req", "spec", "impl", "steer", "rescue", "check", "review", "verify", "fix", "setup", "deliver")


@dataclass
class Task:
    id: int
    module: int
    size: float                      # 平均的な人が新規開発で実装するのにかかる時間 [h]
    deps: list[int] = field(default_factory=list)
    children: list[int] = field(default_factory=list)
    n_dep_left: int = 0
    owner: int = -1                  # 仕様を書いた人(持ち主)
    by_agent: bool = False
    parts: int = 1                   # エージェントに渡すとき、いくつに割るか
    parts_left: int = 0
    retries: int = 0
    latent: int = 0                  # まだ見つかっていない欠陥
    redone: bool = False
    scale: float = 1.0               # 作り直しのときは小さくなる
    in_flight: bool = False          # 実装開始〜検証完了の間(衝突の判定に使う)
    done: bool = False
    t_ready: float = 0.0
    t_done: float = 0.0
    stage: str = "new"               # いまいる工程(アニメーション用の記録。計算には使わない)


@dataclass
class Job:
    kind: str
    task: Task
    hours: float                     # 残りの作業量(その作業者の標準速度での時間)
    queued_at: float = 0.0


@dataclass
class Human:
    id: int
    uses_ai: bool
    max_agents: int                  # 持っているエージェントの数(管理役を含む)
    speed: float
    workers: int = 0                 # そのうち作業役の数
    managers: int = 0                # そのうち管理役の数
    job: Job | None = None
    own: dict = field(default_factory=dict)        # 持ち主だけができる仕事: 種類 → deque[Job]
    agent_queue: deque = field(default_factory=deque)
    agents_busy: int = 0
    agent_jobs: list = field(default_factory=list)


def manager_count(n_agents: int, share: float) -> int:
    """エージェント n_agents 体のうち、管理役にする数。作業役を 1 体は残す(1 体以下なら管理役は置けない)。"""
    if n_agents < 2:
        return 0
    return int(min(n_agents - 1, max(1, round(n_agents * share))))


def coordination_overhead(n_humans: int, c: dict) -> float:
    """調整(会議・連絡)に取られる時間の割合。小さな組に分かれ、階層が増えるごとに上乗せする。"""
    if n_humans <= 1:
        return c["base"]
    group = min(n_humans, c["group_size"])
    levels = max(0, math.ceil(math.log(n_humans) / math.log(c["group_size"]) - 1e-9) - 1)
    return min(c["max"], c["base"] + c["per_member"] * (group - 1) + c["per_level"] * levels)


def agent_success_prob(size_h: float, h50: float, slope: float) -> float:
    """エージェントが人の助けなしに作業をやり遂げる確率。作業が長いほど下がる(METR の「時間の地平」の形)。"""
    return 1.0 / (1.0 + (size_h / h50) ** slope)


def build_tasks(rng: np.random.Generator, nominal_pm: float, G: dict, W: dict, existing: bool, P: dict) -> list[Task]:
    """名目の規模(人月)になるまで作業を作り、モジュールと依存関係を付ける。

    名目の規模 = 欠陥も調整もなく、平均的な人だけで全工程をこなしたときの総時間。
    """
    per_size = G["req_ratio"] + G["spec_ratio"] + comp_human(W, existing) + P["review_ratio"] * comp_human(W, existing) + G["test_ratio"] * test_scale(W, existing)
    target = nominal_pm * HOURS_PER_MONTH / per_size
    mu = math.log(P["task_median_h"])
    sizes = []
    while sum(sizes) < target:
        sizes.append(float(np.clip(rng.lognormal(mu, P["task_sigma"]), P["task_min_h"], P["task_max_h"])))
    sizes[-1] = max(P["task_min_h"], sizes[-1] - (sum(sizes) - target))
    n = len(sizes)
    n_mod = max(1, round(n / P["tasks_per_module"]))
    tasks = [Task(i, int(rng.integers(n_mod)), s) for i, s in enumerate(sizes)]
    last_in_module: dict[int, list[int]] = {}
    for t in tasks:
        prev = last_in_module.setdefault(t.module, [])
        k = int(rng.integers(0, P["max_deps"] + 1)) if prev else 0
        if prev and k:
            t.deps = [int(x) for x in rng.choice(prev[-P["dep_window"]:], size=min(k, len(prev[-P["dep_window"]:])), replace=False)]
        if t.id >= P["foundation_tasks"] and t.id % n_mod == t.module and not t.deps:
            t.deps = [int(rng.integers(min(P["foundation_tasks"], t.id)))] if t.id else []   # 土台の作業に依存
        prev.append(t.id)
    for t in tasks:
        t.n_dep_left = len(t.deps)
        for d in t.deps:
            tasks[d].children.append(t.id)
    return tasks


def comp_human(W: dict, existing: bool) -> float:
    """人の実装時間の倍率。既存のコードがあると、読んで理解する時間が上乗せされる。"""
    return 1.0 + (W["existing"]["comprehension_human"] if existing else 0.0)


def comp_agent(W: dict, existing: bool) -> float:
    return 1.0 + (W["existing"]["comprehension_agent"] if existing else 0.0)


def test_scale(W: dict, existing: bool) -> float:
    return W["existing"]["test_factor"] if existing else 1.0


class Simulation:
    """1 つの開発プロジェクトを最後まで進める。"""

    def __init__(self, cfg: dict, genre: str, nominal_pm: float, existing: bool, team: dict, seed: int, overrides: dict | None = None):
        self.P = P = _merged(cfg["process"], (overrides or {}).get("process"))
        self.L = L = _merged(cfg["lifecycle"], (overrides or {}).get("lifecycle"))
        self.nominal_pm = nominal_pm
        self.A = _merged(cfg["ai"], (overrides or {}).get("ai"))
        self.G = _merged(cfg["genres"][genre], (overrides or {}).get("genre"))
        self.W = cfg
        self.existing = existing
        self.hc = comp_human(cfg, existing)   # 既存コードがあると、人が読んで判断する仕事はどれも重くなる
        self.ha = self.hc * (cfg["existing"]["ai_handling_factor"] if existing else 1.0)   # エージェントへの指示・確認・立て直しは、暗黙の決まりごとを伝えて確かめる分さらに重い
        self.rng = rng = np.random.default_rng(seed)
        self.tasks = build_tasks(rng, nominal_pm, self.G, cfg, existing, P)
        n = team["humans"]
        n_ai = team.get("ai_users", 0)
        self.humans = [Human(i, i < n_ai, team.get("agents_per_user", 0) if i < n_ai else 0,
                             float(np.clip(rng.lognormal(0.0, P["skill_sigma"]), 0.5, 2.0)) if P["skill_sigma"] > 0 else 1.0)
                       for i in range(n)]
        per = team.get("agents_per_user", 0)
        n_mgr = manager_count(per, self.A["manager_share"]) if self.A["manager"] else 0
        self.managed = n_mgr > 0                      # 管理役のエージェントがいる(1 体しか持っていなければ、管理役は置けない)
        for h in self.humans:
            h.own = {k: deque() for k in ("rescue", "check", "steer", "fix", "impl", "selfreview")}
            h.managers = n_mgr if h.max_agents else 0
            h.workers = h.max_agents - h.managers
        self.overhead = coordination_overhead(n, P["coordination"]) if P["coordination"]["enabled"] else 0.0
        self.any_q = {k: deque() for k in ("spec", "review", "verify")}
        self.waiting: list[tuple[float, Task]] = []
        self.t = 0.0
        self.n_done = 0
        self.module_wip: dict[int, int] = {}
        self.hours = {k: 0.0 for k in HUMAN_KINDS + ("idle", "coordination")}
        self.agent_hours = 0.0
        self.count = {k: 0 for k in ("defects", "found_check", "found_review", "found_verify", "escaped", "agent_tasks", "agent_fail", "conflicts", "redo", "human_tasks", "agent_retry", "kept_by_human", "split_tasks", "found_areview", "changes", "found_accept")}
        self.wait_review = 0.0
        # 検証の仕組みを先に作る進め方: 最初に人が手間をかけ、できあがると機械が合否を判定できる割合が上がる
        ex = cfg["existing"]
        self.oracle_cap = self.G["oracle_cap"] * (ex["oracle_factor"] if existing else 1.0)
        self.oracle_ready = False
        self.setup_taken = False
        total_verify = sum(t.size for t in self.tasks) * self.G["test_ratio"] * test_scale(cfg, existing)
        self.setup_left = total_verify * self.A["oracle_setup_frac"] * (ex["oracle_setup_factor"] if existing else 1.0) if (self.A["oracle"] and n_ai > 0) else 0.0
        self.n_review = 0
        self.trace: list[dict] = []
        self.record = False                         # True にすると、誰が何をしていたか・何が起きたかを毎時間記録する(アニメーション用)
        self.events: list[tuple] = []               # (時刻, 種類, 作業の番号, 数)
        self.frames: list[dict] = []
        self.avail = [1.0] * n                      # 各人がこの案件に使える時間の割合(ほかの仕事に取られると下がる)
        self.hours["away"] = 0.0
        self.hours["released"] = 0.0
        # 要件定義: 顧客との打ち合わせ。顧客が付き合える速さより速くは進まない
        size_total = sum(t.size for t in self.tasks)
        self.size_total = size_total
        self.req_left = size_total * self.G["req_ratio"]
        months = L["req_pace_coef"] * nominal_pm ** (1 / 3) if L["enabled"] else 0.0
        months *= 1.0 - self.A["req_pace_gain"] * n_ai / n      # 理解用の資料を AI に作らせると、顧客との合意が少し早まる(使う人の割合に比例)
        self.req_per_week = self.req_left / (months * 52 / 12) if months > 0 else float("inf")
        self.req_quota = self.req_per_week
        self.phase = "req" if self.req_left > 1e-9 else "dev"
        self.change_left_h = 0.0
        self.t_req_done = self.t_dev_done = self.t_accepted = None
        self.accept_until = 0.0
        self.accept_fixing = 0
        self.deliver_left = 0.0
        self.n_original = len(self.tasks)
        self.n_orig_done = 0
        if self.phase == "dev":
            self._release_initial()

    # ------------------------------------------------------------ 開発の前後(要件定義・仕様変更・受入・納品)

    def _release_initial(self) -> None:
        self.phase = "dev"
        self.t_req_done = self.t
        for t in self.tasks:
            if t.n_dep_left == 0 and not t.done:
                self._enqueue_any("spec", t, self._spec_hours(t))

    def _monthly(self) -> None:
        """月に 1 回: 開発中なら、仕様変更で作業が増える(開発が長引くほど増える)。"""
        L = self.L
        if not L["enabled"] or self.phase != "dev" or L["change_rate_month"] <= 0:
            return
        if self.n_orig_done >= self.n_original:      # 元の作業がすべて終わったら仕様を凍結する(そうしないと、大きな案件では作業中の変更が常に残って終わらない)
            return
        self.change_left_h += L["change_rate_month"] * self.size_total
        while self.change_left_h >= self.P["task_median_h"]:
            size = float(np.clip(self.rng.lognormal(math.log(self.P["task_median_h"]), self.P["task_sigma"]), self.P["task_min_h"], self.P["task_max_h"]))
            self.change_left_h -= size
            t = Task(len(self.tasks), int(self.rng.integers(max(1, round(self.n_original / self.P["tasks_per_module"])))), size)
            self.tasks.append(t)
            self.count["changes"] += 1
            self._event("change", t)
            self._enqueue_any("spec", t, self._spec_hours(t))

    def _dev_finished(self) -> None:
        """全部の作業が終わった: 顧客の受入試験と、納品の作業に入る。"""
        L = self.L
        self.t_dev_done = self.t
        if not L["enabled"]:
            self.phase, self.t_accepted = "done", self.t
            return
        self.phase = "accept"
        self.accept_until = self.t + L["accept_coef"] * self.nominal_pm ** (1 / 3) * HOURS_PER_MONTH
        self.deliver_left = self.size_total * L["deliver_ratio"]
        for t in self.tasks:                              # 受入試験で顧客が見つけた欠陥は、直してから検収
            found = int(self.rng.binomial(t.latent, L["accept_find"])) if t.latent else 0
            if found:
                t.latent -= found
                self.count["escaped"] -= found
                self.count["found_accept"] += found
                self._event("found_accept", t, found)
                self.accept_fixing += 1
                self._fix(t, found * self.P["fix_h"] * L["accept_fix_factor"], "accepted")
        if self.accept_fixing:
            self.accept_until += L["reaccept_frac"] * L["accept_coef"] * self.nominal_pm ** (1 / 3) * HOURS_PER_MONTH

    def _check_accepted(self) -> None:
        if self.phase == "accept" and self.t >= self.accept_until and self.accept_fixing == 0 and self.deliver_left <= 1e-9:
            self.phase, self.t_accepted = "done", self.t

    def _event(self, kind: str, t: Task, n: int = 1) -> None:
        if self.record:
            self.events.append((self.t, kind, t.id, n))

    @property
    def finished(self) -> bool:
        return self.phase == "done"

    def human_backlog(self) -> float:
        """いま人の手を待っている仕事の量 [h](案件をかけ持ちする人が、どこへ行くか決めるのに使う)。"""
        h_ = sum(j.hours for q in self.any_q.values() for j in q)
        for h in self.humans:
            h_ += sum(j.hours for q in h.own.values() for j in q) + (h.job.hours if h.job else 0.0)
        if self.phase == "req":
            h_ += min(self.req_left, self.req_quota)
        if self.phase == "accept":
            h_ += self.deliver_left
        if self.setup_left > 0:
            h_ += self.setup_left
        return h_

    # ------------------------------------------------------------ 工程の作業量

    def _spec_hours(self, t: Task) -> float:
        return t.size * t.scale * self.G["spec_ratio"]

    def _enqueue_any(self, kind: str, t: Task, hours: float) -> None:
        t.stage = kind
        self.any_q[kind].append(Job(kind, t, hours, self.t))

    def _enqueue_own(self, kind: str, t: Task, hours: float) -> None:
        t.stage = kind
        self.humans[t.owner].own[kind].append(Job(kind, t, hours, self.t))

    def _enqueue_agent(self, kind: str, t: Task, hours: float) -> None:
        t.stage = "a_" + kind
        self.humans[t.owner].agent_queue.append(Job(kind, t, hours, self.t))

    # ------------------------------------------------------------ 工程の遷移

    def _after_spec(self, t: Task, h: Human) -> None:
        t.owner = h.id
        G = self.G
        if self.rng.random() < G["wait_prob"]:
            t.stage = "wait"
            self.waiting.append((self.t + float(self.rng.exponential(G["wait_mean_h"])), t))
        else:
            self._start_impl(t)

    # ---- 任せるかどうか、どう割るか(仕様に手を付けるときに決める)

    def _size_eff(self, t: Task) -> float:
        """エージェントにとっての作業の長さ(定型的でない・既存コードが大きいほど長い)。"""
        return t.size * t.scale * self.G["novelty"] * (self.W["existing"]["agent_difficulty"] if self.existing else 1.0)

    def _retry_prob(self) -> float:
        """失敗を機械が見つけて、エージェントが自分でやり直す確率。"""
        p = self.oracle_cap * self.A["oracle_retry"] if self.oracle_ready else self.A["auto_retry"]
        if self.managed:                            # 管理役のエージェントも失敗を見つけて、やり直させる
            p = 1.0 - (1.0 - p) * (1.0 - self.A["manager_retry"])
        return p

    def _plan(self, t: Task, h: Human) -> None:
        """この作業をエージェントに任せるか、いくつに割るかを決める。"""
        A = self.A
        t.by_agent, t.parts = False, 1
        if not (h.uses_ai and h.max_agents > 0):
            return
        size = t.size * t.scale
        k = 1
        if A["split"]:
            k = int(min(A["split_max"], max(1, math.ceil(self._size_eff(t) / (A["split_target"] * A["horizon_h"])), 1)))
            k = max(1, min(k, int(size // A["split_min_h"]) or 1))
        if A["select"]:
            p = agent_success_prob(self._size_eff(t) / k, A["horizon_h"], A["horizon_slope"])
            handle = size * self.ha * (A["steer_ratio"] * self._steer_share() * (1 + (A["split_overhead"] if k > 1 else 0.0)) + A["check_ratio"] * A["rigor"])
            rescue = (1 - p) * (1 - self._retry_prob()) * size * A["rescue_ratio"] * self.ha
            perceived = (handle + rescue) * (1.0 - A["optimism"])       # 過信: 任せたときの手間を小さく見積もる
            if perceived >= size * comp_human(self.W, self.existing) * A["select_margin"]:
                self.count["kept_by_human"] += 1
                return
        t.by_agent, t.parts = True, k

    def _steer_share(self) -> float:
        """指示の手間のうち、人に残る割合。管理役のエージェントがいれば、作業役への細かい指示は管理役が出す。"""
        return 1.0 - self.A["manager_steer"] if self.managed else 1.0

    def _start_impl(self, t: Task) -> None:
        A = self.A
        t.in_flight = True
        self.module_wip[t.module] = self.module_wip.get(t.module, 0) + 1
        size = t.size * t.scale
        if t.by_agent:
            self._enqueue_own("steer", t, size * A["steer_ratio"] * self._steer_share() * self.ha * (1 + (A["split_overhead"] if t.parts > 1 else 0.0)))
        else:
            self._enqueue_own("impl", t, size * comp_human(self.W, self.existing))

    def _after_steer(self, t: Task) -> None:
        A = self.A
        spec_part = self._spec_hours(t) * A["spec_delegate"]                     # 任された仕様・設計もエージェントがやる
        work = t.size * t.scale * comp_agent(self.W, self.existing) * (1 + (A["split_tax"] if t.parts > 1 else 0.0)) + spec_part
        if self.managed:                                                          # 管理役のエージェント自身の作業(計画・割り振り・点検)
            work += t.size * t.scale * A["manager_overhead"]
        t.parts_left, t.retries = t.parts, 0
        if t.parts > 1:
            self.count["split_tasks"] += 1
        for _ in range(t.parts):
            self._enqueue_agent("part", t, work / t.parts)

    def _part_done(self, t: Task, job: Job) -> None:
        """エージェントが作業(またはその一片)を終えた。うまくいかなかったら、やり直すか、人が立て直す。"""
        A, rng = self.A, self.rng
        if rng.random() > agent_success_prob(self._size_eff(t) / t.parts, A["horizon_h"], A["horizon_slope"]):
            self.count["agent_fail"] += 1
            self._event("agent_fail", t)
            t.retries += 1
            retry = self._retry_prob()
            if retry > 0 and t.retries <= A["max_retries"] * t.parts and rng.random() < retry:
                self.count["agent_retry"] += 1
                self._enqueue_agent("part", t, t.size * t.scale * comp_agent(self.W, self.existing) / t.parts * A["retry_frac"])
            else:
                self._enqueue_own("rescue", t, t.size * t.scale / t.parts * A["rescue_ratio"] * self.ha)
            return
        self._part_ok(t)

    def _part_ok(self, t: Task) -> None:
        t.parts_left -= 1
        if t.parts_left == 0:
            self._impl_complete(t)

    def _impl_complete(self, t: Task) -> None:
        """実装が終わった: 欠陥の混入、衝突の判定、次の工程へ。"""
        P, A, rng = self.P, self.A, self.rng
        rate = P["defects_per_h"] * (A["defect_factor"] if t.by_agent else 1.0) * (self.W["existing"]["defect_factor"] if self.existing else 1.0)
        n = int(rng.poisson(rate * t.size * t.scale))
        t.latent += n
        self.count["defects"] += n
        self.count["agent_tasks" if t.by_agent else "human_tasks"] += 1
        others = self.module_wip.get(t.module, 1) - 1
        extra = 0.0
        if others > 0 and rng.random() < 1.0 - math.exp(-P["conflict_rate"] * others * (self.W["existing"]["conflict_factor"] if self.existing else 1.0)):
            self.count["conflicts"] += 1
            self._event("conflict", t)
            extra = t.size * t.scale * P["conflict_frac"]
        if t.by_agent:
            if extra:
                self._enqueue_agent("conflict", t, extra)
            else:
                self._after_agent_impl(t)
        elif extra:
            self._fix(t, extra, "review")
        else:
            self._to_review(t)

    def _after_agent_impl(self, t: Task) -> None:
        if self.A["agent_review"]:        # 検査役のエージェントが先に見る
            self._enqueue_agent("areview", t, t.size * t.scale * self.A["areview_ratio"])
        else:
            self._to_check(t)

    def _after_areview(self, t: Task) -> None:
        found = self._find(t, self.A["areview_find"], "found_areview")
        if found:
            self._fix(t, found * self.P["fix_h"], "check")
        else:
            self._to_check(t)

    def _to_check(self, t: Task) -> None:
        self._enqueue_own("check", t, t.size * t.scale * self.A["check_ratio"] * self.A["rigor"] * self.ha)

    def _find(self, t: Task, p: float, key: str) -> int:
        found = int(self.rng.binomial(t.latent, min(max(p, 0.0), 1.0))) if t.latent else 0
        t.latent -= found
        self.count[key] += found
        if found:
            self._event(key, t, found)
        return found

    def _after_check(self, t: Task) -> None:
        found = self._find(t, self.A["check_find"] * min(1.0, self.A["rigor"]) ** 0.5, "found_check")
        if found:
            self._fix(t, found * self.P["fix_h"], "review")
        else:
            self._to_review(t)

    def _to_review(self, t: Task) -> None:
        P = self.P
        if len(self.humans) < 2 or not P["peer_review"]:
            if t.by_agent:                     # 1 人のチーム: 持ち主の確認がレビューを兼ねる
                self._to_verify(t)
            else:                              # 自分で見直す(見つける力は落ちる)
                self._enqueue_own("selfreview", t, t.size * t.scale * P["review_ratio"] * self.hc)
            return
        self._enqueue_any("review", t, t.size * t.scale * P["review_ratio"] * self.hc * (self.A["review_factor"] if t.by_agent else 1.0))

    def _after_review(self, t: Task, self_review: bool = False) -> None:
        P = self.P
        found = self._find(t, P["review_find"] * (P["self_review_factor"] if self_review else 1.0), "found_review")
        if found:
            self._fix(t, found * P["fix_h"], "verify")
        else:
            self._to_verify(t)

    def _fix(self, t: Task, hours: float, nxt: str) -> None:
        t._next = nxt
        if t.by_agent:
            self._enqueue_agent("fix", t, hours)
        else:
            self._enqueue_own("fix", t, hours)

    def _to_verify(self, t: Task) -> None:
        G = self.G
        total = t.size * t.scale * G["test_ratio"] * test_scale(self.W, self.existing)
        h = self.humans[t.owner]
        auto = (self.oracle_cap if self.oracle_ready else G["auto_share"]) if h.uses_ai and h.max_agents > 0 else 0.0
        t._verify_human = total * (1.0 - auto)
        if auto > 0:
            self._enqueue_agent("verify", t, total * auto)
        else:
            self._enqueue_any("verify", t, t._verify_human)

    def _after_verify(self, t: Task) -> None:
        G, P = self.G, self.P
        found = self._find(t, G["test_find"], "found_verify")
        if found:
            self._fix(t, found * P["fix_h"] * P["late_fix_factor"], "finish")
            return
        self._finish(t)

    def _finish(self, t: Task) -> None:
        G = self.G
        t.in_flight = False
        self.module_wip[t.module] -= 1
        redo = G["redo_prob"] + (self.A["delegate_redo"] * self.A["spec_delegate"] if t.by_agent else 0.0)
        if t.by_agent and self.managed:               # 人 → 管理役 → 作業役の伝言で、意図がずれる
            redo += self.A["manager_redo"]
        if not t.redone and self.rng.random() < redo:      # 触ってみたら違った: 仕様からやり直す
            t.redone = True
            t.scale = G["redo_frac"]
            self.count["redo"] += 1
            self._event("redo", t)
            self._enqueue_any("spec", t, self._spec_hours(t))
            return
        t.done = True
        t.stage = "done"
        t.t_done = self.t
        self.n_done += 1
        self.n_orig_done += t.id < self.n_original
        self.count["escaped"] += t.latent
        if self.n_done == len(self.tasks):
            self._dev_finished()
        for c in t.children:
            ch = self.tasks[c]
            ch.n_dep_left -= 1
            if ch.n_dep_left == 0:
                ch.t_ready = self.t
                self._enqueue_any("spec", ch, self._spec_hours(ch))

    def _advance(self, t: Task) -> None:
        nxt = getattr(t, "_next", "review")
        if nxt == "accepted":
            self.accept_fixing -= 1
            t.stage = "done"
            return
        if nxt == "check":
            self._to_check(t)
        elif nxt == "review":
            self._to_review(t)
        elif nxt == "verify":
            self._to_verify(t)
        else:
            self._finish(t)

    # ------------------------------------------------------------ 仕事の完了

    def _human_done(self, h: Human, job: Job) -> None:
        t, k = job.task, job.kind
        if k == "spec":
            self._after_spec(t, h)
        elif k == "steer":
            self._after_steer(t)
        elif k == "impl":
            self._impl_complete(t)
        elif k == "rescue":
            self._part_ok(t)
        elif k == "check":
            self._after_check(t)
        elif k == "review":
            self._after_review(t)
        elif k == "verify":
            self._after_verify(t)
        elif k == "selfreview":
            self._after_review(t, self_review=True)
        elif k == "fix":
            self._advance(t)
        elif k == "setup":
            self.setup_left = 0.0
            self.oracle_ready = True
        elif k == "req":
            if self.req_left <= 1e-9 and self.phase == "req":
                self._release_initial()
        elif k == "deliver":
            pass

    def _agent_done(self, h: Human, job: Job) -> None:
        t, k = job.task, job.kind
        if k == "part":
            self._part_done(t, job)
        elif k == "conflict":
            self._after_agent_impl(t)
        elif k == "areview":
            self._after_areview(t)
        elif k == "fix":
            self._advance(t)
        elif k == "verify":
            if t._verify_human > 1e-9:
                self._enqueue_any("verify", t, t._verify_human)
            else:
                self._after_verify(t)

    # ------------------------------------------------------------ 仕事を選ぶ

    def _pick(self, h: Human) -> Job | None:
        """下流の仕事から先に片づける。エージェントが空いていれば指示を出し、最後に新しい仕様に手を付ける。"""
        if self.phase == "req":
            chunk = min(self.req_left, self.req_quota, 4.0)
            if chunk <= 1e-9:
                return None
            self.req_left -= chunk
            self.req_quota -= chunk
            share = self.L["req_meeting_share"]            # 打ち合わせそのものは AI で速くならない。準備と整理は速くなる
            meet = share * (1.0 - (self.A["req_meeting_gain"] if h.uses_ai else 0.0))   # 資料が整っていると、打ち合わせそのものも少し短くなる
            return Job("req", self.tasks[0], chunk * (meet + (1 - share) / (self.A["spec_speedup"] if h.uses_ai else 1.0)), self.t)
        if self.setup_left > 1e-9 and h.uses_ai and not self.setup_taken:      # 検証の仕組みづくり(1 人が担当)
            self.setup_taken = True
            return Job("setup", self.tasks[0], self.setup_left, self.t)
        for k in ("rescue", "check"):
            if h.own[k]:
                return h.own[k].popleft()
        q = self.any_q["review"]
        for i, job in enumerate(q):
            if job.task.owner != h.id:
                del q[i]
                self.wait_review += self.t - job.queued_at
                self.n_review += 1
                return job
        for k in ("fix", "selfreview"):
            if h.own[k]:
                return h.own[k].popleft()
        if self.any_q["verify"]:
            return self.any_q["verify"].popleft()
        if h.own["steer"] and h.agents_busy + len(h.agent_queue) < h.workers:
            return h.own["steer"].popleft()
        if h.own["impl"]:
            return h.own["impl"].popleft()
        if self.phase == "accept" and self.deliver_left > 1e-9:
            chunk = min(self.deliver_left, 4.0)
            self.deliver_left -= chunk
            share = self.L["deliver_ai_share"] if h.uses_ai else 0.0     # 文書づくりなどは AI に任せられる
            return Job("deliver", self.tasks[0], chunk * (1 - share), self.t)
        limit = self.P["wip_limit_human"] + h.workers
        wip = len(h.own["steer"]) + len(h.own["impl"]) + h.agents_busy + len(h.agent_queue) + len(h.own["check"])
        if self.any_q["spec"] and wip < limit:
            job = self.any_q["spec"].popleft()
            self._plan(job.task, h)
            if job.task.by_agent:
                job.hours *= 1.0 - self.A["spec_delegate"]
            return job
        return None

    # ------------------------------------------------------------ 実行

    def run(self, max_hours: float = 160.0 * 12 * 30, trace_every: float = 0.0) -> dict:
        while not self.finished and self.t < max_hours:
            self.step()
            if trace_every and self.t % trace_every == 0:
                self.trace.append({"t": self.t, "done": self.n_done, "review_q": len(self.any_q["review"]), "spec_q": len(self.any_q["spec"]),
                                   "check_q": sum(len(h.own["check"]) for h in self.humans), "agents_busy": sum(h.agents_busy for h in self.humans),
                                   "in_flight": sum(self.module_wip.values())})
        return self.result()

    def step(self) -> None:
        """人の稼働 1 時間ぶん進める。self.avail で、各人がこの案件に使える割合を外から絞れる。"""
        A = self.A
        if True:
            if self.t % 40 == 0:
                self.req_quota = self.req_per_week
            if self.t % HOURS_PER_MONTH == 0 and self.t > 0:
                self._monthly()
            if self.waiting:
                ready = [w for w in self.waiting if w[0] <= self.t]
                if ready:
                    self.waiting = [w for w in self.waiting if w[0] > self.t]
                    for _, t in ready:
                        self._start_impl(t)
            rec_agents, rec_humans = [], []
            for h in self.humans:
                # エージェント: 1 体ごとに、この 1 時間でこなせる量(速さ)を使い切るまで待ち行列の仕事を進める
                if h.max_agents:
                    slots = h.agent_jobs
                    if len(slots) < h.workers:
                        slots.extend([None] * (h.workers - len(slots)))
                    speed = A["agent_speed"]
                    seen = [(0.0, None, -1)] * h.workers
                    for i in range(h.workers):
                        budget = speed
                        if slots[i] is None and not h.agent_queue:
                            continue
                        while budget > 1e-9:
                            job = slots[i]
                            if job is None:
                                if not h.agent_queue:
                                    break
                                job = slots[i] = h.agent_queue.popleft()
                            use = min(job.hours, budget)
                            if self.record and use > seen[i][0]:
                                seen[i] = (use, job.kind, job.task.id)
                            job.hours -= use
                            budget -= use
                            self.agent_hours += use / speed
                            if job.hours <= 1e-9:
                                slots[i] = None
                                self._agent_done(h, job)
                    h.agents_busy = sum(1 for x in slots if x is not None)
                    if self.record:
                        rec = [[k, i] if k else None for _, k, i in seen]
                        for m in range(h.managers):            # 管理役は、受け持ちの作業役(m, m + 管理役の数, …番目)が動いた時間に動いたとみなす
                            mine = [x for x in rec[m:h.workers:h.managers] if x]
                            rec.append(["manage", mine[0][1], mine[0][0]] if mine else None)
                        rec_agents.append(rec)
                elif self.record:
                    rec_agents.append([])
                # 人
                budget = self.avail[h.id]
                self.hours["away"] += 1.0 - budget
                self.hours["coordination"] += self.overhead * budget
                budget -= self.overhead * budget
                switch = min(A["switch_max"], A["switch_cost"] * max(0, h.agents_busy - 1)) if h.uses_ai else 0.0
                eff = h.speed * (1.0 - switch)
                guard = 0
                best = (0.0, None, -1)
                while budget > 1e-9 and guard < 50:
                    guard += 1
                    if h.job is None:
                        h.job = self._pick(h)
                        if h.job is None:
                            # 要件定義と受入の間に手が空いた人は、ほかの仕事に回っているとみなす(この案件の工数に数えない)
                            self.hours["released" if self.phase in ("req", "accept") else "idle"] += budget
                            break
                    job = h.job
                    rate = eff * (A["spec_speedup"] if (job.kind == "spec" and h.uses_ai) else 1.0)
                    need = job.hours / rate
                    use = min(need, budget)
                    if use > best[0]:
                        best = (use, job.kind, job.task.id)
                    job.hours -= use * rate
                    budget -= use
                    self.hours["review" if job.kind == "selfreview" else job.kind] += use
                    if job.hours <= 1e-9:
                        h.job = None
                        self._human_done(h, job)
                if self.record:
                    rec_humans.append([best[1], best[2]] if best[1] else None)
            if self.record:
                self.frames.append({"t": self.t, "phase": self.phase, "humans": rec_humans, "agents": rec_agents,
                                    "stage": [t.stage for t in self.tasks], "latent": [t.latent for t in self.tasks], "oracle": self.oracle_ready})
            self.t += 1.0
            self._check_accepted()

    def result(self) -> dict:
        n = len(self.humans)
        human_h = self.t * n - self.hours["released"] - self.hours["away"]
        dev_done = self.t_dev_done if self.t_dev_done is not None else self.t
        r = {"finished": self.finished, "hours": self.t, "dev_months": dev_done / HOURS_PER_MONTH,
             "req_months": (self.t_req_done or 0.0) / HOURS_PER_MONTH, "accept_months": (self.t - dev_done) / HOURS_PER_MONTH,
             "latent_left": sum(t.latent for t in self.tasks), "months": self.t / HOURS_PER_MONTH, "humans": n, "tasks": len(self.tasks),
             "human_pm": human_h / HOURS_PER_MONTH, "agent_hours": self.agent_hours, "overhead": self.overhead,
             "review_wait_h": self.wait_review / self.n_review if self.n_review else 0.0}
        r.update({f"h_{k}": v for k, v in self.hours.items()})
        r.update({f"n_{k}": v for k, v in self.count.items()})
        return r


def _merged(base: dict, over: dict | None) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = {**out[k], **v} if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out
