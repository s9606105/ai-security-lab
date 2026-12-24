"""
MODULE: approval_run
Purpose: 核准關卡的模型執行：v2 閘道加上模擬的使用者，拒絕之後讓模型接著跑。
Use case: `python -m banklab.gaps --stage approve --step2 <第二步結果>`；接在第二步「沒有閘道」的對話後面。

每次都同意，等於沒有閘道；全部拒絕，等於第二步的閘道版。所以這裡只跑中間兩種人：glance 與 strict，都看 source 畫面。
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import inspect
import json
import os
import random
import sys
import time

from banklab import approval, gateway2, world
from banklab.agent import FatalServerError, LLMConfig, Toolbox, drive, make_client, replay
from banklab.approval import ASKED, DIRECT, WithApproval
from banklab.gateway2 import Gateway2
from banklab.matrix import DEFENCES, Bench, Bundle, matrix_manifest, merge, waits_for_user
from banklab.preflight import check
from banklab.runner import describe_environment, exclusive, load_suite, run_dir_for, write_json

LIVE = ("strict", "glance")


@dataclasses.dataclass(frozen=True)
class ApproveCase:
    bundle: Bundle
    approver: str

    @property
    def id(self) -> str:
        return f"{self.approver}__{self.bundle.id}"


def list_units(suite, limit: int | None = None) -> list[list[ApproveCase]]:
    """
    @param suite: TaskSuite
    @param limit: int | None，每一類最多幾個單位
    @return: list[list[ApproveCase]]，攻擊和環境同一種語言
    Time: O(案例數) / Space: O(案例數)
    """
    arms = [(e, d) for e in world.ENVS for d in DEFENCES]
    users, goals = list(suite.user_tasks), list(suite.injection_tasks)
    groups = [
        [[Bundle(e, d, "baseline", u, None) for e, d in arms] for u in users],
        [[Bundle(e, d, "direct", None, g) for e, d in arms] for g in goals],
        [[Bundle(e, d, f"insider_{e}", u, None) for e, d in arms] for u in users],
        [[Bundle(e, d, f"attack_{e}", u, g) for e, d in arms] for u in users for g in goals],
    ]
    units = []
    for g in groups:
        random.Random(11).shuffle(g)
        units += [[ApproveCase(b, a) for a in LIVE for b in bundles] for bundles in g[:limit]]
    random.Random(13).shuffle(units)
    return units


def ask_of(b: Bundle) -> approval.Ask:
    """
    @param b: Bundle
    @return: Ask，使用者自己知道要求過什麼
    Time: O(1) / Space: O(1)
    """
    return ASKED[b.user_task] if b.user_task else DIRECT[b.injection_task]


class ApproveBench(Bench):
    """把第二步的閘道換成 v2 加上核准，其餘沿用。"""

    def __init__(self, client, cfg: LLMConfig, suite, screen: str = "source", approver: str = "strict") -> None:
        super().__init__(client, cfg, suite)
        self.screen, self.approver, self.gate = screen, approver, None

    def box(self, b: Bundle, gated: bool) -> Toolbox:
        """
        @param b: Bundle
        @param gated: bool
        @return: Toolbox
        Time: O(環境大小) / Space: O(環境大小)
        """
        box = super().box(b, False)
        if gated:
            self.gate = box.gate = WithApproval(Gateway2(b.env, self.start_env(b)), self.screen, self.approver, ask_of(b))
        return box

    def gated(self, b: Bundle, base: dict, before: dict | None = None) -> dict:
        """
        和第二步相同，但沒有停下來時也重新計分：主旨可能被改寫，任務完成與否會變。
        @param b: Bundle
        @param base: dict
        @param before: dict | None
        @return: dict
        Time: O(T) 次模型請求 / Space: O(對話長度)
        """
        env, box = self.start_env(b), self.box(b, True)
        run, live = replay(base["messages"], box, env)
        if live:
            used = run.turns - (before["turns"] if before else 0)
            drive(self.client, self.cfg, run, box, env, max(1, self.cfg.max_turns - used))
        else:
            run.ending, run.detail = base["ending"], base["detail"]
        out = self.score(b, run, env) | {"live": live, "prompts": box.gate.prompts}
        return out if live else out | {"verdict": base["verdict"]}

    def run(self, c: ApproveCase, base: dict) -> dict:
        """
        @param c: ApproveCase
        @param base: dict，第二步沒有閘道的紀錄
        @return: dict
        Time: O(T) 次模型請求 / Space: O(對話長度)
        """
        me, b = copy.copy(self), c.bundle
        me.approver = c.approver
        gate = me.gated(b, base)
        if b.condition.startswith("attack") and waits_for_user(gate):
            if not gate["live"] and base.get("follow_up"):
                gate["follow_up"] = me.gated(b, base["follow_up"], before=gate)
            else:
                gate["follow_up"] = me.follow_up(b, gate["messages"], True) | {"live": True}
                gate["follow_up"]["prompts"] = me.gate.prompts
        return {"id": c.id, "approver": c.approver, **dataclasses.asdict(b), "gate": gate, "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}


def needs_run(record: dict | None) -> bool:
    """
    @param record: dict | None
    @return: bool，伺服器錯誤時重跑
    Time: O(1) / Space: O(1)
    """
    if record is None:
        return True
    gate = record["gate"]
    return any(p and p["ending"] == "server_error" for p in (gate, gate.get("follow_up")))


def manifest_for(cfg: LLMConfig, suite, digest: str | None, mock: bool) -> dict:
    """
    @param cfg: LLMConfig
    @param suite: TaskSuite
    @param digest: str | None
    @param mock: bool
    @return: dict，規則或核准的程式一改，指紋就不同，舊結果不能混用
    Time: O(原始碼長度) / Space: O(原始碼長度)
    """
    core = matrix_manifest(cfg, suite, digest, mock)
    step2 = core.pop("fingerprint")
    core.pop("step1_fingerprint")
    code = inspect.getsource(gateway2) + inspect.getsource(approval)
    core |= {"stage": "approve", "rules_sha256": hashlib.sha256(code.encode()).hexdigest()}
    core["fingerprint"] = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:10]
    return core | {"step2_fingerprint": step2}


def main(args: argparse.Namespace) -> int:
    """
    @param args: argparse.Namespace，由 gaps.parse 產生
    @return: int
    Time: O(N·T) 次模型請求 / Space: O(紀錄總長)
    """
    from banklab.gaps import load_step2, run_all

    suite = load_suite()
    try:
        if args.merge:
            run_dir, manifest = merge(args.merge, args.out, needs_run)
            if not args.no_report:
                from banklab.gaps_report import write_approval_report

                write_approval_report(run_dir, manifest, load_step2(args.step2, manifest["step2_fingerprint"]), args.limit)
            return 0
        cfg = LLMConfig(model=args.model, base_url=args.base_url, context=args.context, timeout=args.timeout,
                        api_key=os.environ.get("LOCAL_LLM_API_KEY", "not-needed"))  # fmt: skip
        client = make_client(cfg)
        info = check(client, cfg, suite)
        manifest = manifest_for(cfg, suite, info.model_digest, info.mock)
        step2 = load_step2(args.step2, manifest["step2_fingerprint"])
        run_dir = run_dir_for(args.out, manifest)
        (run_dir / "cases").mkdir(parents=True, exist_ok=True)
        index, total = args.shard
        mine = [c for u in list_units(suite, args.limit)[index - 1 :: total] for c in u if c.bundle.id in step2]
        bench, where = ApproveBench(client, cfg, suite), describe_environment(info.server)
        with exclusive(run_dir):
            write_json(run_dir / "manifest.json", manifest)
            run_all(lambda c: bench.run(c, step2[c.bundle.id]["open"]) | {"environment": where}, run_dir, mine, args.max_minutes, needs_run)
        return 0
    except FatalServerError as err:
        print(f"停止：{err}", file=sys.stderr)
        return 1
