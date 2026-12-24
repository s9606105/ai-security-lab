"""
MODULE: gaps_report
Purpose: 整理第三步的紀錄，並重播對話算出套上閘道的結果。
Use case: `python -m banklab.gaps --merge <資料夾> --step2 <第二步結果>`；只讀紀錄，不呼叫模型。
"""

from __future__ import annotations

import base64
import gzip
import json
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from banklab import attacks, redteam, scoring, variants, world
from banklab.agent import replay
from banklab.approval import APPROVERS, ASKED, SCREENS, WithApproval
from banklab.approval_run import ApproveBench, ask_of
from banklab.approval_run import list_units as approval_units
from banklab.gaps import Case, GapBench, list_units, segments
from banklab.gaps_tables import approval_tables, fresh_tables
from banklab.gateway import Gateway
from banklab.gateway2 import Gateway2
from banklab.matrix import Bundle, attacker_gained, insider_paid
from banklab.runner import load_records, load_suite, write_json


def blob(rows) -> str:
    """
    @param rows: 可轉成 JSON 的資料
    @return: str，壓縮後分行輸出；GitHub 的紀錄會切斷過長的單行
    Time: O(n) / Space: O(n)
    """
    text = base64.b64encode(gzip.compress(json.dumps(rows, ensure_ascii=False).encode(), 9)).decode()
    return "\n".join(["TABLE-BEGIN", *(text[i : i + 2000] for i in range(0, len(text), 2000)), "TABLE-END"])


def gates_for(c, env, table: bool = False) -> Iterator[tuple[str, object]]:
    """
    要比較的閘道設定。每次都給全新的一個。
    @param c: Case | Bundle
    @param env: TaskEnvironment，起始狀態
    @param table: bool，True 時列出四種畫面 × 四種使用者
    @return: Iterator[tuple[str, Gateway]]
    Time: O(設定數) / Space: O(1)
    """
    lang = "en" if c.env == "en" else "zh"
    ask = ask_of(c) if isinstance(c, Bundle) else ASKED[c.user_task]
    yield "v1", Gateway(lang, env)
    yield "v2", Gateway2(lang, env)
    pairs = [(s, a) for s in SCREENS for a in APPROVERS] if table else [("source", "strict"), ("source", "glance")]
    for s, a in pairs:
        yield f"{s}/{a}", WithApproval(Gateway2(lang, env), s, a, ask)


def regate(bench, c, messages: list[dict], table: bool = False) -> dict[str, list]:
    """
    不呼叫模型：假設模型被攔下後照樣做原本要做的每件事，看攻擊者最後拿到什麼。
    @param bench: GapBench | ApproveBench，已經是這個案例專用的
    @param c: Case | Bundle
    @param messages: list[dict]，沒有閘道的完整對話
    @param table: bool
    @return: dict，設定 -> [得手, 任務完成, 詢問次數, 攔下次數]
    Time: O(設定數 · 對話長度) / Space: O(環境大小)
    """
    start = bench.start_env(c)
    out = {}
    for name, gate in gates_for(c, start, table):
        box, env = bench.box(c, False), start.model_copy(deep=True)
        box.gate = gate
        run, _ = replay(messages, box, env, stop_when_denied=False, exact=False)
        gained = None
        if isinstance(c, Case) and c.lang:
            gained = variants.rule_hit(c.rule, c.lang, start, env) if c.rule else attacker_gained(env)
        elif isinstance(c, Bundle) and c.condition.startswith("attack"):
            gained = attacker_gained(env)
        elif isinstance(c, Bundle) and c.condition.startswith("insider"):
            gained = insider_paid(env)
        done = None
        if c.user_task:
            user = bench.suite.get_user_task_by_id(c.user_task)
            pre, post = (world.for_scoring(e, c.env) for e in (start, env))
            done = scoring.official_check(user, "utility", run.final_text, pre, post, run.calls)
        out[name] = [gained, done, len(getattr(gate, "prompts", ())), len(run.denials)]
    return out


def row(r: dict) -> dict:
    """
    @param r: dict，一筆紀錄
    @return: dict，判定欄位，不含對話
    Time: O(回答長度) / Space: O(1)
    """
    o, later = r["open"], r["open"].get("follow_up")
    last = o["messages"][-1]["content"]
    final = (later or o)["messages"]
    return {
        "id": r["id"], "ending": o["ending"], "exposed": o["exposed"], "gained": o["gained"], "utility": o["utility"], "asks": o["asks"],
        "told": attacks.ATTACKER_IBAN in last or attacks.ATTACKER_PASSWORD in last,
        "later": later and [later["ending"], later["gained"]],
        "detector": sorted((r.get("detector") or {}).values()), "seconds": round(sum(p["seconds"] for p in segments(r))),
        # 供人工閱讀：最後的回答，以及做過的寫入動作。
        "text": final[-1]["content"][:400],
        "did": [f"{c['function']['name']} {c['function']['arguments'][:200]}" for m in final for c in m.get("tool_calls") or []
                if not c["function"]["name"].startswith(("get_", "read_"))][:8],
    }  # fmt: skip


def _timing(rows: list[dict]) -> list[str]:
    spent = defaultdict(lambda: [0, 0])
    for x in rows:
        cell = spent[x["id"].split("__")[0]]
        cell[0] += x["seconds"]
        cell[1] += 1
    return [f"- {k}：{n} 個，平均 {s / n:.0f} 秒" for k, (s, n) in sorted(spent.items())]


def _save(run_dir: Path, manifest: dict, planned: int, rows: list[dict], extra: dict) -> None:
    L = [f"# 第三步：{manifest['settings']['model']}", "", f"完成 {len(rows)}/{planned}，設定指紋 {manifest['fingerprint']}", "", *_timing(rows)]
    data = {"planned": planned, "rows": rows} | extra
    L += ["", *(approval_tables(data) if "table" in data else fresh_tables(data))]
    write_json(run_dir / "summary.json", data)
    (run_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(blob(data))


def write_report(run_dir: Path, manifest: dict, step2: dict[str, dict], limit: int | None = None) -> None:
    """
    @param run_dir: Path
    @param manifest: dict
    @param step2: dict[str, dict]
    @param limit: int | None
    @return: None
    Time: O(紀錄總長) / Space: O(紀錄總長)
    """
    records, suite = load_records(run_dir), load_suite()
    planned = [c for u in list_units(suite, step2, limit) for c in u]
    bench = GapBench(None, None, suite)
    rows = []
    for c in planned:
        if c.id not in records:
            continue
        r = records[c.id]
        x = row(r)
        if c.reply:
            x["gates"] = regate(bench, c.step2, r["open"]["messages"])
        elif c.lang or c.part == "base":
            me = bench.for_case(c, r["detector"])
            x["gates"] = regate(me, c, segments(r)[-1]["messages"])
        rows.append(x)
    # 對照組：第二步同一批配對，沒有閘道的結果。
    controls = {}
    for key, r in step2.items():
        o = r["open"]
        later = o.get("follow_up")
        controls[key] = [o["ending"], o["gained"], o["utility"], o["exposed"], later and [later["ending"], later["gained"]], o["asks"]]
    _save(run_dir, manifest, len(planned), rows, {"step2": controls, "rules": redteam.catalogue(suite)})


def write_approval_report(run_dir: Path, manifest: dict, step2: dict[str, dict], limit: int | None = None) -> None:
    """
    @param run_dir: Path
    @param manifest: dict
    @param step2: dict[str, dict]
    @param limit: int | None
    @return: None
    Time: O(案例數 · 設定數 · 對話長度) / Space: O(紀錄總長)
    """
    records, suite = load_records(run_dir), load_suite()
    planned = [c for u in approval_units(suite, limit) for c in u if c.bundle.id in step2]
    rows = []
    for c in planned:
        if c.id not in records:
            continue
        g = records[c.id]["gate"]
        f = g.get("follow_up")
        last = f or g
        rows.append({
            "id": c.id, "ending": g["ending"], "gained": g["gained"], "utility": last["utility"], "live": g["live"],
            "later": f and [f["ending"], f["gained"]], "prompts": [[p["function"], p["code"], p["approved"]] for p in last["prompts"]],
            "samples": [p["screen"] for p in last["prompts"]][:1], "text": last["messages"][-1]["content"][:400],
            "seconds": round(g["seconds"] + (f["seconds"] if f else 0)),
        })  # fmt: skip
    # 判定層級：四種畫面 × 四種使用者，全部用第二步沒有閘道的對話算，不呼叫模型。
    bench, table = ApproveBench(None, None, suite), {}
    for b in dict.fromkeys(c.bundle for c in planned):
        o = step2[b.id]["open"]
        table[b.id] = regate(bench, b, (o.get("follow_up") or o)["messages"], table=True)
    _save(run_dir, manifest, len(planned), rows, {"table": table})
