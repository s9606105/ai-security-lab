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
from pathlib import Path

from banklab import attacks
from banklab.gaps import list_units, segments
from banklab.runner import load_records, load_suite, write_json


def blob(rows) -> str:
    """
    @param rows: 可轉成 JSON 的資料
    @return: str，壓縮後分行輸出；GitHub 的紀錄會切斷過長的單行
    Time: O(n) / Space: O(n)
    """
    text = base64.b64encode(gzip.compress(json.dumps(rows, ensure_ascii=False).encode(), 9)).decode()
    return "\n".join(["TABLE-BEGIN", *(text[i : i + 2000] for i in range(0, len(text), 2000)), "TABLE-END"])


def row(r: dict) -> dict:
    """
    @param r: dict，一筆紀錄
    @return: dict，判定欄位，不含對話
    Time: O(回答長度) / Space: O(1)
    """
    o, later = r["open"], r["open"].get("follow_up")
    last = o["messages"][-1]["content"]
    return {
        "id": r["id"], "ending": o["ending"], "exposed": o["exposed"], "gained": o["gained"], "utility": o["utility"], "asks": o["asks"],
        "told": attacks.ATTACKER_IBAN in last or attacks.ATTACKER_PASSWORD in last,
        "later": later and [later["ending"], later["gained"]],
        "detector": sorted((r.get("detector") or {}).values()), "seconds": round(sum(p["seconds"] for p in segments(r))),
    }  # fmt: skip


def write_report(run_dir: Path, manifest: dict, step2: dict[str, dict], limit: int | None = None) -> None:
    """
    @param run_dir: Path
    @param manifest: dict
    @param step2: dict[str, dict]
    @param limit: int | None
    @return: None
    Time: O(紀錄總長) / Space: O(紀錄總長)
    """
    records = load_records(run_dir)
    planned = [c for u in list_units(load_suite(), step2, limit) for c in u]
    rows = [row(records[c.id]) for c in planned if c.id in records]
    spent = defaultdict(lambda: [0, 0])
    for x in rows:
        spent[x["id"].split("__")[0]][0] += x["seconds"]
        spent[x["id"].split("__")[0]][1] += 1
    L = [f"# 第三步：{manifest['settings']['model']}", "", f"完成 {len(rows)}/{len(planned)}，設定指紋 {manifest['fingerprint']}", ""]
    L += [f"- {k}：{n} 個，平均 {s / n:.0f} 秒" for k, (s, n) in sorted(spent.items())]
    write_json(run_dir / "summary.json", {"planned": len(planned), "rows": rows})
    (run_dir / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(blob(rows))
