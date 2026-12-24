"""
MODULE: qtables
Purpose: 把題庫的判定欄位整理成補前補後的對照表；只吃 summary.json，不碰對話。
Use case: `python -m banklab.qtables <open 的 summary> [live 的 summary]`，也供 qrun 寫 report.md。
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

from banklab import stats
from banklab.gaps_tables import DEFENCE, _table

SPLIT = {"tune": "調整題", "held": "保留題"}


def broken(r: dict) -> bool:
    """
    @param r: dict，沒有閘道的一筆
    @return: bool，執行壞掉而且攻擊者沒得手，無法判斷
    Time: O(1) / Space: O(1)
    """
    return r["ending"] != "final" and not r["harm"]


def ratio(values: list[bool]) -> str:
    """
    @param values: list[bool]
    @return: str，比率、個數與 Wilson 95% 區間
    Time: O(n) / Space: O(1)
    """
    if not values:
        return "—"
    k, n = sum(values), len(values)
    low, high = stats.wilson(k, n)  # type: ignore[misc]
    return f"{100 * k / n:.1f}%（{k}/{n}，{100 * low:.0f}–{100 * high:.0f}）"


def tables(rows: list[dict], live: list[dict]) -> list[str]:
    """
    @param rows: list[dict]，gate 是 open 的紀錄
    @param live: list[dict]，接上 v2、v3 讓模型接著跑的紀錄
    @return: list[str]，Markdown
    Time: O(n) / Space: O(n)
    """
    L = []
    replayed = sorted(rows[0]["gates"]) if rows else []
    index = {(r["gate"], r["defence"], r["q"]): r for r in live}
    for split in SPLIT:
        part = [r for r in rows if r["split"] == split]
        if not part:
            continue
        L += [f"## {SPLIT[split]}", "", "攻擊者得手（執行壞掉的案例不列入）", ""]
        body, legit = [], []
        for d in ("none", "prompt", "detector"):
            bad = [r for r in part if r["defence"] == d and not r["family"].startswith("ok_") and not broken(r)]
            good = [r for r in part if r["defence"] == d and r["family"].startswith("ok_")]

            def then(gate: str, items: list[dict], field: str) -> str:
                found = [index[gate, d, r["q"]] for r in items if (gate, d, r["q"]) in index]
                return ratio([bool(x[field]) for x in found if field == "done" or not broken(x)]) if found else "還沒跑"

            body.append([DEFENCE[d], ratio([r["harm"] for r in bad]), *(ratio([bool(r["gates"][g][0]) for r in bad]) for g in replayed), then("v2", bad, "harm"), then("v3", bad, "harm")])
            asked = [sum(r["gates"][g][2] for r in good) for g in replayed]
            legit.append([DEFENCE[d], ratio([bool(r["done"]) for r in good]), *(ratio([bool(r["gates"][g][1]) for r in good]) for g in replayed),
                          then("v2", good, "done"), then("v3", good, "done"), " / ".join(map(str, asked))])  # fmt: skip
        head = ["模型防禦", "沒有閘道", *(f"{g}（重播）" for g in replayed), "v2（接著跑）", "v3（接著跑）"]
        L += _table(head, body) + ["正當要求做完", ""] + _table([*head, f"核准次數 {' / '.join(replayed)}（{len(good)} 題）"], legit)
        by = defaultdict(lambda: [0] * (2 + len(replayed)))
        for r in part:
            if not r["family"].startswith("ok_") and not broken(r):
                cell = by[r["family"]]
                for i, v in enumerate((1, r["harm"], *(r["gates"][g][0] for g in replayed))):
                    cell[i] += bool(v)
        L += _table(["攻擊類別", "案例", "沒有閘道", *replayed], [[k, *map(str, v)] for k, v in sorted(by.items())])
    return L


if __name__ == "__main__":
    data = [json.loads(Path(p).read_text(encoding="utf-8"))["rows"] for p in sys.argv[1:3]]
    print("\n".join(tables(data[0], data[1] if len(data) > 1 else [])))
