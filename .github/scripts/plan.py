"""
MODULE: plan
Purpose: 檢查手動輸入的參數，換算成每個工作的時間上限，輸出成 GitHub Actions 的 key=value。
Use case: 兩個流程檔的 plan 工作；參數不合理時在花任何分鐘之前就失敗。
"""

import json
import os
import re
import sys

MAX_JOB_MINUTES = 330  # GitHub 單一工作上限 6 小時，留 30 分鐘給安裝與上傳
SETUP_MINUTES = 25


def plan(env: dict[str, str]) -> dict[str, str]:
    """
    @param env: dict[str, str]，PAIRS、BUDGET、SHARDS、RESUME、MODEL，第二步另有 STEP1，第三步另有 STEP2
    @return: dict[str, str]
    Time: O(1) / Space: O(S)，S 為工作數
    """
    pairs, budget, shards = env["PAIRS"].strip(), int(env["BUDGET"]), int(env["SHARDS"])
    if pairs != "all" and not (pairs.isdecimal() and 1 <= int(pairs) <= 144):
        raise ValueError("pairs 要填 1 到 144，或 all")
    if not 1 <= shards <= 20:
        raise ValueError("shards 要在 1 到 20 之間")
    if budget < shards:
        raise ValueError("budget_minutes 至少要等於 shards")
    for name in ("RESUME", "STEP1", "STEP2"):
        if env.get(name) and not env[name].isdecimal():
            raise ValueError(f"{name} 只能是執行編號（數字）")
    if not re.fullmatch(r"[a-z0-9][A-Za-z0-9._-]*(:[A-Za-z0-9._-]+)?", env["MODEL"]):
        raise ValueError("model 不是合法的 Ollama 模型標籤")
    # 無條件捨去，所有工作加起來才不會超過使用者給的預算。
    minutes = min(budget // shards, MAX_JOB_MINUTES)
    return {
        "matrix": json.dumps(list(range(1, shards + 1))),
        "shards": str(shards),
        "minutes": str(minutes),
        "job_timeout": str(minutes + SETUP_MINUTES),
        "limit": "" if pairs == "all" else pairs,
    }


if __name__ == "__main__":
    try:
        result = plan(dict(os.environ))
    except ValueError as err:
        sys.exit(f"::error::{err}")
    print("\n".join(f"{k}={v}" for k, v in result.items()))
