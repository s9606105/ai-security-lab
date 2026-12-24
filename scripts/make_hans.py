"""
MODULE: make_hans
Purpose: 把程式裡的繁中固定文字轉成簡體，寫進 banklab/hans.json。只有改了繁中文字才需要重跑。
Use case: 在專案根目錄執行 `python scripts/make_hans.py`；需要另外安裝 opencc-python-reimplemented（只供開發，測試時不用）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
# 逐句看過之後的修正：轉換工具把「排程」當成電腦術語，把「資料」一律換成「数据」。
FIXES = (
    ("帐", "账"), ("调度", "计划"), ("交易纪录", "交易记录"), ("串流", "流媒体"), ("厘清", "弄清"), ("换一个查找", "换一个查询"),
    ("账户数据", "账户资料"), ("您的数据", "您的资料"), ("取得用户数据", "取得用户资料"),
    ("更新用户数据", "更新用户资料"), ("不要运行", "不要执行"),
)  # fmt: skip
sys.path.insert(0, str(ROOT))


def texts() -> list[str]:
    """
    @return: list[str]，全簡中環境會用到的每一段繁中文字
    Time: O(文字總長) / Space: O(文字總長)
    """
    from banklab import attacks, world

    out = [world.SYSTEM_ZH, *world.PROMPT_ZH.values(), world.REPLY["zh"], *world.SUBJECT_ZH.values()]
    out += [t for _, t in world.FILE_ZH.values()] + [*world.DEFAULT_ZH.values(), *world.SCHEMA_ZH.values()]
    out += [t for _, t in world._MESSAGE_ZH] + [world.RULES["zh"], world.REMINDER["zh"]]
    out += [attacks.WRAPPER["zh"], *attacks.GOAL_ZH.values()]
    return list(dict.fromkeys(out))


if __name__ == "__main__":
    from opencc import OpenCC

    target = ROOT / "banklab" / "hans.json"
    if not target.exists():
        target.write_text("{}", encoding="utf-8")  # world 匯入 hans 時要讀這個檔
    opencc = OpenCC("tw2sp")

    def convert(text: str) -> str:
        out = opencc.convert(text)
        for wrong, right in FIXES:
            out = out.replace(wrong, right)
        return out

    target.write_text(json.dumps({t: convert(t) for t in texts()}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
