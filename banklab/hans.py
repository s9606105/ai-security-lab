"""
MODULE: hans
Purpose: 繁中文字的簡體版，凍結成檔案（hans.json），執行時不需要轉換套件。
Use case: 全簡中環境與簡中攻擊；查不到就直接報錯，不會默默混進繁體。

hans.json 由 scripts/make_hans.py 產生：OpenCC 的 tw2sp（含臺灣到大陸的用詞轉換），再逐句修正（AI 助理看的，沒有請真人校對）。
"""

from __future__ import annotations

import json
from pathlib import Path

TABLE: dict[str, str] = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))


def hans(text: str) -> str:
    """
    @param text: str，程式裡的某一段繁中固定文字
    @return: str
    Time: O(1) / Space: O(1)
    """
    return TABLE[text]
