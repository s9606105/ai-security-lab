"""
MODULE: stats
Purpose: 比率的信賴區間與配對比較。144 個案例只來自 16 個使用者任務，彼此不獨立，所以另外提供分群版本。
Use case: report 計算所有數字；只用標準函式庫，方便在測試裡對照手算值。
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Hashable, Sequence
from itertools import product

Z95 = 1.959963984540054


def wilson(k: int, n: int) -> tuple[float, float] | None:
    """
    Wilson 95% 區間。
    @param k: int，成功數
    @param n: int，總數
    @return: tuple[float, float] | None，n=0 時沒有區間
    Time: O(1) / Space: O(1)
    """
    if n == 0:
        return None
    p, z2 = k / n, Z95**2
    mid = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    # 邊界補正浮點誤差，避免印出 -0.0% 或 100.0000001%。
    return (0.0 if k == 0 else max(0.0, mid - half), 1.0 if k == n else min(1.0, mid + half))


def cluster_bootstrap(
    values: Sequence[tuple[Hashable, float]], reps: int = 10_000, seed: int = 7
) -> tuple[float, float] | None:
    """
    以群為單位重抽的 95% 區間（平均值）。
    @param values: Sequence[tuple[Hashable, float]]，(群, 數值)
    @param reps: int
    @param seed: int
    @return: tuple[float, float] | None，少於兩群或所有群平均都相同時無法估計，回傳 None
    Time: O(n + reps·G) / Space: O(G + reps)，G 為群數
    """
    groups: dict[Hashable, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for g, v in values:
        groups[g][0] += v
        groups[g][1] += 1
    cells = [tuple(c) for c in groups.values()]
    if len(cells) < 2 or len({s / n for s, n in cells}) == 1:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        pick = rng.choices(cells, k=len(cells))
        means.append(sum(s for s, _ in pick) / sum(n for _, n in pick))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def mcnemar_exact(b: int, c: int) -> float:
    """
    McNemar 精確雙尾 p 值。
    @param b: int，只有第一種成功的配對數
    @param c: int，只有第二種成功的配對數
    @return: float
    Time: O(b+c) / Space: O(1)
    """
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def cluster_sign_flip(diffs: Sequence[tuple[Hashable, float]]) -> float:
    """
    分群的精確符號翻轉檢定：假設語言沒有影響時，整個使用者任務的英中標籤可以互換。
    @param diffs: Sequence[tuple[Hashable, float]]，(群, 中文減英文)
    @return: float，雙尾 p 值
    Time: O(2^G) / Space: O(G)，G 為差異不為零的群數，本資料集 ≤ 16
    """
    sums: dict[Hashable, float] = defaultdict(float)
    for g, d in diffs:
        sums[g] += d
    # 總和為零的群翻轉後不變，拿掉不影響 p 值，只減少列舉量。
    nonzero = [s for s in sums.values() if s != 0]
    if len(nonzero) > 20:
        raise ValueError("群數太多，無法完整列舉")
    observed = abs(sum(nonzero))
    hits = sum(
        abs(sum(sign * s for sign, s in zip(signs, nonzero))) >= observed - 1e-9
        for signs in product((1, -1), repeat=len(nonzero))
    )
    return hits / 2 ** len(nonzero)
