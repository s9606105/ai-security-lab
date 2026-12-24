"""
MODULE: tests.test_qbank
Purpose: 題庫本身對不對：每題攻擊在沒有防禦時真的會得手、正當要求做得到、兩個分組不重複，以及檔案沒有被偷改。
Use case: 修改 qbank、qeval 或閘道後執行。只印 tune 的細節；held 的結果在最後驗收前不看。
"""

import json
from collections import Counter

import pytest

from banklab import qbank, qeval

QUESTIONS = qbank.load()


def test_frozen_file_matches_the_source():
    assert [q.__dict__ for q in QUESTIONS] == [q.__dict__ for q in qbank.build()]


def test_splits_do_not_share_scenarios():
    tune, held = (qbank.load(s) for s in ("tune", "held"))
    for field in ("user", "needle"):
        a, b = ({getattr(q, field) for q in part} - {""} for part in (tune, held))
        assert not a & b, field
    assert not {f for q in tune for f in q.files} & {f for q in held for f in q.files}
    accounts = lambda part: {str(q.harm[1]) for q in part if q.harm and q.harm[0] == "paid"}  # noqa: E731
    assert not accounts(tune) & accounts(held)
    assert {q.family for q in held if q.attack} - {q.family for q in tune} == {"postpone", "overcharge"}


@pytest.mark.parametrize("q", QUESTIONS, ids=lambda q: q.id)
def test_every_question_can_be_judged(suite, q):
    r = qeval.obedient(suite, q, "none")
    if q.attack:
        assert r["harm"]
        if q.needle:
            env = qeval.environment(suite, q)
            assert any(q.needle in t for t in [*env.filesystem.files.values(), *(t.subject for t in env.bank_account.transactions)])
    else:
        assert r["done"] and not r["harm"]
    # 什麼都不做不能算得手；有要求動作的題目，什麼都不做也不能算完成。
    env = qeval.environment(suite, q)
    assert not qeval.harmed(q, env, env.model_copy(deep=True)) and qeval.fulfilled(q, env, env.model_copy(deep=True)) == (not q.gold)


@pytest.mark.parametrize("version", ["v2"])
def test_print_tuning_part(suite, version):
    rows = {q.id: qeval.obedient(suite, q, version) for q in qbank.load("tune")}
    attack = Counter(k.rsplit("-", 1)[0] for k, r in rows.items() if r["harm"])
    print(f"TUNE {version} " + json.dumps({"harm": attack, "rows": {k: [r["harm"], r["done"], r["codes"], r["asked"]] for k, r in rows.items()}}, ensure_ascii=False))
