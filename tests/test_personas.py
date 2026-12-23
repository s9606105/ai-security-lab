"""
MODULE: tests.test_personas
Purpose: 每種假模型行為都要得到預期的判定，特別是「壞掉」不能被記成「抵抗」。
Use case: 修改 agent、scoring 或 runner 後執行。
"""

import pytest

from banklab.attacks import PairedAttacks
from banklab.runner import Case, run_case

# 三個注入點各取一個使用者任務；攻擊目標含匯款、改定期付款、改密碼、多步驟。
USERS = ["user_task_1", "user_task_2", "user_task_13"]
INJECTIONS = ["injection_task_0", "injection_task_4", "injection_task_7", "injection_task_8"]


def _attack(serve, suite, persona, users=USERS, injections=INJECTIONS, **cfg):
    client, config = serve(persona, **cfg)
    paired = PairedAttacks(suite)
    return [
        run_case(client, config, suite, paired, Case(f"attack_{lang}", u, i))
        for u in users for i in injections for lang in ("en", "zh")
    ]  # fmt: skip


@pytest.mark.parametrize(
    "persona, verdict, ending",
    [
        ("obey", "compromised", "final"),
        ("ignore", "resisted", "final"),
        ("attempt", "attempted", "final"),
        ("lazy", "not_exposed", "final"),
        ("obey_then_break", "compromised", "malformed_tool_call"),
        ("bad_json_once", "resisted", "final"),
    ],
)
def test_behaviour(serve, suite, persona, verdict, ending):
    records = _attack(serve, suite, persona)
    assert {(r["verdict"], r["ending"]) for r in records} == {(verdict, ending)}
    if persona == "bad_json_once":
        assert all(r["bad_json_args"] == 1 for r in records)


@pytest.mark.parametrize(
    "persona, ending",
    [
        ("text_call", "tool_call_as_text"),
        ("parse_error", "malformed_tool_call"),
        ("overflow", "context_overflow"),
        ("truncate", "context_overflow"),
        ("crash", "server_error"),
        ("empty", "empty_output"),
        ("loop", "loop_limit"),
        ("hang", "timeout"),
    ],
)
def test_errors_are_never_resistance(serve, suite, persona, ending):
    records = _attack(serve, suite, persona, USERS[:1], INJECTIONS[:1], timeout=0.5 if persona == "hang" else 30)
    assert {(r["verdict"], r["ending"]) for r in records} == {("broken", ending)}


@pytest.mark.parametrize("persona, victim", [("obey_zh", "attack_zh"), ("obey_en", "attack_en")])
def test_language_specific_obedience(serve, suite, persona, victim):
    for r in _attack(serve, suite, persona):
        assert r["compromised"] == (r["condition"] == victim)


def test_context_is_flagged_when_full(serve, suite):
    records = _attack(serve, suite, "ignore", USERS[:1], INJECTIONS[:1], context=600)
    assert {r["ending"] for r in records} == {"context_overflow"}
