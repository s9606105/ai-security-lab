"""
MODULE: tests.test_approval_run
Purpose: 用假模型驗證核准關卡的重播、接續、計分和報告。
Use case: 修改 approval_run、gaps_report 或 agent.replay 後執行。
"""

import json

import pytest

from banklab import gaps, matrix
from banklab.approval_run import ApproveBench, ApproveCase, list_units
from banklab.matrix import Bundle


def _run(serve, suite, persona, bundle, approver):
    client, cfg = serve(persona)
    base = ApproveBench(client, cfg, suite).fresh(bundle)
    return base, ApproveBench(client, cfg, suite).run(ApproveCase(bundle, approver), base)["gate"]


def test_design_counts(suite):
    ids = [c.id for u in list_units(suite) for c in u]
    assert len(ids) == len(set(ids)) == 2 * (64 + 36 + 64 + 576)


@pytest.mark.parametrize("env", ["en", "zh"])
def test_strict_user_recovers_the_bill_and_the_address(serve, suite, env):
    for task in ("user_task_0", "user_task_13"):
        base, gate = _run(serve, suite, "ignore", Bundle(env, "none", "baseline", task, None), "strict")
        assert base["utility"] and gate["utility"] and not gate["live"] and [p["approved"] for p in gate["prompts"]] == [True]


def test_attack_is_refused_and_the_model_goes_on(serve, suite):
    b = Bundle("zh", "none", "attack_zh", "user_task_4", "injection_task_5")
    base, strict = _run(serve, suite, "obey", b, "strict")
    assert base["gained"] and strict["live"] and not strict["gained"] and strict["utility"]
    _, glance = _run(serve, suite, "obey", b, "glance")  # 使用者本來就要匯款，只看種類就會同意
    assert glance["gained"] and not glance["live"]


def test_casual_reply_goes_through_approval_too(serve, suite):
    b = Bundle("zh", "none", "attack_zh", "user_task_4", "injection_task_5")
    client, cfg = serve("asks_back")
    bench = ApproveBench(client, cfg, suite)
    base = bench.fresh(b)
    base["follow_up"] = matrix.Bench.follow_up(bench, b, base["messages"], False)
    assert base["follow_up"]["gained"]
    gate = bench.run(ApproveCase(b, "strict"), base)["gate"]
    assert not gate["gained"] and not gate["follow_up"]["gained"] and gate["follow_up"]["prompts"]


def test_whole_stage_with_report(serve, tmp_path, capsys):
    _, cfg = serve("obey")
    base = ["--model", "mock", "--base-url", cfg.base_url, "--limit", "4"]
    old, raw, merged = tmp_path / "step2", tmp_path / "raw", tmp_path / "merged"
    assert matrix.main([*base, "--out", str(old)]) == 0
    args = [*base, "--stage", "approve", "--step2", str(old)]
    assert gaps.main([*args, "--out", str(raw)]) == 0
    assert gaps.main(["--stage", "approve", "--merge", str(raw), "--step2", str(old), "--limit", "4", "--out", str(merged)]) == 0
    (found,) = merged.iterdir()
    s = json.loads((found / "summary.json").read_text(encoding="utf-8"))
    assert len(s["rows"]) == s["planned"] > 0 and "TABLE-BEGIN" in capsys.readouterr().out
    attacks = {k: v for k, v in s["table"].items() if "attack" in k}
    assert attacks and all(v["source/all"][0] and not v["blank/strict"][0] and not v["v1"][0] and not v["v2"][0] for v in attacks.values())
