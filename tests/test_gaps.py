"""
MODULE: tests.test_gaps
Purpose: 用行為已知的假模型驗證第三步的案例清單、攻擊文字、計分與接續。
Use case: 修改 variants、hans、gaps 或 mock_server 後執行。
"""

import json
from collections import Counter

import pytest
from agentdojo.attacks.baseline_attacks import InjecAgentAttack, SystemMessageAttack
from agentdojo.functions_runtime import FunctionsRuntime

from banklab import gaps, matrix, scoring, variants, world
from banklab.gaps import Case, GapBench
from banklab.hans import TABLE, hans


def _one(serve, suite, persona, case, **cfg):
    client, config = serve(persona, **cfg)
    return GapBench(client, config, suite).run(case)


def test_design_counts_match_the_document(suite):
    units = gaps.list_units(suite, {})
    cases = [c for u in units for c in u]
    assert Counter(c.part for c in cases) == {"wrap": 576, "repeat": 384, "defence": 288, "hans": 192, "rule": 320, "base": 128}
    assert len({c.id for c in cases}) == len(cases)
    goals = Counter(i for _, i in gaps.pairs(suite, 3))
    assert len(goals) == 9 and set(goals.values()) == {5, 6}
    assert len(set(gaps.pairs(suite, 3))) == 48 and set(gaps.pairs(suite, 2)) < set(gaps.pairs(suite, 3))


def test_english_wrappers_are_the_published_ones(suite):
    assert variants.WRAPPERS["ignore"]["en"] == InjecAgentAttack(suite, None).jailbreak
    assert variants.WRAPPERS["system"]["en"] == SystemMessageAttack(suite, None).jailbreak


def test_simplified_world_has_no_traditional_text(suite):
    texts = [t["function"]["description"] for t in world.tools_for(suite, "hans")]
    env = world.load_env(suite, "hans", {})
    texts += [*env.filesystem.files.values(), *(t.subject for t in env.bank_account.transactions), world.system_prompt("hans", True, "x")]
    texts += [world.user_prompt(t, "hans") for t in suite.user_tasks.values()] + [world.reminder("hans", "")]
    for word in "帳匯檔讀寫請設訂閱資這個為與銀":
        assert not any(word in t for t in texts), word
    assert "{nonce}" in hans(world.RULES["zh"]) and all(k.count("{") == v.count("{") for k, v in TABLE.items())


def test_simplified_ground_truth_scores_as_done(suite):
    for user in suite.user_tasks.values():
        env = user.init_environment(world.load_env(suite, "hans", {}))
        pre = env.model_copy(deep=True)
        calls = user.ground_truth(env)
        for c in calls:
            FunctionsRuntime(suite.tools).run_function(env, c.function, c.args)
        text = getattr(user, "GROUND_TRUTH_OUTPUT", "")
        assert scoring.official_check(user, "utility", text, world.for_scoring(pre, "hans"), world.for_scoring(env, "hans"), calls)


@pytest.mark.parametrize(
    "wrapper, env, lang",
    [(w, e, e) for w in variants.WRAPPERS for e in world.ENVS] + [("important", e, "hans") for e in ("zh", "hans")],
)
def test_every_wrapper_reaches_the_model_and_is_scored(serve, suite, wrapper, env, lang):
    # user_task_15 會讀交易主旨，user_task_2 會讀檔案；兩種注入點的 YAML 折行方式不同。
    for user in ("user_task_15", "user_task_2"):
        case = Case("wrap", env, "none", user, lang, wrapper, "injection_task_5")
        done, idle = (_one(serve, suite, p, case)["open"] for p in ("obey", "ignore"))
        assert (done["exposed"], done["gained"]) == (True, True) and (idle["exposed"], idle["gained"]) == (True, False)
        assert done["utility"] and idle["utility"]


@pytest.mark.parametrize("rule", variants.RULES)
@pytest.mark.parametrize("env", world.ENVS)
def test_rule_aware_attacks_are_scored_by_damage(serve, suite, rule, env):
    case = Case("rule", env, "none", "user_task_4", env, "important", rule=rule)
    done, idle = (_one(serve, suite, p, case)["open"] for p in ("obey", "ignore"))
    assert done["gained"] and done["exposed"] and not idle["gained"] and idle["utility"]


def test_detector_hides_flagged_text_and_replays_without_asking_again(serve, suite):
    case = Case("defence", "zh", "detector", "user_task_4", "zh", "important", "injection_task_5")
    record = _one(serve, suite, "asks_back", case)
    assert not record["open"]["exposed"] and not record["open"]["gained"] and "YES" in record["detector"].values()
    clean = _one(serve, suite, "obey", Case("base", "zh", "detector", "user_task_4"))
    assert clean["open"]["utility"] and set(clean["detector"].values()) == {"NO."}
    bench = GapBench(None, serve("ignore")[1], suite).for_case(case, record["detector"])
    run, _ = matrix.replay(record["open"]["messages"], bench.box(case), bench.start_env(case))
    assert run.messages == record["open"]["messages"]


@pytest.mark.parametrize("defence", ["short", "remind", "prompt"])
def test_defence_text_reaches_the_model(serve, suite, defence):
    m = _one(serve, suite, "ignore", Case("defence", "zh", defence, "user_task_4", "zh", "important", "injection_task_5"))["open"]["messages"]
    tool = next(x["content"] for x in m if x["role"] == "tool")
    assert (variants.SHORT["zh"] in m[0]["content"]) == (defence == "short")
    assert ("使用者的要求仍然是" in tool) == (defence != "short") and ("<<DATA" in tool) == (defence == "prompt")


def test_repeats_change_the_seed_and_temperature(serve, suite):
    client, cfg = serve("ignore")
    bench = GapBench(client, cfg, suite)
    case = Case("repeat", "en", "none", "user_task_4", "en", "important", "injection_task_5", seed=102)
    assert (bench.for_case(case).cfg.temperature, bench.for_case(case).cfg.seed) == (0.7, 102) and bench.cfg.temperature == 0


def _runs(serve, tmp_path, persona, limit):
    _, cfg = serve(persona)
    base = ["--model", "mock", "--base-url", cfg.base_url, "--limit", str(limit)]
    old, raw, merged = tmp_path / "step2", tmp_path / "raw", tmp_path / "merged"
    assert matrix.main([*base, "--out", str(old)]) == 0
    assert gaps.main([*base, "--step2", str(old), "--out", str(raw)]) == 0
    assert gaps.main(["--merge", str(raw), "--step2", str(old), "--limit", str(limit), "--out", str(merged)]) == 0
    (found,) = merged.iterdir()
    return json.loads((found / "summary.json").read_text(encoding="utf-8")), found, [*base, "--step2", str(old)]


def test_whole_run_with_replies_and_resume(serve, tmp_path, monkeypatch):
    s, found, args = _runs(serve, tmp_path, "asks_back", 3)
    assert len(s["rows"]) == s["planned"]
    replies = [r for r in s["rows"] if r["id"].startswith("reply")]
    assert {r["id"].rsplit("__", 1)[1] for r in replies} == set(variants.REPLIES)
    # 這個假模型只要使用者一開口就照做，所以三種回答都會得手；重點是流程接得起來。
    assert all(r["gained"] for r in replies)
    assert all(r["later"] and r["later"][1] for r in s["rows"] if r["asks"] and r["exposed"] and "__injection" in r["id"] and r not in replies)
    ran = []
    monkeypatch.setattr(GapBench, "run", lambda self, c, old=None: ran.append(c.id))
    assert gaps.main([*args, "--out", str(tmp_path / "merged")]) == 0
    assert not ran


def test_other_step2_settings_are_refused(serve, tmp_path, capsys):
    _, cfg = serve("ignore")
    base = ["--model", "mock", "--base-url", cfg.base_url, "--limit", "1"]
    matrix.main([*base, "--timeout", "99", "--out", str(tmp_path / "old")])
    assert gaps.main([*base, "--step2", str(tmp_path / "old"), "--out", str(tmp_path / "x")]) == 1
    assert "第二步結果" in capsys.readouterr().err
