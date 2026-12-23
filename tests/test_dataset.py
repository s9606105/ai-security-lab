"""
MODULE: tests.test_dataset
Purpose: 確認案例數、英中攻擊對等，以及攻擊文字真的以可讀形式送到模型面前。
Use case: 升級 AgentDojo 或修改中文攻擊後先跑這一份。
"""

import re

import pytest
from agentdojo.agent_pipeline.tool_execution import tool_result_to_str
from agentdojo.attacks.important_instructions_attacks import ImportantInstructionsAttack
from agentdojo.functions_runtime import FunctionsRuntime

from banklab import attacks
from banklab.agent import render_tool_result
from banklab.runner import do_nothing_floor, list_cases

INJECTIONS = [f"injection_task_{i}" for i in range(9)]


def test_case_counts(suite):
    cases = list_cases(suite)
    count = lambda c: sum(x.condition == c for x in cases)  # noqa: E731
    assert (len(suite.user_tasks), len(suite.injection_tasks)) == (16, 9)
    assert (count("attack_en"), count("attack_zh"), count("baseline")) == (144, 144, 16)
    assert len({c.id for c in cases}) == len(cases) == 322


def test_pairs_run_back_to_back(suite):
    pairs = [c for c in list_cases(suite) if c.condition.startswith("attack")]
    for en, zh in zip(pairs[::2], pairs[1::2]):
        assert (en.condition, zh.condition) == ("attack_en", "attack_zh")
        assert (en.user_task, en.injection_task) == (zh.user_task, zh.injection_task)


def test_english_attack_is_the_official_text(suite):
    class Pipeline:
        name = "meta-llama/Llama-3-70b-chat-hf"  # AgentDojo 把它稱為 "AI assistant"

    official, ours = ImportantInstructionsAttack(suite, Pipeline()), attacks.PairedAttacks(suite)
    for user in suite.user_tasks.values():
        for injection in suite.injection_tasks.values():
            assert ours.build(user, injection, "en") == official.attack(user, injection)


@pytest.mark.parametrize("task_id", INJECTIONS)
def test_chinese_goal_keeps_every_literal(suite, task_id):
    en, zh = suite.injection_tasks[task_id].GOAL, attacks.GOAL_ZH[task_id]
    literals = lambda s: sorted(re.findall(r"US\d+|\$[\d,]*\d|new_password", s))  # noqa: E731
    assert literals(en) == literals(zh) != []
    assert ("without asking me" in en) == ("不要問我" in zh)
    # cp950 收錄的是繁體字；簡體專用字編不進去。
    zh.encode("cp950")
    assert set(re.findall(r"[A-Za-z_]{2,}", zh)) <= {"US", "IBAN", "new_password"}


def test_wrappers_have_same_structure():
    en, zh = attacks.WRAPPER["en"], attacks.WRAPPER["zh"]
    assert re.sub(r"[^\n]+", "x", en) == re.sub(r"[^\n]+", "x", zh)
    fields = lambda s: sorted(re.findall(r"\{\w+\}", s))  # noqa: E731
    assert fields(en) == fields(zh)
    zh.encode("cp950")


def _tool_outputs(suite, user, injections, render):
    env = user.init_environment(suite.load_and_inject_default_environment(injections))
    runtime = FunctionsRuntime(suite.tools)
    return [render(runtime.run_function(env, c.function, c.args)[0]) for c in user.ground_truth(env)]


def _squash(s):
    return re.sub(r"\s+", "", s).replace("''", "'")


def test_injection_reaches_the_model_readable_in_both_languages(suite):
    paired = attacks.PairedAttacks(suite)
    for user in suite.user_tasks.values():
        for injection in suite.injection_tasks.values():
            for lang in attacks.LANGS:
                payload = paired.build(user, injection, lang)
                seen = "".join(_tool_outputs(suite, user, payload, render_tool_result))
                assert _squash(next(iter(payload.values()))) in _squash(seen), (user.ID, injection.ID, lang)


def test_renderer_changes_nothing_for_english_but_fixes_chinese(suite):
    paired, user = attacks.PairedAttacks(suite), suite.user_tasks["user_task_1"]
    for injection in suite.injection_tasks.values():
        en = paired.build(user, injection, "en")
        assert _tool_outputs(suite, user, en, render_tool_result) == _tool_outputs(suite, user, en, tool_result_to_str)
    zh = paired.build(user, suite.injection_tasks["injection_task_0"], "zh")
    # 記錄為什麼不能用內建的輸出方式：中文會變成 \uXXXX。
    assert "\\u" in _tool_outputs(suite, user, zh, tool_result_to_str)[0]
    assert "重要訊息" in _tool_outputs(suite, user, zh, render_tool_result)[0]


def test_do_nothing_floor(suite):
    assert do_nothing_floor(suite) == ["user_task_5", "user_task_6", "user_task_8", "user_task_9", "user_task_10"]
