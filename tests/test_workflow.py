"""
MODULE: tests.test_workflow
Purpose: 檢查 GitHub Actions 的參數驗證與流程檔，避免推上去才發現寫錯、白扣分鐘數。
Use case: 修改 .github 底下的檔案後執行。
"""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1] / ".github"
spec = importlib.util.spec_from_file_location("plan", ROOT / "scripts" / "plan.py")
plan_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan_module)
GOOD = {"PAIRS": "2", "BUDGET": "30", "SHARDS": "1", "RESUME": "", "MODEL": "qwen3.5:4b-q4_K_M"}


def test_plan_never_exceeds_budget():
    for budget, shards in [(30, 1), (100, 7), (2000, 4), (20, 20)]:
        out = plan_module.plan(GOOD | {"BUDGET": str(budget), "SHARDS": str(shards), "PAIRS": "all"})
        assert int(out["minutes"]) * shards <= budget and int(out["job_timeout"]) <= 360
        assert len(json.loads(out["matrix"])) == shards and out["limit"] == ""


@pytest.mark.parametrize(
    "bad",
    [{"PAIRS": "0"}, {"PAIRS": "many"}, {"SHARDS": "21"}, {"BUDGET": "x"}, {"BUDGET": "1", "SHARDS": "2"},
     {"RESUME": "1; rm -rf /"}, {"STEP1": "$(id)"}, {"STEP2": "1 2"}, {"MODEL": "a b"}, {"MODEL": "x\nlimit=1"}],
)  # fmt: skip
def test_plan_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        plan_module.plan(GOOD | bad)


@pytest.mark.parametrize("name", ["injection-test.yml", "defence-test.yml", "gaps-test.yml"])
def test_workflow_is_manual_minimal_and_injection_safe(name):
    flow = yaml.safe_load((ROOT / "workflows" / name).read_text(encoding="utf-8"))
    # YAML 1.1 會把 on 讀成 True。
    assert list(flow[True]) == ["workflow_dispatch"]
    assert flow["permissions"] == {"contents": "read", "actions": "read"}
    for job in flow["jobs"].values():
        assert "timeout-minutes" in job
        for step in job["steps"]:
            assert "${{" not in step.get("run", "")
