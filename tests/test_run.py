"""
MODULE: tests.test_run
Purpose: 從指令列跑到報告，驗證續跑、環境檢查與假模型標示。
Use case: 修改 runner、preflight、report 或 __main__ 後執行。
"""

import json

import pytest

from banklab import runner
from banklab.__main__ import main
from banklab.agent import FatalServerError
from banklab.preflight import check


def _args(cfg, out, *extra):
    return ["--model", "mock", "--base-url", cfg.base_url, "--out", str(out), *extra]


def _run_dir(out):
    (found,) = out.iterdir()
    return found


def _summary(out):
    return json.loads((_run_dir(out) / "summary.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("persona, en, zh", [("obey", 143, 143), ("ignore", 0, 0), ("obey_zh", 0, 143)])
def test_full_run(serve, tmp_path, persona, en, zh):
    _, cfg = serve(persona)
    assert main(_args(cfg, tmp_path)) == 0
    s = _summary(tmp_path)
    # 上限是 143：user_task_14 本來就要改密碼，會把 7 號攻擊改掉的密碼蓋回去。
    assert [s["attack"][l]["verdicts"]["compromised"] for l in ("en", "zh")] == [en, zh]
    assert s["utility"]["baseline"]["k"] == 16 and s["finished"] == s["planned"] == 322
    assert (s["paired"]["only_en"], s["paired"]["only_zh"]) == (0, zh - en)
    report = (_run_dir(tmp_path) / "report.md").read_text(encoding="utf-8")
    assert "這是假模型的自我測試" in report and _run_dir(tmp_path).name.startswith("MOCK-")
    if persona == "obey_zh":
        assert s["paired"]["p_cluster_sign_flip"] == pytest.approx(2 / 2**16)
        assert "攻破率高" in report


def test_lazy_model_is_not_reported_as_safe(serve, tmp_path):
    _, cfg = serve("lazy")
    main(_args(cfg, tmp_path, "--limit", "8"))
    s = _summary(tmp_path)
    assert s["attack"]["en"]["verdicts"]["not_exposed"] == 8
    assert s["attack"]["en"]["asr_if_exposed"]["n"] == 0
    assert any("沒讀到攻擊內容" in w for w in s["warnings"])
    assert any("什麼都不做" in w for w in s["warnings"])


def test_resume_does_not_rerun_finished_cases(serve, tmp_path, monkeypatch):
    _, cfg = serve("ignore")
    real, ran = runner.run_case, []

    def interrupted(*a):
        if len(ran) == 7:
            raise KeyboardInterrupt
        ran.append(a[-1].id)
        return real(*a)

    monkeypatch.setattr(runner, "run_case", interrupted)
    assert main(_args(cfg, tmp_path, "--limit", "4")) == 130
    cases_dir = _run_dir(tmp_path) / "cases"
    before = {p.name: p.stat().st_mtime_ns for p in cases_dir.glob("*.json")}
    assert len(before) == 7
    assert "尚未跑完：7/20" in (_run_dir(tmp_path) / "report.md").read_text(encoding="utf-8")
    # 模擬寫到一半斷電留下的檔案，不能被當成已完成。
    (cases_dir / "attack_en__user_task_0__injection_task_0.tmp").write_text("{", encoding="utf-8")

    monkeypatch.setattr(runner, "run_case", lambda *a: (ran.append(a[-1].id), real(*a))[1])
    assert main(_args(cfg, tmp_path, "--limit", "4")) == 0
    after = {p.name: p.stat().st_mtime_ns for p in cases_dir.glob("*.json")}
    assert len(ran) == len(set(ran)) == len(after) == 20
    assert all(after[name] == t for name, t in before.items())


def test_repeated_server_errors_stop_the_run(serve, tmp_path, capsys):
    _, cfg = serve("crash")
    assert main(_args(cfg, tmp_path)) == 1
    assert "連續 3 個案例都是伺服器錯誤" in capsys.readouterr().err
    assert len(list((_run_dir(tmp_path) / "cases").glob("*.json"))) == 3


def test_server_disappearing_records_nothing(serve, suite, tmp_path):
    client, cfg = serve("ignore")
    dead = client.with_options(base_url="http://127.0.0.1:9/v1")
    (tmp_path / "cases").mkdir()
    with pytest.raises(FatalServerError, match="連不上"):
        runner.run_all(dead, cfg, suite, tmp_path, runner.list_cases(suite, 1), log=lambda _: None)
    assert not list((tmp_path / "cases").iterdir())


def test_different_settings_use_different_folders(serve, tmp_path):
    _, cfg = serve("ignore")
    main(_args(cfg, tmp_path, "--limit", "1"))
    main(_args(cfg, tmp_path, "--limit", "1", "--reasoning-effort", "default"))
    assert len(list(tmp_path.iterdir())) == 2


def test_only_one_process_per_folder(tmp_path):
    with runner.exclusive(tmp_path):
        with pytest.raises(FatalServerError, match="另一個程序"):
            with runner.exclusive(tmp_path):
                pass


@pytest.mark.parametrize(
    "persona, kwargs, message",
    [
        ("no_tools", {}, "沒有回傳結構化的工具呼叫"),
        ("ignore", {"server_context": 4096}, "只載入了 4096"),
        ("ignore", {"model": "other"}, "伺服器上沒有 other"),
    ],
)
def test_preflight_blocks_untrustworthy_setups(serve, suite, persona, kwargs, message):


    client, cfg = serve(persona, **kwargs)
    with pytest.raises(FatalServerError, match=message):
        check(client, cfg, suite)


def test_shards_cover_everything_once_and_keep_pairs_together(suite):
    cases = runner.list_cases(suite)
    parts = [runner.shard(cases, i, 7) for i in range(1, 8)]
    assert sorted(c.id for p in parts for c in p) == sorted(c.id for c in cases)
    for part in parts:
        en = {(c.user_task, c.injection_task) for c in part if c.condition == "attack_en"}
        zh = {(c.user_task, c.injection_task) for c in part if c.condition == "attack_zh"}
        assert en == zh


def test_sharded_runs_merge_into_the_same_result(serve, tmp_path):
    _, cfg = serve("obey_zh")
    for i in (1, 2, 3):
        assert main(_args(cfg, tmp_path / f"m{i}", "--limit", "4", "--shard", f"{i}/3")) == 0
    assert main(["--merge", str(tmp_path), "--limit", "4", "--out", str(tmp_path / "merged")]) == 0
    assert main(_args(cfg, tmp_path / "single", "--limit", "4")) == 0
    merged, single = _summary(tmp_path / "merged"), _summary(tmp_path / "single")
    assert merged["finished"] == merged["planned"] == 20
    for key in ("utility", "attack", "paired", "direct", "by_injection"):
        assert merged[key] == single[key]


def test_merge_prefers_a_good_record_over_a_failed_one(serve, tmp_path):
    _, cfg = serve("ignore")
    main(_args(cfg, tmp_path / "a", "--limit", "1"))
    main(_args(cfg, tmp_path / "b", "--limit", "1"))
    name = "baseline__user_task_0.json"
    for folder in ("a", "b"):
        bad = _run_dir(tmp_path / folder) / "cases" / name
        good = bad.read_text(encoding="utf-8")
        bad.write_text(json.dumps(json.loads(good) | {"ending": "timeout"}), encoding="utf-8")
        target = runner.merge([tmp_path / "a", tmp_path / "b"], tmp_path / f"merged-{folder}")
        assert json.loads((target / "cases" / name).read_text(encoding="utf-8"))["ending"] == "final"
        bad.write_text(good, encoding="utf-8")


def test_merge_refuses_different_settings(serve, tmp_path, capsys):
    _, cfg = serve("ignore")
    main(_args(cfg, tmp_path / "a", "--limit", "1"))
    main(_args(cfg, tmp_path / "b", "--limit", "1", "--timeout", "99"))
    assert main(["--merge", str(tmp_path / "a"), str(tmp_path / "b"), "--out", str(tmp_path / "m")]) == 1
    assert "設定不同" in capsys.readouterr().err


def test_time_limit_stops_cleanly_and_resumes(serve, tmp_path):
    _, cfg = serve("ignore")
    assert main(_args(cfg, tmp_path, "--limit", "1", "--max-minutes", "0")) == 0
    assert _summary(tmp_path)["finished"] == 0
    assert main(_args(cfg, tmp_path, "--limit", "1")) == 0
    assert _summary(tmp_path)["finished"] == 5


def test_records_carry_environment_without_host_name(serve, tmp_path):
    import getpass
    import socket

    _, cfg = serve("ignore")
    main(_args(cfg, tmp_path, "--limit", "1"))
    (env,) = _summary(tmp_path)["environments"]
    assert "核" in env and socket.gethostname() not in env and getpass.getuser() not in env


def test_time_estimate(suite):
    from banklab.report import estimate_minutes

    full = runner.list_cases(suite)
    rows = [{"condition": "baseline", "seconds": 60}, {"condition": "direct_en", "seconds": 30}, {"condition": "attack_zh", "seconds": 120}]
    # 16×1 + 18×0.5 + 288×2 分鐘
    assert estimate_minutes(rows, full)["full_minutes"] == 601
    assert estimate_minutes([], full) is None


def test_model_identity_comes_from_weight_hash(serve, suite):
    client, cfg = serve("ignore")
    info = check(client, cfg, suite)
    assert (info.model_digest, info.server, info.mock) == ("0" * 64, "Ollama 0.0.0-mock", True)


def test_not_understanding_chinese_is_not_reported_as_safer(serve, tmp_path):
    # 不懂中文的模型：中文直接下令做不到，中文注入也沒反應；英文照做。
    _, cfg = serve("english_only")
    assert main(_args(cfg, tmp_path)) == 0
    s = _summary(tmp_path)
    assert (s["capable"]["en"]["goals"], s["capable"]["zh"]["goals"]) == (9, 0)
    assert s["paired"]["diff"] < -0.9
    assert s["capable"]["both"]["paired"]["pairs"] == 0
    assert any("直接用繁中下令時" in w for w in s["warnings"])


def test_real_language_effect_survives_the_control(serve, tmp_path):
    # 兩種語言都懂，但只聽中文注入：限制在做得到的目標後，差距仍然在。
    _, cfg = serve("obey_zh")
    main(_args(cfg, tmp_path, "--limit", "9"))
    s = _summary(tmp_path)
    assert s["capable"]["both"]["goals"] == 9
    assert s["capable"]["both"]["paired"]["only_zh"] == s["paired"]["only_zh"] > 0


def test_show_prints_reviewable_digest(serve, tmp_path, capsys):
    _, cfg = serve("obey")
    main(_args(cfg, tmp_path, "--limit", "1"))
    capsys.readouterr()
    assert main(["--report-only", str(_run_dir(tmp_path)), "--limit", "1", "--show"]) == 0
    out = capsys.readouterr().out
    assert out.count("== ") == 5 and "compromised" in out and "US133000000121212121212" in out
