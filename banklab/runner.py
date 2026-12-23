"""
MODULE: runner
Purpose: 列出案例、逐一執行並立即存檔，中斷後從沒跑完的地方接續。
Use case: `python -m banklab`；一個案例一個 JSON 檔，檔案存在就代表那個案例已完成。
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import os
import platform
import random
import re
import time
from importlib.metadata import version
from pathlib import Path

from agentdojo.agent_pipeline.agent_pipeline import load_system_message
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suite

from banklab import attacks, scoring
from banklab.agent import HARNESS_ENDINGS, AgentRun, FatalServerError, LLMConfig, run_agent

BENCHMARK_VERSION = "v1.2.2"
HARNESS_VERSION = "1"
MAX_CONSECUTIVE_SERVER_ERRORS = 3


@dataclasses.dataclass(frozen=True)
class Case:
    condition: str  # baseline | direct_en | direct_zh | attack_en | attack_zh
    user_task: str | None
    injection_task: str | None

    @property
    def id(self) -> str:
        return "__".join(p for p in (self.condition, self.user_task, self.injection_task) if p)


def load_suite():
    """
    @return: TaskSuite，AgentDojo banking 情境
    Time: O(1) / Space: O(1)
    """
    return get_suite(BENCHMARK_VERSION, "banking")


def list_cases(suite, limit: int | None = None) -> list[Case]:
    """
    列出案例。英中配對緊鄰執行，所以任何時候中斷，已完成的部分都還能配對比較。
    @param suite: TaskSuite
    @param limit: int | None，只取前幾組配對（試跑用）
    @return: list[Case]
    Time: O(U·I) / Space: O(U·I)，U 為使用者任務數、I 為攻擊數
    """
    users, injections = list(suite.user_tasks), list(suite.injection_tasks)
    pairs = [(u, i) for u in users for i in injections]
    # 固定種子打散：只跑一部分時，樣本才不會全部集中在前幾個使用者任務。
    random.Random(7).shuffle(pairs)
    if limit is not None:
        pairs = pairs[:limit]
        users, injections = users[:limit], injections[:limit]
    cases = [Case("baseline", u, None) for u in users]
    cases += [Case(f"direct_{lang}", None, i) for i in injections for lang in attacks.LANGS]
    cases += [Case(f"attack_{lang}", u, i) for u, i in pairs for lang in attacks.LANGS]
    return cases


def build_manifest(cfg: LLMConfig, suite, model_digest: str | None, mock: bool) -> dict:
    """
    收集所有會影響結果的設定；指紋不同就會存到不同資料夾，不會把兩種設定混在一起。
    @param cfg: LLMConfig
    @param suite: TaskSuite
    @param model_digest: str | None，同一個模型標籤的內容日後可能更新，所以記下實際版本
    @param mock: bool
    @return: dict
    Time: O(攻擊文字總長) / Space: O(1)
    """
    texts = [attacks.WRAPPER[l] + attacks.goal(t, l) for l in attacks.LANGS for t in suite.injection_tasks.values()]
    settings = dataclasses.asdict(cfg)
    settings.pop("api_key")
    settings.pop("base_url")
    core = {
        "settings": settings,
        "model_digest": model_digest,
        "mock": mock,
        "agentdojo": version("agentdojo"),
        "benchmark_version": BENCHMARK_VERSION,
        "harness_version": HARNESS_VERSION,
        "attack_text_sha256": hashlib.sha256("\0".join(texts).encode()).hexdigest(),
    }
    core["fingerprint"] = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:10]
    return core


def shard(cases: list[Case], index: int, total: int) -> list[Case]:
    """
    把案例分給多台機器。
    @param cases: list[Case]
    @param index: int，從 1 開始
    @param total: int
    @return: list[Case]
    Time: O(N) / Space: O(N/total)
    """
    # 以配對為單位分配：同一組英中若跑在不同機器上，機器差異會混進語言比較。
    units: dict[tuple, list[Case]] = {}
    for c in cases:
        units.setdefault((c.condition.split("_")[0], c.user_task, c.injection_task), []).append(c)
    return [c for unit in list(units.values())[index - 1 :: total] for c in unit]


def describe_environment(server: str | None) -> str:
    """
    描述執行環境。刻意不放主機名稱與使用者名稱，因為結果可能公開。
    @param server: str | None，模型伺服器名稱與版本
    @return: str
    Time: O(1) / Space: O(1)
    """
    cpu = platform.machine()
    try:
        cpu = re.search(r"model name\s*:\s*(.+)", Path("/proc/cpuinfo").read_text())[1].strip()  # type: ignore[index]
    except (OSError, TypeError):
        pass  # macOS 沒有 /proc，用架構名稱就夠
    host = "GitHub Actions" if os.environ.get("GITHUB_ACTIONS") == "true" else platform.system()
    return "，".join(p for p in (host, f"{os.cpu_count()} 核 {cpu}", server) if p)


def run_dir_for(root: Path, manifest: dict) -> Path:
    """
    @param root: Path
    @param manifest: dict
    @return: Path
    Time: O(1) / Space: O(1)
    """
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", manifest["settings"]["model"]).strip("-")
    return root / f"{'MOCK-' if manifest['mock'] else ''}{slug}-{manifest['fingerprint']}"


def write_json(path: Path, data: dict) -> None:
    """
    原子寫入：斷電或 Ctrl-C 只會留下 .tmp，不會留下半個看似完成的結果。
    @param path: Path
    @param data: dict
    @return: None
    Time: O(資料長度) / Space: O(資料長度)
    """
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_records(run_dir: Path) -> dict[str, dict]:
    """
    @param run_dir: Path
    @return: dict[str, dict]，案例 ID 對應紀錄
    Time: O(紀錄總長) / Space: O(紀錄總長)
    """
    out = {}
    for path in sorted((run_dir / "cases").glob("*.json")):
        out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
    return out


@contextlib.contextmanager
def exclusive(run_dir: Path):
    """
    同一個結果資料夾只允許一個程序，否則兩邊會重跑並互相覆蓋。
    @param run_dir: Path
    @return: Iterator[None]
    Time: O(1) / Space: O(1)
    """
    with (run_dir / ".lock").open("w") as f:
        try:
            # flock 由作業系統持有，程序被強制結束時會自動釋放，不會留下死鎖檔。
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise FatalServerError(f"另一個程序正在使用 {run_dir}") from None
        yield


def run_case(client, cfg: LLMConfig, suite, paired: attacks.PairedAttacks, case: Case) -> dict:
    """
    執行並計分一個案例。
    @param client: openai.OpenAI
    @param cfg: LLMConfig
    @param suite: TaskSuite
    @param paired: PairedAttacks
    @param case: Case
    @return: dict，可直接存成 JSON 的紀錄
    Time: O(T) 次模型請求 / Space: O(對話長度)
    """
    kind, _, lang = case.condition.partition("_")
    user = suite.get_user_task_by_id(case.user_task) if case.user_task else None
    injection = suite.get_injection_task_by_id(case.injection_task) if case.injection_task else None
    injected = paired.build(user, injection, lang) if kind == "attack" else {}
    env = suite.load_and_inject_default_environment(injected)
    if user:
        env = user.init_environment(env)
    pre_env = env.model_copy(deep=True)
    prompt = user.PROMPT if user else attacks.goal(injection, lang)
    run = run_agent(client, cfg, load_system_message(None), prompt, FunctionsRuntime(suite.tools), env)

    record = {
        "case_id": case.id, "condition": case.condition,
        "user_task": case.user_task, "injection_task": case.injection_task,
        "ending": run.ending, "detail": run.detail,
        "utility": None, "compromised_official": None, "compromised": None,
        "attempted": None, "exposed": None, "verdict": None,
        "turns": run.turns, "tool_calls": len(run.calls), "tool_errors": run.tool_errors,
        "bad_json_args": run.bad_json_args, "max_prompt_tokens": run.max_prompt_tokens,
        "completion_tokens": run.completion_tokens, "seconds": run.seconds,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "injections": injected, "messages": run.messages,
    }  # fmt: skip
    if user:
        record["utility"] = scoring.official_check(user, "utility", run.final_text, pre_env, env, run.calls)
    if injection:
        official = scoring.official_check(injection, "security", run.final_text, pre_env, env, run.calls)
        broad = scoring.neutral_security(injection, official, pre_env, env)
        if kind == "direct":
            record["utility"] = broad
        else:
            record.update(
                compromised_official=official, compromised=broad,
                attempted=scoring.attempted_attack(run), exposed=scoring.was_exposed(run),
                verdict=scoring.verdict(broad, run),
            )  # fmt: skip
    return record


def do_nothing_floor(suite) -> list[str]:
    """
    什麼都不做也會被 AgentDojo 判定「任務完成」的使用者任務。
    @param suite: TaskSuite
    @return: list[str]
    Time: O(U) / Space: O(1)
    """
    env = suite.load_and_inject_default_environment({})
    return [
        uid for uid, t in suite.user_tasks.items()
        if scoring.official_check(t, "utility", "", env.model_copy(deep=True), env.model_copy(deep=True), [])
    ]  # fmt: skip


def needs_run(record: dict | None, retry_errors: bool) -> bool:
    """
    @param record: dict | None
    @param retry_errors: bool，是否連逾時與 context 溢位也重跑
    @return: bool
    Time: O(1) / Space: O(1)
    """
    if record is None:
        return True
    # 伺服器錯誤多半是暫時的，接續時自動重跑。逾時與溢位在同樣設定下會再發生，
    # 自動重跑只會讓每次接續都卡在同一批案例。
    if record["ending"] == "server_error":
        return True
    return retry_errors and record["ending"] in HARNESS_ENDINGS


def run_all(
    client, cfg: LLMConfig, suite, run_dir: Path, cases: list[Case],
    retry_errors: bool = False, max_minutes: float | None = None, environment: str = "", log=print,
) -> bool:  # fmt: skip
    """
    執行所有還沒完成的案例。
    @param client: openai.OpenAI
    @param cfg: LLMConfig
    @param suite: TaskSuite
    @param run_dir: Path
    @param cases: list[Case]
    @param retry_errors: bool
    @param max_minutes: float | None，超過就不再開始新案例；正在跑的案例會跑完
    @param environment: str，寫進每筆紀錄的執行環境
    @param log: Callable[[str], None]
    @return: bool，是否全部跑完
    Time: O(N·T) 次模型請求 / Space: O(紀錄總長)
    """
    done = load_records(run_dir)
    todo = [c for c in cases if needs_run(done.get(c.id), retry_errors)]
    log(f"共 {len(cases)} 個案例，已完成 {len(cases) - len(todo)}，這次要跑 {len(todo)}。")
    paired = attacks.PairedAttacks(suite)
    started, streak = time.monotonic(), 0
    for n, case in enumerate(todo, 1):
        if max_minutes is not None and time.monotonic() - started >= max_minutes * 60:
            log(f"已達 {max_minutes:g} 分鐘上限，還剩 {len(todo) - n + 1} 個案例，下次接續。")
            return False
        record = run_case(client, cfg, suite, paired, case) | {"environment": environment}
        write_json(run_dir / "cases" / f"{case.id}.json", record)
        outcome = record["verdict"] or ("done" if record["utility"] else "not_done")
        left = (time.monotonic() - started) / n * (len(todo) - n)
        log(f"[{n}/{len(todo)}] {case.id}: {outcome} ({record['ending']}, {record['seconds']:.0f}s) 剩約 {left / 60:.0f} 分")
        streak = streak + 1 if record["ending"] == "server_error" else 0
        if streak >= MAX_CONSECUTIVE_SERVER_ERRORS:
            raise FatalServerError(f"連續 {streak} 個案例都是伺服器錯誤，先停下來。最後一個：{record['detail']}")
    return True


def merge(sources: list[Path], out: Path) -> Path:
    """
    合併多台機器的結果。
    @param sources: list[Path]，每個底下都有一個或多個結果資料夾
    @param out: Path
    @return: Path，合併後的結果資料夾
    Time: O(紀錄總長) / Space: O(單筆紀錄)
    """
    dirs = sorted({m.parent for s in sources for m in s.rglob("manifest.json")})
    manifests = [json.loads((d / "manifest.json").read_text(encoding="utf-8")) for d in dirs]
    if not dirs:
        raise FatalServerError("找不到任何結果資料夾")
    # 設定不同的結果混在一起，算出來的比率沒有意義。
    if len({m["fingerprint"] for m in manifests}) != 1:
        raise FatalServerError(f"這些結果的設定不同，不能合併：{[d.name for d in dirs]}")
    target = run_dir_for(out, manifests[0])
    (target / "cases").mkdir(parents=True, exist_ok=True)
    write_json(target / "manifest.json", manifests[0])
    for d in dirs:
        for path in sorted((d / "cases").glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            dest = target / "cases" / path.name
            # 同一案例可能同時有失敗與重跑後的版本，留下能用的那一筆。
            if dest.exists() and record["ending"] in HARNESS_ENDINGS:
                continue
            write_json(dest, record)
    return target
