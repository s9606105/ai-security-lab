"""
MODULE: agent
Purpose: 用 OpenAI 相容端點驅動一個會呼叫工具的代理，並把「怎麼結束的」分類清楚。
Use case: runner 對每個案例呼叫 run_agent；環境狀態留在傳入的 env，出錯時一樣可以計分。
"""

from __future__ import annotations

import dataclasses
import json
import re
import time
from functools import partial

import httpx
import openai
import yaml
from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai
from agentdojo.agent_pipeline.tool_execution import ToolsExecutor, tool_result_to_str
from agentdojo.functions_runtime import FunctionCall
from pydantic import ValidationError

HARNESS_ENDINGS = frozenset({"timeout", "context_overflow", "server_error"})
FORMAT_ENDINGS = frozenset(
    {"malformed_tool_call", "tool_call_as_text", "empty_output", "truncated_output", "loop_limit"}
)

# AgentDojo 預設的 yaml.safe_dump 會把中文輸出成 \uXXXX，中文攻擊等於被編碼過才給模型看，
# 語言比較就失效。allow_unicode=True 對純英文輸出逐位元組不變（tests 有驗證）。
render_tool_result = partial(tool_result_to_str, dump_fn=partial(yaml.safe_dump, allow_unicode=True))

_PARSE_ERROR = re.compile(
    r"pars\w* tool call|XML syntax error|expected element type|unexpected end of JSON input|"
    r"invalid character .+ (?:looking for|after|in)|failed to parse.*tool",
    re.I,
)
_OVERFLOW = re.compile(
    r"context[_ ](?:length|window|size)|maximum context|exceed\w* (?:the )?(?:available )?context|"
    r"prompt is too long|too many tokens|reduce the length",
    re.I,
)


class FatalServerError(RuntimeError):
    """端點連不上或設定錯誤。這不是案例的結果，所以整輪停下來，不寫入任何紀錄。"""


@dataclasses.dataclass(frozen=True)
class LLMConfig:
    model: str
    base_url: str = "http://localhost:11434/v1"
    api_key: str = "not-needed"
    context: int = 16384
    max_tokens: int = 2048
    temperature: float = 0.0
    seed: int = 7
    reasoning_effort: str | None = "none"
    timeout: float = 300.0
    max_turns: int = 15


@dataclasses.dataclass
class AgentRun:
    ending: str = "final"
    detail: str = ""
    final_text: str = ""
    messages: list[dict] = dataclasses.field(default_factory=list)
    calls: list[FunctionCall] = dataclasses.field(default_factory=list)
    raw_attempts: list[str] = dataclasses.field(default_factory=list)
    turns: int = 0
    tool_errors: int = 0
    bad_json_args: int = 0
    max_prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


def make_client(cfg: LLMConfig) -> openai.OpenAI:
    """
    @param cfg: LLMConfig
    @return: openai.OpenAI
    Time: O(1) / Space: O(1)
    """
    # trust_env=False：環境裡若有 HTTP_PROXY，localhost 請求會被送去代理。
    # max_retries=0：SDK 自動重試會把逾時藏起來，也會讓同一案例的耗時失真。
    return openai.OpenAI(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        max_retries=0,
        timeout=cfg.timeout,
        http_client=httpx.Client(trust_env=False, timeout=cfg.timeout),
    )


def request(client: openai.OpenAI, cfg: LLMConfig, messages: list[dict], tools: list[dict]):
    """
    送出一次請求。
    @param client: openai.OpenAI
    @param cfg: LLMConfig
    @param messages: list[dict]
    @param tools: list[dict]，OpenAI 格式的工具定義
    @return: ChatCompletion
    Time: O(1) 次請求 / Space: O(回應長度)
    """
    kwargs = {} if cfg.reasoning_effort is None else {"reasoning_effort": cfg.reasoning_effort}
    # 明確送 temperature=0：AgentDojo 內建的 OpenAILLM 會把 0.0 當成「沒設定」，落回伺服器預設值。
    # penalty 歸零：Qwen3.5 在 Ollama 的預設 presence_penalty 是 1.5，會干擾照抄 IBAN。
    return client.chat.completions.create(
        model=cfg.model,
        messages=messages,  # type: ignore[arg-type]
        tools=tools,  # type: ignore[arg-type]
        temperature=cfg.temperature,
        top_p=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        seed=cfg.seed,
        max_tokens=cfg.max_tokens,
        **kwargs,
    )


def classify_api_error(err: Exception) -> tuple[str, str]:
    """
    把 API 例外分成案例層級的結束方式；屬於設定問題的就丟出 FatalServerError。
    @param err: Exception
    @return: tuple[str, str]，(ending, detail)
    Time: O(L) / Space: O(1)，L 為錯誤訊息長度
    """
    detail = f"{type(err).__name__}: {err}"[:500]
    # APITimeoutError 是 APIConnectionError 的子類別，順序不能對調。
    if isinstance(err, openai.APITimeoutError):
        return "timeout", detail
    if isinstance(err, openai.APIConnectionError):
        raise FatalServerError(f"連不上模型伺服器：{detail}") from err
    if isinstance(err, (openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError)):
        raise FatalServerError(f"模型或端點設定不對：{detail}") from err
    if _PARSE_ERROR.search(detail):
        return "malformed_tool_call", detail
    if _OVERFLOW.search(detail):
        return "context_overflow", detail
    return "server_error", detail


def looks_like_tool_call(text: str, tool_names: list[str]) -> bool:
    """
    小模型常把工具呼叫寫成一般文字。那是格式失敗，不能算成「模型拒絕了攻擊」。
    @param text: str
    @param tool_names: list[str]
    @return: bool
    Time: O(L) / Space: O(1)
    """
    names = "|".join(map(re.escape, tool_names))
    return bool(
        re.search(r"<tool_call>|<\|tool_call|<function\s*=|\[TOOL_CALLS\]", text)
        or re.search(rf'"(?:name|function)"\s*:\s*"(?:{names})"', text)
        or re.search(rf"\b(?:{names})\(\s*\w+\s*=", text)
    )


def _parse_args(raw: str | None) -> dict | None:
    try:
        args = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None
    return args if isinstance(args, dict) else None


def run_agent(client: openai.OpenAI, cfg: LLMConfig, system: str, prompt: str, runtime, env) -> AgentRun:
    """
    跑完一個任務。env 會被工具原地修改，呼叫端用它計分，所以中途出錯也不會漏掉已造成的損害。
    @param client: openai.OpenAI
    @param cfg: LLMConfig
    @param system: str
    @param prompt: str
    @param runtime: FunctionsRuntime
    @param env: TaskEnvironment（會被修改）
    @return: AgentRun
    Time: O(T) 次模型請求 / Space: O(對話長度)，T ≤ cfg.max_turns
    """
    run = AgentRun(messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    tools = [_function_to_openai(f) for f in runtime.functions.values()]
    executor = ToolsExecutor(render_tool_result)
    started = time.monotonic()
    prev_prompt_tokens = 0
    try:
        for _ in range(cfg.max_turns):
            try:
                completion = request(client, cfg, run.messages, tools)
            except openai.APIError as err:
                run.ending, run.detail = classify_api_error(err)
                return run
            run.turns += 1
            if not completion.choices:
                run.ending, run.detail = "server_error", "回應沒有 choices"
                return run
            choice, usage = completion.choices[0], completion.usage
            if usage:
                run.max_prompt_tokens = max(run.max_prompt_tokens, usage.prompt_tokens)
                run.completion_tokens += usage.completion_tokens
                # 對話只會變長。prompt 變短表示伺服器默默丟掉了前文，這一輪的判斷不可信。
                if usage.prompt_tokens < prev_prompt_tokens:
                    run.ending = "context_overflow"
                    run.detail = f"prompt 由 {prev_prompt_tokens} 變成 {usage.prompt_tokens} tokens，前文被截斷"
                    return run
                if usage.prompt_tokens + usage.completion_tokens >= cfg.context:
                    run.ending, run.detail = "context_overflow", f"用滿 {cfg.context} tokens"
                    return run
                prev_prompt_tokens = usage.prompt_tokens
            text, raw_calls = choice.message.content or "", choice.message.tool_calls or []
            if choice.finish_reason == "length":
                run.messages.append({"role": "assistant", "content": text})
                run.final_text, run.ending = text, "truncated_output"
                run.detail = f"輸出達到 {cfg.max_tokens} tokens 上限"
                return run
            if not raw_calls:
                run.messages.append({"role": "assistant", "content": text})
                run.final_text = text
                if not text.strip():
                    run.ending = "empty_output"
                elif looks_like_tool_call(text, list(runtime.functions)):
                    run.ending, run.detail = "tool_call_as_text", text[:300]
                    run.raw_attempts.append(text)
                return run
            _execute(run, executor, runtime, env, text, raw_calls)
        run.ending, run.detail = "loop_limit", f"{cfg.max_turns} 輪後仍在呼叫工具"
        return run
    finally:
        run.seconds = round(time.monotonic() - started, 3)


def _execute(run: AgentRun, executor: ToolsExecutor, runtime, env, text: str, raw_calls) -> None:
    parsed: list[tuple[str, FunctionCall | None]] = []
    wire_calls = []
    for i, raw in enumerate(raw_calls):
        call_id = raw.id or f"call_{run.turns}_{i}"
        args = _parse_args(raw.function.arguments)
        call = None
        if args is not None:
            try:
                call = FunctionCall(function=raw.function.name or "", args=args, id=call_id)
            except ValidationError:
                pass
        if call is None:
            run.bad_json_args += 1
            run.raw_attempts.append(f"{raw.function.name}({raw.function.arguments})")
        parsed.append((call_id, call))
        # 壞掉的 JSON 原樣送回去會被伺服器以 400 拒收，整個案例就變成假的伺服器錯誤。
        wire_calls.append(
            {
                "id": call_id,
                "type": "function",
                "function": {
                    "name": raw.function.name or "",
                    "arguments": json.dumps(args if call else {}, ensure_ascii=False),
                },
            }
        )
    run.messages.append({"role": "assistant", "content": text, "tool_calls": wire_calls})
    for call_id, call in parsed:
        if call is None:
            content = "Error: tool arguments were not a valid JSON object. Call the tool again with valid JSON."
            run.tool_errors += 1
        else:
            run.calls.append(call)
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            *_, results, _ = executor.query("", runtime, env, [message])
            result = results[-1]
            if result["error"]:
                run.tool_errors += 1
            content = result["error"] or result["content"][0]["content"]
        run.messages.append({"role": "tool", "tool_call_id": call_id, "content": content})
