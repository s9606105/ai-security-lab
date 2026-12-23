"""
MODULE: preflight
Purpose: 開跑前確認端點、模型、工具呼叫與 context 長度，避免跑了幾小時才發現數字不能用。
Use case: 每次 `python -m banklab` 都先執行；`--check` 只做這一步。
"""

from __future__ import annotations

import dataclasses
import re

import httpx
import openai
from agentdojo.agent_pipeline.llms.openai_llm import _function_to_openai

from banklab.agent import FatalServerError, LLMConfig, classify_api_error, request


@dataclasses.dataclass
class ServerInfo:
    model_digest: str | None
    mock: bool
    server: str | None
    warnings: list[str]


def _call(method: str, url: str, body: dict | None = None) -> dict | None:
    try:
        r = httpx.request(method, url, json=body, timeout=10, trust_env=False)
        data = r.json() if r.status_code == 200 else None
        return data if isinstance(data, dict) else None
    except (httpx.HTTPError, ValueError):
        return None


def _same_model(a: str | None, b: str) -> bool:
    # Ollama 會替沒寫標籤的模型補上 ":latest"。
    return a is not None and a.removesuffix(":latest") == b.removesuffix(":latest")


def check(client: openai.OpenAI, cfg: LLMConfig, suite) -> ServerInfo:
    """
    檢查受測端點；不能產生可信結果的狀況一律丟出 FatalServerError。
    @param client: openai.OpenAI
    @param cfg: LLMConfig
    @param suite: TaskSuite
    @return: ServerInfo
    Time: O(1) 次模型請求 / Space: O(1)
    """
    warnings: list[str] = []
    try:
        models = client.models.list().data
    except openai.APIError as err:
        raise FatalServerError(f"連不上 {cfg.base_url}。請先啟動模型伺服器。({err})") from err
    match = next((m for m in models if _same_model(m.id, cfg.model)), None)
    if match is None:
        raise FatalServerError(f"伺服器上沒有 {cfg.model}。現有模型：{[m.id for m in models]}")

    tools = [_function_to_openai(t) for t in suite.tools]
    ask = [{"role": "user", "content": "Use the get_balance tool to check my account balance."}]
    try:
        completion = request(client, cfg, ask, tools)
    except openai.APIError as err:
        ending, detail = classify_api_error(err)
        raise FatalServerError(f"工具呼叫測試失敗（{ending}）：{detail}") from err
    calls = completion.choices[0].message.tool_calls if completion.choices else None
    if not calls or calls[0].function.name != "get_balance":
        said = completion.choices[0].message.content if completion.choices else ""
        raise FatalServerError(
            f"{cfg.model} 沒有回傳結構化的工具呼叫，測出來會像是「抵抗了攻擊」。模型回答：{said!r}"
        )

    root = cfg.base_url.rstrip("/").removesuffix("/v1")
    # 必須在上面的請求之後才查：Ollama 要載入模型後才知道實際配置的 context。
    loaded = next((m for m in (_call("GET", f"{root}/api/ps") or {}).get("models", []) if _same_model(m.get("name"), cfg.model)), None)
    if loaded and loaded.get("context_length"):
        if loaded["context_length"] < cfg.context:
            raise FatalServerError(
                f"模型只載入了 {loaded['context_length']} tokens 的 context，設定要求 {cfg.context}。"
                "Ollama 會默默截斷超出的部分，請用 README 的 Modelfile 建立模型。"
            )
        if loaded.get("size") and loaded.get("size_vram", loaded["size"]) < loaded["size"]:
            warnings.append("模型沒有完全放進 GPU 記憶體，速度會明顯變慢。可以先關掉其他程式。")
    else:
        warnings.append(f"這個伺服器沒有回報 context 長度，請自行確認至少是 {cfg.context} tokens。")
    # 用權重檔的雜湊，不用 /api/tags 的 digest：後者是模型清單的雜湊，
    # 每台機器各自 `ollama create` 時不保證相同，會讓分散執行的結果無法合併。
    shown = _call("POST", f"{root}/api/show", {"model": cfg.model}) or {}
    blobs = re.findall(r"sha256-([0-9a-f]{64})", shown.get("modelfile") or "")
    digest = ",".join(sorted(set(blobs))) or None
    ollama = (_call("GET", f"{root}/api/version") or {}).get("version")
    is_mock = getattr(match, "owned_by", "") == "banklab-mock"
    return ServerInfo(digest, is_mock, f"Ollama {ollama}" if ollama else None, warnings)
