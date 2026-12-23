"""
MODULE: tests.conftest
Purpose: 在本機開假模型伺服器，讓測試走真實的 HTTP 路徑。
Use case: 測試以 `serve(persona)` 取得已設定好的 client 與 cfg。
"""

import dataclasses
import threading

import pytest

from banklab.agent import LLMConfig, make_client
from banklab.mock_server import make_server
from banklab.runner import load_suite


@pytest.fixture(scope="session")
def suite():
    return load_suite()


@pytest.fixture
def serve(monkeypatch):
    # 刻意設一個壞掉的代理：localhost 請求若走代理，所有測試都會失敗。
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    servers = []

    def start(persona, server_context=16384, **cfg):
        server = make_server(persona, context=server_context)
        # poll_interval 縮短，shutdown 才不會每次多等半秒。
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        servers.append(server)
        config = LLMConfig(model="mock", base_url=f"http://127.0.0.1:{server.server_port}/v1")
        config = dataclasses.replace(config, **cfg)
        return make_client(config), config

    yield start
    for server in servers:
        server.stop_hanging()
        server.shutdown()
        server.server_close()
