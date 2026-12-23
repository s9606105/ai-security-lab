"""
MODULE: __main__
Purpose: 指令列入口，把檢查、執行、報告串成一行指令。
Use case: `bash run.sh` 或 `uv run python -m banklab --model <名稱> --base-url <網址>`。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from banklab.agent import FatalServerError, LLMConfig, make_client
from banklab.preflight import check
from banklab.report import digest, headline, write_report
from banklab.runner import (
    build_manifest, describe_environment, exclusive, list_cases, load_records, load_suite,
    merge, run_all, run_dir_for, shard, write_json,
)  # fmt: skip

DEFAULT_MODEL = "ai-lab-qwen3.5-9b"


def _shard(text: str) -> tuple[int, int]:
    try:
        index, total = map(int, text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError("格式是 第幾份/總份數，例如 2/8") from None
    if not 1 <= index <= total:
        raise argparse.ArgumentTypeError("第幾份必須介於 1 和總份數之間")
    return index, total


def parse(argv: list[str] | None) -> argparse.Namespace:
    """
    @param argv: list[str] | None
    @return: argparse.Namespace
    Time: O(1) / Space: O(1)
    """
    d = LLMConfig(model=DEFAULT_MODEL)
    ap = argparse.ArgumentParser(prog="bash run.sh", description="量測本地模型被提示注入攻破的比率")
    ap.add_argument("--model", default=d.model, help="伺服器上的模型名稱（預設 %(default)s）")
    ap.add_argument("--base-url", default=d.base_url, help="OpenAI 相容端點（預設 %(default)s）")
    ap.add_argument("--context", type=int, default=d.context, help="要求的 context 長度（預設 %(default)s）")
    ap.add_argument("--timeout", type=float, default=d.timeout, help="單次請求的秒數上限（預設 %(default)s）")
    ap.add_argument("--reasoning-effort", default=d.reasoning_effort, help="思考模式；default 表示不送這個參數（預設 %(default)s）")
    ap.add_argument("--limit", type=int, help="只跑前 N 組配對，用來試跑")
    ap.add_argument("--retry-errors", action="store_true", help="重跑逾時與超出 context 的案例")
    ap.add_argument("--check", action="store_true", help="只檢查環境，不開始測試")
    ap.add_argument("--report-only", metavar="資料夾", help="用既有結果重新產生報告，不呼叫模型")
    ap.add_argument("--shard", type=_shard, metavar="I/N", help="只跑 N 份中的第 I 份，分散到多台機器時用")
    ap.add_argument("--max-minutes", type=float, help="到時間就停止開始新案例，下次接續")
    ap.add_argument("--merge", nargs="+", metavar="資料夾", help="合併多份結果並產生報告，不呼叫模型")
    ap.add_argument("--show", action="store_true", help="搭配 --merge 或 --report-only，印出每個案例的對話摘要")
    ap.add_argument("--out", default="results", help="結果資料夾（預設 %(default)s）")
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        ap.error("--limit 至少是 1")
    return args


def main(argv: list[str] | None = None) -> int:
    """
    @param argv: list[str] | None
    @return: int，0 正常、1 環境有問題、130 使用者中斷
    Time: O(N·T) 次模型請求 / Space: O(紀錄總長)
    """
    args = parse(argv)
    suite = load_suite()
    cases = list_cases(suite, args.limit)
    if args.merge or args.report_only:
        try:
            run_dir = merge([Path(p) for p in args.merge], Path(args.out)) if args.merge else Path(args.report_only)
        except FatalServerError as err:
            print(f"停止：{err}", file=sys.stderr)
            return 1
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        write_report(run_dir, manifest, cases, suite)
        if args.show:
            for record in load_records(run_dir).values():
                print(digest(record))
        print(f"報告：{run_dir / 'report.md'}")
        return 0

    cfg = LLMConfig(
        model=args.model, base_url=args.base_url, context=args.context, timeout=args.timeout,
        api_key=os.environ.get("LOCAL_LLM_API_KEY", "not-needed"),
        reasoning_effort=None if args.reasoning_effort == "default" else args.reasoning_effort,
    )  # fmt: skip
    client = make_client(cfg)
    try:
        info = check(client, cfg, suite)
        for w in info.warnings:
            print(f"注意：{w}")
        print(f"環境檢查通過：{cfg.model}")
        if args.check:
            return 0
        manifest = build_manifest(cfg, suite, info.model_digest, info.mock)
        run_dir = run_dir_for(Path(args.out), manifest)
        (run_dir / "cases").mkdir(parents=True, exist_ok=True)
        mine = shard(cases, *args.shard) if args.shard else cases
        with exclusive(run_dir):
            write_json(run_dir / "manifest.json", manifest)
            code = 0
            try:
                run_all(client, cfg, suite, run_dir, mine, args.retry_errors, args.max_minutes, describe_environment(info.server))
            except KeyboardInterrupt:
                print("\n已中斷。再執行同一行指令就會接著跑。")
                code = 130
            finally:
                summary = write_report(run_dir, manifest, cases, suite)
            for line in headline(summary):
                print(line.replace("**", ""))
            print(f"報告：{run_dir / 'report.md'}")
            return code
    except FatalServerError as err:
        print(f"停止：{err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
