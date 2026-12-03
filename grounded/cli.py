import argparse
import os
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

from grounded.checker import Judge, bundled_fake_judge, check
from grounded.render import render


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grounded",
        description="Check whether claims in an AI answer are grounded in a policy document.",
    )
    parser.add_argument(
        "--doc",
        required=True,
        type=Path,
        help="Path to the reference policy document (.md or .txt).",
    )
    parser.add_argument(
        "--answer",
        required=True,
        type=Path,
        help="Path to the AI answer file (.txt or .md).",
    )
    parser.add_argument(
        "--format",
        dest="fmt",
        choices=["pretty", "table", "text", "json"],
        default="pretty",
        help="Output format (default: pretty).",
    )
    parser.add_argument(
        "--judge",
        nargs="?",
        choices=["gemini", "fake"],
        const="gemini",
        default="gemini",
        help="Judge backend: gemini (live API, default) or fake (offline demo/tests).",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output.",
    )
    return parser


def _ensure_api_key() -> bool:
    if os.environ.get("GOOGLE_API_KEY"):
        return True
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        os.environ["GOOGLE_API_KEY"] = gemini_key
        return True
    return False


def main(
    argv: list[str] | None = None,
    console: Console | None = None,
    err_console: Console | None = None,
) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    out = console or Console(no_color=args.no_color)
    err = err_console or Console(stderr=True, no_color=args.no_color)

    if not args.doc.is_file():
        err.print(f"[red]Error: Document file not found: {args.doc}[/red]")
        return 2
    if not args.answer.is_file():
        err.print(f"[red]Error: Answer file not found: {args.answer}[/red]")
        return 2

    judge: Judge
    if args.judge == "fake":
        judge = bundled_fake_judge()
    else:
        load_dotenv()
        if not _ensure_api_key():
            err.print(
                "[red]Error: GOOGLE_API_KEY (or GEMINI_API_KEY) must be set when using --judge gemini.[/red]"
            )
            return 2
        from grounded.judge import LangChainJudge

        judge = LangChainJudge()

    document = args.doc.read_text(encoding="utf-8")
    answer = args.answer.read_text(encoding="utf-8")

    if args.fmt in ("pretty", "table", "json"):
        with err.status("Extracting claims…") as status:
            verdicts = check(
                document,
                answer,
                judge=judge,
                on_status=status.update,
            )
    else:
        verdicts = check(document, answer, judge=judge)

    render(verdicts, args.fmt, out)

    if all(v.verdict == "supported" for v in verdicts):
        return 0
    return 1
