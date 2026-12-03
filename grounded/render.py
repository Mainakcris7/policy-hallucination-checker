import json

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from grounded.models import ClaimVerdict, RagStatus, Verdict

# Single source of truth for verdict styling: verdict -> (color, icon, label)
VERDICT_STYLES: dict[Verdict, tuple[str, str, str]] = {
    "supported": ("green", "✔", "SUPPORTED"),
    "partially_supported": ("yellow", "◐", "PARTIALLY SUPPORTED"),
    "not_supported": ("red", "✘", "NOT SUPPORTED"),
}

RAG_STYLES: dict[RagStatus, tuple[str, str]] = {
    "green": ("green", "GREEN"),
    "amber": ("yellow", "AMBER"),
    "red": ("red", "RED"),
}


def summarize(verdicts: list[ClaimVerdict]) -> dict[str, int]:
    counts = {
        "supported": 0,
        "partially_supported": 0,
        "not_supported": 0,
    }
    for item in verdicts:
        counts[item.verdict] += 1
    return counts


def summarize_rag(verdicts: list[ClaimVerdict]) -> dict[str, int]:
    counts = {"green": 0, "amber": 0, "red": 0}
    for item in verdicts:
        counts[item.rag] += 1
    return counts


def _summary_line(verdicts: list[ClaimVerdict]) -> str:
    c = summarize(verdicts)
    r = summarize_rag(verdicts)
    return (
        f"{c['supported']} supported · "
        f"{c['partially_supported']} partial · "
        f"{c['not_supported']} not supported"
        f"  |  RAG: {r['green']} green · {r['amber']} amber · {r['red']} red"
    )


def _confidence_bar(confidence: float, width: int = 10) -> str:
    clamped = max(0.0, min(1.0, confidence))
    filled = round(clamped * width)
    return f"{'█' * filled}{'░' * (width - filled)} {clamped:.2f}"


def _format_probs(probabilities: dict[str, float] | None) -> str | None:
    if not probabilities:
        return None
    short_names = {
        "supported": "sup",
        "partially_supported": "part",
        "unsupported": "unsup",
    }
    parts = [
        f"{short_names.get(k, k)}={v:.2f}"
        for k, v in probabilities.items()
    ]
    return " · ".join(parts)


def _render_pretty(verdicts: list[ClaimVerdict], console: Console) -> None:
    if not verdicts:
        console.print("No claims found.")
        console.print(_summary_line(verdicts))
        return

    for item in verdicts:
        color, icon, label = VERDICT_STYLES[item.verdict]
        rag_color, rag_label = RAG_STYLES[item.rag]
        evidence_line = (
            f'Evidence: [italic]"{escape(item.evidence_quote)}"[/italic]'
            if item.evidence_quote
            else "[dim]No supporting evidence found[/dim]"
        )
        lines = [
            f"[bold]{escape(item.claim)}[/bold]",
            evidence_line,
            f"Reason: {escape(item.reason)}",
            f"Confidence: {_confidence_bar(item.confidence)}",
        ]
        probs_str = _format_probs(item.probabilities)
        if probs_str:
            lines.append(f"Probabilities: [dim]{escape(probs_str)}[/dim]")

        console.print(
            Panel(
                "\n".join(lines),
                title=(
                    f"[{color}]{icon} {label}[/{color}] "
                    f"[bold {rag_color}][RAG: {rag_label}][/bold {rag_color}]"
                ),
                title_align="left",
                border_style=rag_color,
            )
        )

    console.print(_summary_line(verdicts))


def _render_table(verdicts: list[ClaimVerdict], console: Console) -> None:
    table = Table(show_lines=True)
    table.add_column("#", justify="right", no_wrap=True)
    table.add_column("RAG", no_wrap=True)
    table.add_column("Verdict", no_wrap=True)
    table.add_column("Confidence", justify="right", no_wrap=True)
    table.add_column("Claim", overflow="fold")
    table.add_column("Evidence", overflow="fold")
    table.add_column("Reason", overflow="fold")

    for idx, item in enumerate(verdicts, start=1):
        color, icon, label = VERDICT_STYLES[item.verdict]
        rag_color, rag_label = RAG_STYLES[item.rag]
        evidence_cell = (
            f'"{escape(item.evidence_quote)}"'
            if item.evidence_quote
            else "[dim]No supporting evidence found[/dim]"
        )
        table.add_row(
            str(idx),
            f"[bold {rag_color}]{rag_label}[/bold {rag_color}]",
            f"[{color}]{icon} {label}[/{color}]",
            f"{item.confidence:.2f}",
            escape(item.claim),
            evidence_cell,
            escape(item.reason),
        )

    console.print(table)
    console.print(_summary_line(verdicts))


def _render_text(verdicts: list[ClaimVerdict], console: Console) -> None:
    lines: list[str] = []
    for item in verdicts:
        _, _, label = VERDICT_STYLES[item.verdict]
        _, rag_label = RAG_STYLES[item.rag]
        lines.append(f"- [{rag_label} | {label} {item.confidence:.2f}] {item.claim}")
        evidence_text = (
            f'"{item.evidence_quote}"' if item.evidence_quote else "none"
        )
        lines.append(f"    evidence: {evidence_text}")
        lines.append(f"    reason: {item.reason}")
        probs_str = _format_probs(item.probabilities)
        if probs_str:
            lines.append(f"    probabilities: {probs_str}")

    lines.append(_summary_line(verdicts))
    # Print via Text with no style so no ANSI escape sequences are emitted.
    console.print(Text("\n".join(lines)), soft_wrap=True)


def _render_json(verdicts: list[ClaimVerdict], console: Console) -> None:
    payload = {
        "verdicts": [item.model_dump() for item in verdicts],
        "summary": summarize(verdicts),
        "rag_summary": summarize_rag(verdicts),
    }
    raw_json = json.dumps(payload, indent=2)

    if console.is_terminal and not console.no_color:
        console.print(Syntax(raw_json, "json", theme="ansi_dark"))
    else:
        console.file.write(raw_json + "\n")
        console.file.flush()


def render(verdicts: list[ClaimVerdict], fmt: str, console: Console) -> None:
    """Render verdicts in one of: pretty, table, text, json."""
    renderers = {
        "pretty": _render_pretty,
        "table": _render_table,
        "text": _render_text,
        "json": _render_json,
    }
    if fmt not in renderers:
        raise ValueError(f"Unsupported format: {fmt}")
    renderers[fmt](verdicts, console)
