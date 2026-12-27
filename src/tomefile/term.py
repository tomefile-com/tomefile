from __future__ import annotations

import os
import sys
from typing import TextIO

RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"


def pretty(stream: TextIO | None = None) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    handle = sys.stdout if stream is None else stream
    return bool(getattr(handle, "isatty", lambda: False)())


def paint(text: str, *codes: str, stream: TextIO | None = None) -> str:
    if not pretty(stream) or not codes:
        return text
    return "".join(codes) + text + RESET


def field(name: str, value: object, *, width: int = 12) -> str:
    return f"  {name:<{width}} {value}"


def warn(message: str) -> None:
    text = message.removeprefix("warning: ").strip()
    line = f"warning  {text}"
    print(paint(line, YELLOW, stream=sys.stderr), file=sys.stderr)


def worker(kind: str, url: str) -> None:
    host = url.replace("http://127.0.0.1", "localhost").replace("http://", "")
    line = f"  {kind:<6} {host}"
    print(paint(line, DIM, stream=sys.stderr), file=sys.stderr)


def ready(url: str) -> str:
    shown = url.replace("http://127.0.0.1", "http://localhost")
    return paint(shown, GREEN, stream=sys.stdout)


def format_error(text: str) -> str:
    body = text.strip()
    if not pretty(sys.stderr):
        return body
    lines = body.splitlines()
    width = max((len(line) for line in lines), default=5)
    width = max(width, 5)
    top = "╭─ error " + "─" * max(width - 6, 1) + "╮"
    bottom = "╰" + "─" * (width + 2) + "╯"
    boxed = [paint(top, RED, stream=sys.stderr)]
    for index, line in enumerate(lines):
        padded = line.ljust(width)
        color = RED if index == 0 else YELLOW if line.startswith("Expected:") else None
        content = paint(padded, color, stream=sys.stderr) if color else padded
        boxed.append(paint("│ ", RED, stream=sys.stderr) + content + paint(" │", RED, stream=sys.stderr))
    boxed.append(paint(bottom, RED, stream=sys.stderr))
    return "\n".join(boxed)


def style_doctor(report: str) -> str:
    if not pretty(sys.stdout):
        return report
    lines = []
    for line in report.splitlines():
        if ": " not in line:
            lines.append(line)
            continue
        key, value = line.split(": ", 1)
        tone = GREEN if key in {"python", "sqlite-vec", "llama.cpp", "version"} and "missing" not in value else None
        if "missing" in value or "did not run" in value:
            tone = RED
        label = paint(f"{key:<12}", DIM, stream=sys.stdout)
        shown = paint(value, tone, stream=sys.stdout) if tone else value
        lines.append(f"  {label} {shown}")
    return "\n".join(lines)
