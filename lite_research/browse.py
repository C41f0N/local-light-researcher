"""Read a fetched source: header, the sentences used, then the full page.

The pager is `less` (or `$PAGER`) when the terminal supports it, so long pages
get scrolling and `/` search. Piping degrades to plain output.
"""
from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import textwrap
import webbrowser

from .compress import Source

_RULE_CHAR = "─"
_INDENT = "    "


def render(source: Source, width: int = 88) -> str:
    """Build the readable view of one source."""
    lines = [
        f"[{source.n}] {source.title}",
        f"{_INDENT}{source.url}",
        _RULE_CHAR * min(width, 72),
    ]

    if source.used:
        count = len(source.used)
        noun = "sentence" if count == 1 else "sentences"
        lines.append(f"Used as evidence ({count} {noun}):")
        for sentence in source.used:
            wrapped = textwrap.wrap(sentence, width - len(_INDENT) - 2) or [sentence]
            lines.append(f"  • {wrapped[0]}")
            lines.extend(f"{_INDENT}  {part}" for part in wrapped[1:])
        lines.append("")

    lines.append("Full page text:")
    lines.append("")
    body = " ".join(source.text.split())
    if not body:
        body = "(this page's text was not kept)"
    lines.extend(textwrap.wrap(body, width) or [body])
    return "\n".join(lines) + "\n"


def _pager_command() -> list[str] | None:
    configured = os.environ.get("PAGER", "").strip()
    if configured:
        try:
            return shlex.split(configured)
        except ValueError:
            pass
    if shutil.which("less"):
        # -R keeps colours, -F exits if it fits one screen, -X leaves the text
        # in the scrollback after quitting.
        return ["less", "-R", "-F", "-X"]
    return None


def read(source: Source) -> None:
    """Show one source, handing the terminal to the pager when possible."""
    columns = shutil.get_terminal_size((88, 24)).columns
    text = render(source, width=max(40, min(columns - 2, 100)))
    command = _pager_command() if sys.stdout.isatty() else None
    if not command:
        print(text, end="")
        return
    try:
        subprocess.run(command, input=text, text=True, check=False)
    except (OSError, KeyboardInterrupt):
        print(text, end="")


def open_in_browser(source: Source) -> bool:
    try:
        return webbrowser.open(source.url)
    except Exception:
        return False
