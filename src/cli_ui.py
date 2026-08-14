"""Terminal presentation helpers for the optional interactive experience.

The assessment's retrieval and generation logic stays in ``pipeline.py``.
This module only makes the CLI easier to scan without changing that behavior.

The interaction design is inspired by public terminal conventions from Claude
Code and Gemini CLI: an agent-owned working indicator, a concise answer view,
and commands for progressively disclosing details. It is an original Rich
implementation, not copied from either project.

References:
https://code.claude.com/docs/en/terminal-config
https://github.com/google-gemini/gemini-cli/blob/main/docs/reference/configuration.md
"""

from contextlib import contextmanager
from collections.abc import Iterator

from rich import box
from rich.console import Console, Group
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text


class GestureChatUI:
    """Render the interactive CLI with a compact, agent-style conversation layout."""

    def __init__(self) -> None:
        self.console = Console()

    def welcome(self) -> None:
        # Keep the initial screen short. The commands are there for discovery,
        # but the first thing a client should see is what they can ask about.
        content = Text.assemble(
            ("Gesture", "bold bright_magenta"),
            ("  /  Knowledge assistant\n", "bold white"),
            ("Ask about services, pricing, and process.\n", "white"),
            ("/sources", "bold bright_cyan"),
            (" view citations   ", "dim"),
            ("/help", "bold bright_cyan"),
            (" commands   ", "dim"),
            ("/quit", "bold bright_cyan"),
            (" exit", "dim"),
        )
        self.console.print(
            Panel.fit(content, border_style="bright_magenta", box=box.ROUNDED, padding=(1, 2))
        )

    def ready(self) -> None:
        self.console.print("[dim]Ready when you are.[/]")

    def prompt(self) -> str:
        return self.console.input("\n[bold bright_cyan]You[/] [dim]›[/] ").strip()

    @contextmanager
    def thinking(self) -> Iterator[None]:
        # Rich replaces this line in place while the local model works. The
        # label makes it clear that Gesture, not the client, is doing the work.
        with self.console.status(
            "[bold bright_magenta]Gesture[/] [dim]is thinking…[/]",
            spinner="dots",
        ):
            yield

    def answer(self, text: str, source_count: int) -> None:
        # Answers stay in their own panel so citations do not compete with the
        # response. A client can inspect the supporting chunks when needed.
        self.console.print()
        self.console.print(
            Panel(
                Markdown(text),
                title="[bold bright_magenta]Gesture[/]",
                title_align="left",
                border_style="bright_magenta",
                box=box.ROUNDED,
                padding=(0, 1),
            )
        )
        self.console.print(
            f"[dim]Sources · {source_count} retrieved · [/][bold bright_cyan]/sources[/][dim] to view[/]"
        )

    def sources(self, sources: list[str]) -> None:
        if not sources:
            self.console.print("[dim]No sources are available yet.[/]")
            return

        # This view deliberately shows the full chunks. The normal chat view
        # only shows a source count to keep a long retrieval result out of the way.
        table = Table.grid(padding=(0, 1))
        table.add_column(style="bold bright_cyan", no_wrap=True)
        table.add_column(style="white")
        for index, source in enumerate(sources, start=1):
            table.add_row(f"{index}.", source)

        self.console.print()
        self.console.print(
            Panel(
                Group(table),
                title="[bold bright_cyan]Retrieved sources[/]",
                subtitle="[dim]/back returns to chat[/]",
                border_style="bright_cyan",
                box=box.ROUNDED,
                padding=(1, 1),
            )
        )

    def help(self) -> None:
        # Slash commands make the extra controls easy to recognize as commands
        # instead of questions that should be sent to the knowledge base.
        self.console.print(
            Panel.fit(
                "[bold bright_cyan]/sources[/]  Show the citations for the latest answer\n"
                "[bold bright_cyan]/help[/]     Show this command list\n"
                "[bold bright_cyan]/quit[/]     End the session",
                title="[bold]Commands[/]",
                border_style="dim",
                box=box.ROUNDED,
            )
        )

    def goodbye(self) -> None:
        self.console.print("\n[dim]Session ended.[/]")
