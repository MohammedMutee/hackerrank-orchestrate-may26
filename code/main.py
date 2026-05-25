"""
main.py — Sentinel Agent Entry Point

Terminal-based multi-domain support triage system with live Rich dashboard.

Usage:
    python main.py                                    # process support_tickets.csv → output.csv
    python main.py --input path/to/input.csv          # custom input
    python main.py --output path/to/output.csv        # custom output
    python main.py --validate                         # run on sample tickets + compare expected
    python main.py --ticket "My issue text" Claude    # process single ticket interactively
"""
import sys
import os
import csv
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta

# Add code/ to path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")

from rich.console import Console
from rich.live import Live
from rich.layout import Layout
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, TimeElapsedColumn, TaskProgressColumn
from rich.text import Text
from rich.rule import Rule
from rich.align import Align
from rich import box
from rich.columns import Columns
from rich.padding import Padding

from config import SUPPORT_DIR, STATUS_ESCALATED, STATUS_REPLIED
from models import TicketInput, AgentOutput
from agent import TriageAgent
import logger

# ── Constants ──────────────────────────────────────────────────────────────
IST         = timezone(timedelta(hours=5, minutes=30))
DEADLINE    = datetime(2026, 5, 2, 11, 0, 0, tzinfo=IST)
INPUT_CSV   = SUPPORT_DIR / "support_tickets.csv"
OUTPUT_CSV  = SUPPORT_DIR / "output.csv"
SAMPLE_CSV  = SUPPORT_DIR / "sample_support_tickets.csv"

console = Console()


# ── Time helpers ───────────────────────────────────────────────────────────

def _time_remaining() -> str:
    now   = datetime.now(IST)
    delta = DEADLINE - now
    if delta.total_seconds() <= 0:
        return "[bold red]PAST DEADLINE[/bold red]"
    h, rem = divmod(int(delta.total_seconds()), 3600)
    m      = rem // 60
    d, h   = divmod(h, 24)
    if d > 0:
        return f"[bold yellow]{d}d {h}h {m}m[/bold yellow]"
    if h < 2:
        return f"[bold red]{h}h {m}m[/bold red]"
    return f"[bold cyan]{h}h {m}m[/bold cyan]"


# ── CSV I/O ────────────────────────────────────────────────────────────────

def load_tickets(path: Path) -> list[TicketInput]:
    tickets = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            tickets.append(TicketInput(
                row_id  = i + 1,
                issue   = row.get("Issue", row.get("issue", "")).strip(),
                subject = row.get("Subject", row.get("subject", "")).strip(),
                company = row.get("Company", row.get("company", "")).strip(),
            ))
    return tickets


def write_output(outputs: list[AgentOutput], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "status", "product_area", "response", "justification", "request_type"
        ])
        writer.writeheader()
        for out in outputs:
            writer.writerow({
                "status":        out.status,
                "product_area":  out.product_area,
                "response":      out.response,
                "justification": out.justification,
                "request_type":  out.request_type,
            })


# ── Rich UI Components ─────────────────────────────────────────────────────

def make_header() -> Panel:
    time_left = _time_remaining()
    now_str   = datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    grid = Table.grid(expand=True)
    grid.add_column(justify="left")
    grid.add_column(justify="center")
    grid.add_column(justify="right")
    grid.add_row(
        "[bold cyan]🛡  SENTINEL[/bold cyan] [dim]v1.0[/dim]",
        "[dim]Multi-Domain Support Triage Agent[/dim]",
        f"⏱  {time_left} remaining",
    )
    grid.add_row(
        "[dim]HackerRank · Claude · Visa[/dim]",
        "",
        f"[dim]{now_str}[/dim]",
    )
    return Panel(grid, border_style="bold cyan", padding=(0, 1))


def make_tickets_table(tickets: list[TicketInput], current_idx: int) -> Table:
    t = Table(
        title="📋 Ticket Queue",
        box=box.SIMPLE_HEAVY,
        border_style="dim",
        header_style="bold magenta",
        show_lines=False,
        expand=True,
    )
    t.add_column("#", width=4, justify="right")
    t.add_column("Company", width=12)
    t.add_column("Issue Preview", ratio=1)
    t.add_column("Status", width=12, justify="center")

    for i, tk in enumerate(tickets):
        prefix = tk.company or "?"
        preview = tk.issue.replace("\n", " ")[:55]
        if len(tk.issue) > 55:
            preview += "…"

        if i < current_idx:
            row_style = "dim green"
            status_txt = Text("✓ done", style="green")
        elif i == current_idx:
            row_style = "bold white on blue"
            status_txt = Text("▶ active", style="bold yellow")
        else:
            row_style = "dim"
            status_txt = Text("⋯ waiting", style="dim")

        t.add_row(str(i + 1), prefix, preview, status_txt, style=row_style)

    return t


def make_thought_panel(messages: list[tuple[str, str]]) -> Panel:
    """Agent thought process panel showing live state transitions."""
    text = Text()
    icons = {
        "triage":   ("🔍", "cyan"),
        "retrieve": ("📚", "yellow"),
        "draft":    ("✍️ ", "blue"),
        "audit":    ("🛡 ", "magenta"),
        "done":     ("✅", "green"),
        "error":    ("❌", "red"),
        "info":     ("ℹ️ ", "dim"),
    }
    for state, msg in messages[-20:]:   # Last 20 messages
        icon, color = icons.get(state, ("•", "white"))
        text.append(f" {icon}  ", style=color)
        text.append(f"[{state.upper()}] ", style=f"bold {color}")
        text.append(f"{msg}\n", style="white")

    return Panel(
        text if text else Text("Waiting…", style="dim"),
        title="[bold]🧠 Agent Thought Process[/bold]",
        border_style="blue",
        padding=(0, 1),
    )


def make_results_table(outputs: list[AgentOutput]) -> Table:
    t = Table(
        title="📊 Results",
        box=box.MINIMAL_DOUBLE_HEAD,
        border_style="dim",
        header_style="bold cyan",
        show_lines=True,
        expand=True,
    )
    t.add_column("#",           width=4,  justify="right")
    t.add_column("Domain",      width=12)
    t.add_column("Product Area",width=20)
    t.add_column("Request Type",width=16)
    t.add_column("Status",      width=12, justify="center")
    t.add_column("Audit",       width=10, justify="center")

    STATUS_STYLE = {STATUS_REPLIED: "green", STATUS_ESCALATED: "yellow"}
    AUDIT_STYLE  = {"clean": "green", "rewrite": "yellow", "escalate": "red"}

    for out in outputs:
        status_style = STATUS_STYLE.get(out.status, "white")
        audit_v      = out.audit_result.verdict if out.audit_result else "—"
        audit_style  = AUDIT_STYLE.get(audit_v, "dim")
        t.add_row(
            str(out.row_id),
            out.domain or "—",
            out.product_area,
            out.request_type,
            Text(out.status.upper(), style=f"bold {status_style}"),
            Text(audit_v, style=audit_style),
        )
    return t


def make_stats_panel(outputs: list[AgentOutput], total: int) -> Panel:
    n_replied   = sum(1 for o in outputs if o.status == STATUS_REPLIED)
    n_escalated = sum(1 for o in outputs if o.status == STATUS_ESCALATED)
    n_done      = len(outputs)
    avg_ms      = int(sum(o.processing_ms for o in outputs) / n_done) if n_done else 0

    grid = Table.grid(expand=True)
    grid.add_column(justify="center")
    grid.add_column(justify="center")
    grid.add_column(justify="center")
    grid.add_column(justify="center")
    grid.add_row(
        f"[bold green]{n_replied}[/bold green]\n[dim]Replied[/dim]",
        f"[bold yellow]{n_escalated}[/bold yellow]\n[dim]Escalated[/dim]",
        f"[bold cyan]{n_done}/{total}[/bold cyan]\n[dim]Processed[/dim]",
        f"[bold]{avg_ms}ms[/bold]\n[dim]Avg latency[/dim]",
    )
    return Panel(grid, title="[bold]📈 Live Stats[/bold]", border_style="cyan")


# ── Core processing ────────────────────────────────────────────────────────

def process_batch(
    tickets: list[TicketInput],
    agent:   TriageAgent,
    output_path: Path,
) -> list[AgentOutput]:
    """Process all tickets with live Rich dashboard."""
    outputs:   list[AgentOutput]        = []
    thoughts:  list[tuple[str, str]]    = []
    current    = 0

    layout = Layout()
    layout.split_column(
        Layout(name="header",  size=4),
        Layout(name="body"),
        Layout(name="footer",  size=6),
    )
    layout["body"].split_row(
        Layout(name="tickets", ratio=2),
        Layout(name="thoughts", ratio=3),
    )

    def _update_layout():
        layout["header"].update(make_header())
        layout["tickets"].update(make_tickets_table(tickets, current))
        layout["thoughts"].update(make_thought_panel(thoughts))
        layout["footer"].update(make_stats_panel(outputs, len(tickets)))

    def _on_state(state: str, msg: str):
        thoughts.append((state, msg))

    with Live(layout, console=console, refresh_per_second=4, screen=True):
        _update_layout()

        for idx, ticket in enumerate(tickets):
            if idx > 0:
                time.sleep(5)  # Rate limiting safety
            current = idx
            thoughts.clear()
            _on_state("info", f"Processing ticket #{ticket.row_id} — {ticket.company or 'Unknown'}")
            _update_layout()

            try:
                output = agent.process_ticket(
                    ticket,
                    status_cb=lambda s, m: (_on_state(s, m), _update_layout()),
                )
                outputs.append(output)
            except Exception as e:
                thoughts.append(("error", str(e)))
                # Fallback escalated output
                outputs.append(AgentOutput(
                    row_id       = ticket.row_id,
                    status       = STATUS_ESCALATED,
                    product_area = "general",
                    response     = "An internal error occurred. This ticket has been escalated for manual review.",
                    justification= f"Processing error: {str(e)[:100]}",
                    request_type = "product_issue",
                ))

            # Write output incrementally (so partial runs are useful)
            write_output(outputs, output_path)
            _update_layout()
            time.sleep(0.1)

        current = len(tickets)
        _update_layout()
        time.sleep(1)

    return outputs


# ── Validation mode ────────────────────────────────────────────────────────

def run_validation(agent: TriageAgent):
    """Run against sample tickets and compare to expected outputs."""
    console.print(Rule("[bold yellow]VALIDATION MODE[/bold yellow]"))
    tickets = load_tickets(SAMPLE_CSV)

    console.print(f"  Running on {len(tickets)} sample tickets with known expected outputs…\n")

    # Load expected outputs
    expected = {}
    with open(SAMPLE_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            expected[i+1] = {
                "status":       row.get("Status", "").strip().lower(),
                "request_type": row.get("Request Type", "").strip().lower(),
                "product_area": row.get("Product Area", "").strip().lower(),
            }

    outputs = process_batch(tickets, agent, SUPPORT_DIR / "validation_output.csv")

    # Score
    console.print(Rule("[bold green]VALIDATION RESULTS[/bold green]"))
    results_table = Table(
        box=box.SIMPLE_HEAVY,
        header_style="bold cyan",
        show_lines=True,
    )
    results_table.add_column("#",        width=4,  justify="right")
    results_table.add_column("Status",   width=12)
    results_table.add_column("R-Type",   width=16)
    results_table.add_column("Prod Area",width=20)
    results_table.add_column("Match",    width=8,  justify="center")

    correct = 0
    total   = 0
    for out in outputs:
        exp = expected.get(out.row_id, {})
        if not exp:
            continue
        status_ok = out.status == exp.get("status", "")
        rtype_ok  = out.request_type == exp.get("request_type", "")
        match_all = status_ok and rtype_ok
        if match_all:
            correct += 1
        total += 1
        match_text = Text("✓", style="bold green") if match_all else Text("✗", style="bold red")
        exp_status = exp.get("status", "?")
        results_table.add_row(
            str(out.row_id),
            f"{out.status} [dim]({exp_status})[/dim]",
            out.request_type,
            out.product_area,
            match_text,
        )

    console.print(results_table)
    pct = (correct / total * 100) if total else 0
    console.print(f"\n  Accuracy: [bold cyan]{correct}/{total}[/bold cyan] ([bold]{pct:.0f}%[/bold])\n")


# ── Interactive single ticket ──────────────────────────────────────────────

def run_interactive(agent: TriageAgent, issue: str, company: str = ""):
    """Process a single ticket in interactive mode."""
    console.print(Rule("[bold cyan]INTERACTIVE MODE[/bold cyan]"))
    ticket = TicketInput(row_id=0, issue=issue, subject="", company=company)

    thoughts: list[tuple[str, str]] = []

    def _cb(state: str, msg: str):
        icon = {"triage":"🔍","retrieve":"📚","draft":"✍️ ","audit":"🛡 ","done":"✅"}.get(state,"•")
        console.print(f"  {icon} [bold]{state.upper()}[/bold]: {msg}")
        thoughts.append((state, msg))

    output = agent.process_ticket(ticket, status_cb=_cb)

    console.print()
    console.print(Panel(
        f"[bold]Status:[/bold]       {output.status.upper()}\n"
        f"[bold]Product Area:[/bold] {output.product_area}\n"
        f"[bold]Request Type:[/bold] {output.request_type}\n\n"
        f"[bold]Response:[/bold]\n{output.response}\n\n"
        f"[bold]Justification:[/bold]\n{output.justification}",
        title="[bold cyan]RESULT[/bold cyan]",
        border_style="cyan",
    ))


# ── Entry point ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Sentinel — Multi-Domain Support Triage Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                                  # process support_tickets.csv
  python main.py --validate                       # validate against sample tickets
  python main.py --ticket "I lost my Visa card"   # single ticket interactive
        """,
    )
    parser.add_argument("--input",   type=Path, default=INPUT_CSV, help="Input CSV path")
    parser.add_argument("--output",  type=Path, default=OUTPUT_CSV, help="Output CSV path")
    parser.add_argument("--validate", action="store_true", help="Validate against sample tickets")
    parser.add_argument("--ticket",  type=str, help="Process a single ticket text interactively")
    parser.add_argument("--company", type=str, default="", help="Company for --ticket mode")
    args = parser.parse_args()

    # ── Splash screen ──────────────────────────────────────────────────
    console.print()
    console.print(Panel.fit(
        "[bold cyan]🛡  SENTINEL[/bold cyan]  [dim]v1.0[/dim]\n"
        "[dim]Enterprise Multi-Domain Support Triage Agent[/dim]\n"
        "[dim]HackerRank · Claude · Visa[/dim]\n\n"
        f"  Challenge deadline: [bold]May 2, 2026 11:00 AM IST[/bold]\n"
        f"  Time remaining:     {_time_remaining()}",
        border_style="bold cyan",
        padding=(1, 4),
    ))
    console.print()

    # ── Log session ────────────────────────────────────────────────────
    logger.log_session_start()
    logger.log_turn(
        title          = "Sentinel session started",
        user_prompt    = f"Batch processing: {args.input}",
        agent_summary  = "Loading indexes and starting ticket processing pipeline.",
        actions        = ["load corpus indexes", "init Gemini model", "process CSV"],
    )

    # ── Init agent ─────────────────────────────────────────────────────
    agent = TriageAgent()
    with console.status("[bold cyan]Loading Sentinel (indexes + models)…[/bold cyan]"):
        agent.load()
    console.print("  [green]✓[/green] Corpus indexes loaded")
    console.print("  [green]✓[/green] Gemini 1.5 Flash ready")
    console.print()

    # ── Run mode ───────────────────────────────────────────────────────
    if args.ticket:
        run_interactive(agent, args.ticket, args.company)

    elif args.validate:
        run_validation(agent)

    else:
        # Batch mode
        if not args.input.exists():
            console.print(f"[bold red]Input file not found:[/bold red] {args.input}")
            sys.exit(1)

        tickets = load_tickets(args.input)
        console.print(f"  Loaded [bold]{len(tickets)}[/bold] tickets from [cyan]{args.input.name}[/cyan]")
        console.print(f"  Output will be written to [cyan]{args.output}[/cyan]")
        console.print()

        t_start = time.time()
        outputs = process_batch(tickets, agent, args.output)
        elapsed = time.time() - t_start

        # ── Final summary ──────────────────────────────────────────────
        n_replied   = sum(1 for o in outputs if o.status == STATUS_REPLIED)
        n_escalated = sum(1 for o in outputs if o.status == STATUS_ESCALATED)

        console.print()
        console.print(Panel(
            f"  [bold green]✅ Processing Complete![/bold green]\n\n"
            f"  Tickets processed: [bold]{len(outputs)}[/bold]\n"
            f"  Replied:           [bold green]{n_replied}[/bold green]\n"
            f"  Escalated:         [bold yellow]{n_escalated}[/bold yellow]\n"
            f"  Total time:        [bold]{elapsed:.1f}s[/bold]\n"
            f"  Output written to: [cyan]{args.output}[/cyan]\n"
            f"  Log file:          [cyan]{logger.LOG_FILE}[/cyan]",
            border_style="green",
            padding=(0, 2),
        ))

        logger.log_turn(
            title         = "Batch processing complete",
            user_prompt   = f"Processed {len(tickets)} tickets",
            agent_summary = f"Completed in {elapsed:.1f}s. Replied: {n_replied}, Escalated: {n_escalated}. Output written to {args.output}.",
            actions       = [f"write {args.output}", f"append {logger.LOG_FILE}"],
        )


if __name__ == "__main__":
    main()
