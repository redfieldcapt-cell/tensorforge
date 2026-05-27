"""CLI: Detect GPUs."""

import click, json as jm
from rich.console import Console
from rich.table import Table

console = Console()

@click.command("detect")
@click.option("--json", "as_json", is_flag=True)
def detect_cmd(as_json):
    """Detect available GPUs."""
    from tensorforge.core.device import detect_gpus
    gpus = detect_gpus()
    if not gpus:
        console.print("[red]No GPU detected.[/red]")
        return
    if as_json:
        click.echo(jm.dumps([g.to_dict() for g in gpus], indent=2))
        return
    for g in gpus:
        t = Table(title=f"GPU {g.index}: {g.name}")
        t.add_column("Property", style="cyan")
        t.add_column("Value", style="green")
        t.add_row("VRAM", f"{g.vram_total_gb:.1f} GB")
        t.add_row("Used", f"{g.vram_used_mb} MB ({g.vram_usage_pct:.1f}%)")
        t.add_row("CUs", str(g.compute_units))
        t.add_row("Clock", f"{g.clock_mhz} MHz")
        console.print(t)
