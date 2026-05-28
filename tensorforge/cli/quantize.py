"""CLI: Quantize models."""

import click
from rich.console import Console
from rich.table import Table

console = Console()

@click.group("quantize")
def quantize_cmd():
    """Quantize models for deployment."""
    pass

@quantize_cmd.command("recommend")
@click.argument("params_b", type=float)
@click.option("--vram", "-v", required=True, type=float, help="Target VRAM in GB")
def recommend(params_b, vram):
    """Recommend quantization format."""
    from tensorforge.quantization.optimizer import QuantOptimizer
    opt = QuantOptimizer()
    recs = opt.recommend(params_b, vram)
    t = Table(title=f"Recommendations for {params_b}B model on {vram}GB")
    t.add_column("Format"); t.add_column("Bits"); t.add_column("Est VRAM"); t.add_column("Status")
    for r in recs:
        status = "[green]FITS[/green]" if r["fits"] else "[red]OVER[/red]"
        t.add_row(r["name"], str(r["bits"]), f"{r['est_gb']}GB", status)
    console.print(t)

@quantize_cmd.command("apply")
@click.argument("model")
@click.option("--format", "-f", "fmt", default="auto")
@click.option("--output", "-o", default="./quantized")
@click.option("--vram", "-v", type=float, default=24.0)
@click.option("--params", "-p", "params_b", type=float, required=True)
def apply(model, fmt, output, vram, params_b):
    """Apply quantization to a model."""
    from tensorforge.quantization.optimizer import QuantOptimizer
    opt = QuantOptimizer()
    result = opt.auto_quantize(model, output, vram, params_b, fmt)
    console.print(f"[green]Done![/green] {result.path} ({result.format}, {result.bits}bit, {result.size_mb}MB)")
