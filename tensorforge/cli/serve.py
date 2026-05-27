"""CLI: Serve models."""

import click
from rich.console import Console
console = Console()

@click.command("serve")
@click.option("--model", "-m", required=True)
@click.option("--host", default="0.0.0.0")
@click.option("--port", "-p", default=8000, type=int)
@click.option("--device", "-d", default=0, type=int)
@click.option("--dtype", default="float16")
@click.option("--quantization", "-q", type=click.Choice(["int4","int8"]), default=None)
def serve_cmd(model, host, port, device, dtype, quantization):
    """Serve a model via HTTP API."""
    import uvicorn
    from tensorforge.inference.engine import InferenceEngine
    from tensorforge.serving.app import create_app
    console.print(f"[cyan]TensorForge[/cyan] starting...")
    console.print(f"  Model: {model}")
    console.print(f"  Device: cuda:{device} | Dtype: {dtype}")
    engine = InferenceEngine(model, device_id=device, dtype=dtype, quantization=quantization)
    app = create_app(engine)
    uvicorn.run(app, host=host, port=port)
