"""CLI: Benchmark GPU."""

import click
from rich.console import Console
console = Console()

@click.command("bench")
@click.option("--device", "-d", default=0, type=int)
@click.option("--dtype", default="float16")
@click.option("--iterations", "-n", default=100, type=int)
@click.option("--json", "as_json", is_flag=True)
def bench_cmd(device, dtype, iterations, as_json):
    """Run GPU benchmarks."""
    import time, torch, numpy as np, json as jm
    dev = f"cuda:{device}"
    console.print(f"[cyan]Benchmarking {dev} ({dtype})[/cyan]")
    results = []
    for size in [2048, 4096]:
        t = getattr(torch, dtype)
        a = torch.randn(size, size, dtype=t, device=dev)
        b = torch.randn(size, size, dtype=t, device=dev)
        for _ in range(5): torch.mm(a, b)
        torch.cuda.synchronize()
        times = []
        for _ in range(iterations):
            s = time.perf_counter()
            torch.mm(a, b)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - s) * 1000)
        arr = np.array(times)
        tflops = 2 * size**3 / (arr.mean()/1000) / 1e12
        r = {"name": f"matmul_{size}", "avg_ms": round(float(arr.mean()), 3), "tflops": round(tflops, 1)}
        results.append(r)
        console.print(f"  {r['name']}: {r['avg_ms']}ms, {r['tflops']} TFLOPS")
    if as_json:
        click.echo(jm.dumps(results, indent=2))
