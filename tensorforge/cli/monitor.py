"""CLI: Monitor GPU."""

import click
from rich.console import Console

console = Console()

@click.command("monitor")
@click.option("--device", "-d", default=0, type=int)
@click.option("--interval", "-i", default=1.0, type=float)
@click.option("--dashboard", is_flag=True, help="Show terminal dashboard")
def monitor_cmd(device, interval, dashboard):
    """Monitor GPU metrics in real-time."""
    from tensorforge.monitoring.gpu_monitor import GPUMonitor

    if dashboard:
        from tensorforge.monitoring.dashboard import TerminalDashboard
        monitor = GPUMonitor(device_id=device, interval=interval)
        dash = TerminalDashboard(monitor)
        dash.run()
        return

    def on_metrics(m):
        console.print(f"[cyan]GPU{m.device_id}[/cyan] | "
                      f"GPU: {m.gpu_util:.1f}% | "
                      f"MEM: {m.mem_used_mb}/{m.mem_total_mb}MB ({m.mem_pct:.1f}%) | "
                      f"TEMP: {m.temp_c:.1f}C | PWR: {m.power_w:.1f}W")

    monitor = GPUMonitor(device_id=device, interval=interval, callback=on_metrics)
    monitor.start()
    console.print("[cyan]Monitoring...[/cyan] Press Ctrl+C to stop")
    try:
        import time
        while True: time.sleep(1)
    except KeyboardInterrupt:
        monitor.stop()
        s = monitor.summary()
        console.print(f"\n[dim]Summary: {s}[/dim]")
