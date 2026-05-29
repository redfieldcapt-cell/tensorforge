"""CLI entry point."""

import click

@click.group()
@click.version_option(version="0.1.0")
def main():
    """TensorForge -- GPU inference platform."""
    pass

from tensorforge.cli.detect import detect_cmd
from tensorforge.cli.serve import serve_cmd
from tensorforge.cli.bench import bench_cmd
from tensorforge.cli.quantize import quantize_cmd
from tensorforge.cli.chat import chat_cmd
from tensorforge.cli.monitor import monitor_cmd

main.add_command(detect_cmd, "detect")
main.add_command(serve_cmd, "serve")
main.add_command(bench_cmd, "bench")
main.add_command(quantize_cmd, "quantize")
main.add_command(chat_cmd, "chat")
main.add_command(monitor_cmd, "monitor")

if __name__ == "__main__":
    main()
