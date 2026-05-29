"""CLI: Interactive chat session."""

import click
from rich.console import Console
from rich.markdown import Markdown

console = Console()

@click.command("chat")
@click.option("--model", "-m", required=True)
@click.option("--system", "-s", default="You are a helpful assistant.")
@click.option("--max-tokens", default=512, type=int)
@click.option("--temperature", default=0.7, type=float)
@click.option("--template", default="chat", type=click.Choice(["chat","alpaca","llama3","code"]))
def chat_cmd(model, system, max_tokens, temperature, template):
    """Start an interactive chat session."""
    from tensorforge.inference.engine import InferenceEngine
    from tensorforge.inference.prompt import apply_template

    console.print(f"[cyan]TensorForge Chat[/cyan] | Model: {model}")
    console.print("Type 'quit' to exit\n")

    engine = InferenceEngine(model, dtype="float16")
    engine.load()

    messages = [{"role": "system", "content": system}]

    while True:
        try:
            user_input = console.input("[bold green]> [/bold green]")
        except (KeyboardInterrupt, EOFError):
            break
        if user_input.strip().lower() in ("quit", "exit", "q"):
            break

        messages.append({"role": "user", "content": user_input})
        prompt = apply_template(messages, template)

        console.print("[dim]Generating...[/dim]", end="\r")
        result = engine.generate(prompt, max_tokens=max_tokens, temperature=temperature)

        console.print(f"[bold blue]Assistant:[/bold blue]")
        console.print(Markdown(result.text))
        console.print(f"[dim]{result.tokens} tokens | {result.latency_ms}ms | {result.tps} tok/s[/dim]\n")

        messages.append({"role": "assistant", "content": result.text})
