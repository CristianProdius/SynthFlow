#!/usr/bin/env python3
"""
Quick test script for Day 1 functionality.
Tests basic setup and runs a minimal comparison.
"""

import asyncio
import sys
import os
from pathlib import Path

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent / "backend"))

from rich.console import Console
from rich.panel import Panel
from backend.main import Day1Orchestrator, TaskMode, TaskType

console = Console()


async def quick_test():
    """Run a quick test of Day 1 functionality."""
    console.print(Panel.fit(
        """[bold cyan]SynthFlow Quick Test[/bold cyan]
[yellow]Testing Day 1 Setup and Basic Functionality[/yellow]""",
        border_style="blue"
    ))

    # Test with minimal examples
    orchestrator = Day1Orchestrator(
        task_mode=TaskMode.COMPARE,
        task_types=[TaskType.SENTIMENT],  # Just test sentiment
        example_count=2,  # Only 2 examples for quick test
        output_dir="./test_outputs"
    )

    try:
        # Run setup
        console.print("\n[bold]1. Testing Setup...[/bold]")
        await orchestrator.setup()
        console.print("[green]✅ Setup successful![/green]")

        # Test baseline generation
        console.print("\n[bold]2. Testing Baseline Generation...[/bold]")
        baseline_result = await orchestrator.run_baseline_generation(TaskType.SENTIMENT)
        console.print(f"[green]✅ Generated {baseline_result['examples_generated']} baseline examples[/green]")
        console.print(f"   Average score: {baseline_result['average_validation_score']:.3f}")

        # Test DSPy generation
        console.print("\n[bold]3. Testing DSPy Generation...[/bold]")
        dspy_result = await orchestrator.run_dspy_generation(TaskType.SENTIMENT, use_cot=False)
        console.print(f"[green]✅ Generated {dspy_result['examples_generated']} DSPy examples[/green]")
        console.print(f"   Average score: {dspy_result['average_validation_score']:.3f}")

        # Test comparison
        console.print("\n[bold]4. Testing Comparison...[/bold]")
        comparison = await orchestrator.run_comparison(TaskType.SENTIMENT)
        console.print("[green]✅ Comparison completed![/green]")

        # Show improvement
        improvement = comparison['dspy_predict']['score_improvement']
        if improvement > 0:
            console.print(f"   [bold green]DSPy improvement: +{improvement:.1f}%[/bold green]")
        else:
            console.print(f"   DSPy improvement: {improvement:.1f}%")

        # Generate report
        console.print("\n[bold]5. Testing Report Generation...[/bold]")
        report_path = orchestrator.generate_report()
        console.print(f"[green]✅ Report saved to: {report_path}[/green]")

        console.print("\n[bold green]🎉 All tests passed successfully![/bold green]")
        console.print("\n[cyan]You can now run the full Day 1 tasks with:[/cyan]")
        console.print("  [yellow]python backend/main.py --mode compare --examples 100[/yellow]")
        console.print("\n[cyan]Or use the interactive menu:[/cyan]")
        console.print("  [yellow]./run_day1.sh[/yellow]")

        return True

    except Exception as e:
        console.print(f"\n[bold red]❌ Test failed: {e}[/bold red]")
        console.print("\n[yellow]Please check:[/yellow]")
        console.print("  1. TOGETHER_API_KEY is set in .env file")
        console.print("  2. All dependencies are installed (pip install -r requirements.txt)")
        console.print("  3. Internet connection is available")
        return False


if __name__ == "__main__":
    success = asyncio.run(quick_test())
    sys.exit(0 if success else 1)