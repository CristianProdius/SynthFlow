#!/usr/bin/env python3
"""
Test script for MetricsCalculator functionality
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
from pathlib import Path
from backend.evals.metrics import MetricsCalculator


def load_day1_data():
    """Load Day 1 generated data"""
    data_file = Path("backend/data/outputs/day1_outputs.jsonl")
    if not data_file.exists():
        print(f"Warning: {data_file} not found")
        return []

    data = []
    with open(data_file, 'r') as f:
        for line in f:
            data.append(json.loads(line))
    return data


def test_metrics_calculator():
    """Test MetricsCalculator with real data"""
    print("=" * 70)
    print("Testing MetricsCalculator")
    print("=" * 70)

    calculator = MetricsCalculator()

    # Load Day 1 data
    print("\n1. Loading Day 1 data...")
    all_data = load_day1_data()
    if not all_data:
        print("   No data found, using mock data...")
        all_data = create_mock_data()

    print(f"   Loaded {len(all_data)} samples")

    # Separate by approach and task
    baseline_data = [d for d in all_data if d.get('approach') == 'baseline']
    dspy_data = [d for d in all_data if d.get('approach') == 'dspy']

    tasks = set(d.get('task_type') for d in all_data if d.get('task_type'))
    print(f"   Tasks found: {', '.join(sorted(tasks))}")

    # Test accuracy calculation
    print("\n2. Testing Accuracy Calculation...")
    for approach, data in [("Baseline", baseline_data), ("DSPy", dspy_data)]:
        if data:
            accuracy_result = calculator.calculate_accuracy(data)
            print(f"   {approach}: {accuracy_result.value:.3f}")
            print(f"      - Type: {accuracy_result.details.get('metric_type')}")
            print(f"      - Samples: {accuracy_result.details.get('total_samples')}")

    # Test diversity calculation
    print("\n3. Testing Diversity Calculation...")
    for approach, data in [("Baseline", baseline_data[:20]), ("DSPy", dspy_data[:20])]:
        if data:
            diversity_result = calculator.calculate_diversity(data, diversity_type="all")
            print(f"   {approach}: {diversity_result.value:.3f}")
            if 'scores' in diversity_result.details:
                for div_type, score in diversity_result.details['scores'].items():
                    print(f"      - {div_type}: {score:.3f}")

    # Test format compliance for each task
    print("\n4. Testing Format Compliance...")
    for task in sorted(tasks):
        task_data = [d for d in all_data if d.get('task_type') == task][:10]
        if task_data:
            compliance_result = calculator.calculate_format_compliance(task_data, task)
            print(f"   {task}: {compliance_result.value:.1%}")
            print(f"      - Compliant: {compliance_result.details.get('compliant_samples')}/{len(task_data)}")

            # Show field compliance
            field_compliance = compliance_result.details.get('field_compliance', {})
            if field_compliance:
                print("      - Field compliance:")
                for field, rate in list(field_compliance.items())[:3]:
                    print(f"        • {field}: {rate:.1%}")

    # Test cost efficiency
    print("\n5. Testing Cost Efficiency...")
    baseline_efficiency = calculator.calculate_cost_efficiency(baseline_data)
    dspy_efficiency = calculator.calculate_cost_efficiency(dspy_data,
                                                          baseline_cost=baseline_efficiency.details.get('average_cost'))

    print(f"   Baseline:")
    print(f"      - Efficiency Score: {baseline_efficiency.value:.3f}")
    print(f"      - Avg Cost: ${baseline_efficiency.details.get('average_cost', 0):.5f}")
    print(f"      - Tokens/Dollar: {baseline_efficiency.details.get('tokens_per_dollar', 0):.0f}")

    print(f"   DSPy:")
    print(f"      - Efficiency Score: {dspy_efficiency.value:.3f}")
    print(f"      - Avg Cost: ${dspy_efficiency.details.get('average_cost', 0):.5f}")
    print(f"      - Tokens/Dollar: {dspy_efficiency.details.get('tokens_per_dollar', 0):.0f}")

    # Test composite score for each task
    print("\n6. Testing Composite Scores...")
    for task in sorted(tasks):
        baseline_task = [d for d in baseline_data if d.get('task_type') == task]
        dspy_task = [d for d in dspy_data if d.get('task_type') == task]

        if baseline_task and dspy_task:
            baseline_composite = calculator.calculate_composite_score(baseline_task, task)
            dspy_composite = calculator.calculate_composite_score(dspy_task, task)

            print(f"\n   {task}:")
            print(f"      Baseline: {baseline_composite.value:.3f}")
            print(f"      DSPy:     {dspy_composite.value:.3f}")
            print(f"      Change:   {(dspy_composite.value - baseline_composite.value):+.3f}")

    # Generate sample report
    print("\n7. Generating Sample Report...")
    if tasks:
        sample_task = list(tasks)[0]
        sample_data = [d for d in all_data if d.get('task_type') == sample_task][:10]
        if sample_data:
            report = calculator.generate_metrics_report(sample_data, sample_task, "markdown")
            print("\n   --- Sample Report Preview ---")
            lines = report.split('\n')[:15]
            for line in lines:
                print(f"   {line}")
            print("   ...")

    print("\n" + "=" * 70)
    print("✅ MetricsCalculator tests completed successfully!")
    print("=" * 70)


def create_mock_data():
    """Create mock data for testing if real data not available"""
    mock_data = []

    tasks = ["sentiment", "qa_simple", "reasoning"]
    approaches = ["baseline", "dspy"]

    for task in tasks:
        for approach in approaches:
            for i in range(5):
                sample = {
                    "task_type": task,
                    "approach": approach,
                    "output_data": {
                        "text": f"Sample text {i}",
                        "sentiment": "positive" if i % 2 == 0 else "negative",
                        "confidence": 0.8 + (i * 0.02),
                        "reasoning": f"Reasoning for sample {i}"
                    },
                    "metrics": {
                        "validation_score": 0.85 + (i * 0.02),
                        "is_valid": True
                    },
                    "cost_usd": 0.0001 * (i + 1),
                    "tokens_used": 100 + (i * 10),
                    "validation_score": 0.9
                }

                if task == "qa_simple":
                    sample["output_data"]["questions"] = [
                        {"question": f"Q{i}", "answer": f"A{i}"}
                    ]
                elif task == "reasoning":
                    sample["output_data"]["reasoning_steps"] = [
                        {"step": 1, "explanation": "Step 1"},
                        {"step": 2, "explanation": "Step 2"}
                    ]

                mock_data.append(sample)

    return mock_data


def test_specific_metrics():
    """Test specific metric calculations with controlled data"""
    print("\n" + "=" * 70)
    print("Testing Specific Metric Calculations")
    print("=" * 70)

    calculator = MetricsCalculator()

    # Test lexical diversity
    print("\n1. Lexical Diversity Test...")
    samples = [
        {"output_data": {"text": "The cat sat on the mat"}},
        {"output_data": {"text": "The dog ran in the park"}},
        {"output_data": {"text": "A bird flew over the tree"}}
    ]

    diversity = calculator.calculate_diversity(samples, "lexical")
    print(f"   Lexical diversity: {diversity.value:.3f}")

    # Test format compliance with violations
    print("\n2. Format Compliance Test...")
    good_sample = {
        "output_data": {
            "text": "Test text",
            "sentiment": "positive",
            "confidence": 0.9,
            "reasoning": "Clear positive indicators"
        }
    }

    bad_sample = {
        "output_data": {
            "text": "Test text",
            "sentiment": "invalid_value",
            "confidence": 1.5,  # Out of range
            # Missing reasoning
        }
    }

    compliance_good = calculator.calculate_format_compliance([good_sample], "sentiment")
    compliance_bad = calculator.calculate_format_compliance([bad_sample], "sentiment")

    print(f"   Good sample compliance: {compliance_good.value:.1%}")
    print(f"   Bad sample compliance: {compliance_bad.value:.1%}")
    if compliance_bad.details.get('common_issues'):
        print(f"   Issues found: {list(compliance_bad.details['common_issues'].keys())}")

    # Test cost efficiency comparison
    print("\n3. Cost Efficiency Test...")
    expensive_samples = [
        {"cost_usd": 0.001, "tokens_used": 100, "validation_score": 0.9}
        for _ in range(5)
    ]

    cheap_samples = [
        {"cost_usd": 0.0005, "tokens_used": 80, "validation_score": 0.85}
        for _ in range(5)
    ]

    expensive_eff = calculator.calculate_cost_efficiency(expensive_samples)
    cheap_eff = calculator.calculate_cost_efficiency(cheap_samples)

    print(f"   Expensive samples efficiency: {expensive_eff.value:.3f}")
    print(f"   Cheap samples efficiency: {cheap_eff.value:.3f}")
    print(f"   Quality-adjusted cost difference: "
          f"${expensive_eff.details.get('quality_adjusted_cost', 0):.5f} vs "
          f"${cheap_eff.details.get('quality_adjusted_cost', 0):.5f}")

    print("\n" + "=" * 70)
    print("✅ Specific metric tests completed!")
    print("=" * 70)


if __name__ == "__main__":
    # Run main tests
    test_metrics_calculator()

    # Run specific metric tests
    test_specific_metrics()