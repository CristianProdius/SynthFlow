# Seed Data for DSPy Optimization

This directory contains high-quality seed examples for each task type that will be used for DSPy optimization on Day 3.

## Contents

| Task Type | File | Examples | Description |
|-----------|------|----------|-------------|
| Sentiment Analysis | `sentiment_seed.json` | 8 | Diverse sentiment examples with clear positive, negative, and neutral cases |
| QA Simple | `qa_simple_seed.json` | 6 | Factual question-answer pairs from various domains |
| QA Complex | `qa_complex_seed.json` | 6 | Complex questions requiring reasoning and multi-step thinking |
| Reasoning | `reasoning_seed.json` | 5 | Math, logic, and problem-solving examples with step-by-step solutions |
| Instruction | `instruction_seed.json` | 6 | Various instruction-following tasks (coding, data transformation, etc.) |
| Conversation | `conversation_seed.json` | 6 | Multi-turn dialogues on technical and educational topics |

## Total: 37 High-Quality Examples

## Usage

These seed examples will be used for:
1. **DSPy BootstrapFewShot optimization** - Teaching the model patterns
2. **Few-shot prompting** - Providing examples for in-context learning
3. **Evaluation baselines** - Comparing generated data quality

## Example Structure

Each file follows this structure:
```json
{
  "task_type": "task_name",
  "description": "Description of the seed data",
  "examples": [
    {
      "id": "unique_identifier",
      "input": { ... },
      "output": { ... }
    }
  ]
}
```

## Quality Criteria

All seed examples meet these criteria:
- ✅ **Correctness**: Factually accurate and logically sound
- ✅ **Completeness**: All required fields populated
- ✅ **Clarity**: Clear, unambiguous examples
- ✅ **Diversity**: Varied topics and complexity levels
- ✅ **Realism**: Representative of real-world use cases