# Baseline vs DSPy Comparison Report

*Generated: 2025-09-15 12:58:47*

*Data source: backend/data/outputs/day1_outputs.jsonl*

## 📊 Executive Summary

### Key Findings

- **Validation Score**: DSPy achieved 0.975 vs Baseline 0.990 (-1.5%)
- **Cost Efficiency**: DSPy reduced costs by 35.5% ($0.0016 vs $0.0025)
- **Token Usage**: DSPy used 27.4% fewer tokens (3,476 vs 4,786)
- **Format Compliance**: DSPy 83.3% vs Baseline 100.0%

## 📈 Overall Metrics Comparison

| Metric | Baseline | DSPy | Improvement |
|--------|----------|------|-------------|
| **Total Examples** | 60 | 60 | - |
| **Validation Score** | 0.990 | 0.975 | -1.5% |
| **Validity Rate** | 100.0% | 100.0% | +0.0pp |
| **Format Compliance** | 100.0% | 83.3% | -16.7pp |
| **Diversity Score** | 0.248 | 0.248 | +0.0% |

## 💰 Cost Analysis

| Metric | Baseline | DSPy | Savings |
|--------|----------|------|---------|
| **Total Cost** | $0.0025 | $0.0016 | $0.0009 |
| **Avg Cost/Example** | $0.00004 | $0.00003 | 35.5% |
| **Total Tokens** | 4,786 | 3,476 | 27.4% |
| **Avg Tokens/Example** | 80 | 58 | 27.4% |

## ⚡ Performance Metrics

| Metric | Baseline | DSPy | Difference |
|--------|----------|------|------------|
| **Avg Latency** | 917ms | 917ms | +0ms |
| **Median Latency** | 750ms | 750ms | +0ms |
| **P95 Latency** | 1500ms | 1500ms | +0ms |

## ✅ Quality Metrics

| Metric | Baseline | DSPy | Improvement |
|--------|----------|------|-------------|
| **Error Count** | 0 | 0 | 0 fewer |
| **Warning Count** | 20 | 50 | -30 fewer |
| **Avg Validation** | 0.990 | 0.975 | -1.5% |

## 📋 Per-Task Breakdown

### Conversation

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Examples | 10 | 10 | - |
| Validation Score | 1.000 | 1.000 | +0.0% |
| Avg Cost | $0.00001 | $0.00001 | -27.0% |
| Avg Tokens | 74 | 54 | -27.0% |
| Avg Latency | 500ms | 500ms | +0.0% |
| Format Compliance | 100.0% | 100.0% | +0.0% |
| Diversity | 0.098 | 0.098 | +0.0% |

### Instruction

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Examples | 10 | 10 | - |
| Validation Score | 1.000 | 1.000 | +0.0% |
| Avg Cost | $0.00004 | $0.00002 | -33.9% |
| Avg Tokens | 62 | 41 | -33.9% |
| Avg Latency | 1000ms | 1000ms | +0.0% |
| Format Compliance | 100.0% | 100.0% | +0.0% |
| Diversity | 0.062 | 0.062 | +0.0% |

### Qa Complex

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Examples | 10 | 10 | - |
| Validation Score | 1.000 | 0.910 | -9.0% |
| Avg Cost | $0.00008 | $0.00003 | -64.5% |
| Avg Tokens | 95 | 34 | -64.5% |
| Avg Latency | 1500ms | 1500ms | +0.0% |
| Format Compliance | 100.0% | 0.0% | -100.0% |
| Diversity | 0.000 | 0.000 | +0.0% |

### Qa Simple

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Examples | 10 | 10 | - |
| Validation Score | 1.000 | 1.000 | +0.0% |
| Avg Cost | $0.00001 | $0.00001 | +4.6% |
| Avg Tokens | 65 | 68 | +4.6% |
| Avg Latency | 500ms | 500ms | +0.0% |
| Format Compliance | 100.0% | 100.0% | +0.0% |
| Diversity | 0.000 | 0.000 | +0.0% |

### Reasoning

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Examples | 10 | 10 | - |
| Validation Score | 0.970 | 0.970 | +0.0% |
| Avg Cost | $0.00009 | $0.00007 | -19.2% |
| Avg Tokens | 104 | 84 | -19.2% |
| Avg Latency | 1500ms | 1500ms | +0.0% |
| Format Compliance | 100.0% | 100.0% | +0.0% |
| Diversity | 0.067 | 0.067 | +0.0% |

### Sentiment

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Examples | 10 | 10 | - |
| Validation Score | 0.970 | 0.970 | +0.0% |
| Avg Cost | $0.00001 | $0.00001 | -15.2% |
| Avg Tokens | 79 | 67 | -15.2% |
| Avg Latency | 500ms | 500ms | +0.0% |
| Format Compliance | 100.0% | 100.0% | +0.0% |
| Diversity | 0.067 | 0.067 | +0.0% |

## 🤖 Model Usage Distribution

### Baseline
- meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo: 20 (33.3%)
- meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo: 20 (33.3%)
- mistralai/Mixtral-8x7B-Instruct-v0.1: 10 (16.7%)
- meta-llama/Llama-3.2-11B-Vision-Instruct: 10 (16.7%)

### DSPy
- meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo: 20 (33.3%)
- meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo: 20 (33.3%)
- mistralai/Mixtral-8x7B-Instruct-v0.1: 10 (16.7%)
- meta-llama/Llama-3.2-11B-Vision-Instruct: 10 (16.7%)

## 📊 Statistical Analysis

### Validation Score Distribution

| Statistic | Baseline | DSPy |
|-----------|----------|------|
| Mean | 0.990 | 0.975 |
| Median | 1.000 | 0.985 |
| Std Dev | 0.014 | 0.032 |
| Min | 0.970 | 0.910 |
| Max | 1.000 | 1.000 |

## 🎯 Conclusions

### Strengths of DSPy Approach:
- ✅ **Cost Efficiency**: 35.5% reduction in costs
- ✅ **Token Efficiency**: 27.4% fewer tokens used

### Areas for Improvement:
- ⚠️ **Validation Score**: Slightly lower than baseline (-1.5%)

### Recommendations:
1. **Optimize for Quality**: Consider BootstrapFewShot optimization to improve validation scores
2. **Leverage Cost Savings**: DSPy's efficiency allows for more iterations within the same budget
3. **Focus on Task-Specific Tuning**: Some tasks show better improvement than others
4. **Monitor Format Compliance**: DSPy's structured approach helps maintain consistency