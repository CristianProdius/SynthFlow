# Enhanced Baseline vs DSPy Comparison

*Generated: 2025-09-15 13:07:29*

*Using MetricsCalculator v1.0*

## 🎯 Executive Summary

### Overall Performance

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| **Accuracy** | 0.990 | 0.975 | -1.5% |
| **Diversity** | 0.525 | 0.582 | +10.9% |
| **Cost Efficiency** | 0.958 | 0.973 | +1.5% |

## 📊 Detailed Metrics Analysis

### Accuracy Analysis
- **Baseline**: 0.990
  - Samples: 60
- **DSPy**: 0.975
  - Samples: 60

### Diversity Analysis

| Diversity Type | Baseline | DSPy | Change |
|----------------|----------|------|--------|
| Lexical | 0.112 | 0.093 | -16.9% |
| Semantic | 0.921 | 0.918 | -0.3% |
| Structural | 0.129 | 0.355 | +176.2% |
| Output | 0.937 | 0.960 | +2.5% |

### Cost Efficiency Analysis

| Metric | Baseline | DSPy | Improvement |
|--------|----------|------|-------------|
| Efficiency Score | 0.958 | 0.973 | +1.5% |
| Avg Cost | $0.00004 | $0.00003 | 35.5% saved |
| Tokens/Dollar | 1905194 | 2144250 | +12.5% |

## 📋 Task-Specific Performance

### Conversation

**Composite Score**: Baseline 0.828 → DSPy 0.829 (+0.1%)

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Accuracy | 1.000 | 1.000 | +0.0% |
| Diversity | 0.155 | 0.155 | +0.0% |
| Format Compliance | 1.000 | 1.000 | +0.0% |
| Cost Efficiency | 0.987 | 0.770 | -21.9% |

### Instruction

**Composite Score**: Baseline 0.830 → DSPy 0.832 (+0.3%)

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Accuracy | 1.000 | 1.000 | +0.0% |
| Diversity | 0.186 | 0.186 | +0.0% |
| Format Compliance | 1.000 | 1.000 | +0.0% |
| Cost Efficiency | 0.963 | 0.839 | -12.9% |

### Qa Complex

**Composite Score**: Baseline 0.819 → DSPy 0.494 (-39.7%)

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Accuracy | 1.000 | 0.910 | -9.0% |
| Diversity | 0.177 | 0.134 | -24.4% |
| Format Compliance | 1.000 | 0.000 | -100.0% |
| Cost Efficiency | 0.917 | 1.000 | +9.1% |

### Qa Simple

**Composite Score**: Baseline 0.836 → DSPy 0.836 (-0.0%)

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Accuracy | 1.000 | 1.000 | +0.0% |
| Diversity | 0.192 | 0.192 | +0.0% |
| Format Compliance | 1.000 | 1.000 | +0.0% |
| Cost Efficiency | 0.988 | 0.454 | -54.1% |

### Reasoning

**Composite Score**: Baseline 0.795 → DSPy 0.799 (+0.4%)

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Accuracy | 0.970 | 0.970 | +0.0% |
| Diversity | 0.114 | 0.114 | +0.0% |
| Format Compliance | 1.000 | 1.000 | +0.0% |
| Cost Efficiency | 0.908 | 0.692 | -23.8% |

### Sentiment

**Composite Score**: Baseline 0.868 → DSPy 0.870 (+0.2%)

| Metric | Baseline | DSPy | Change |
|--------|----------|------|--------|
| Accuracy | 0.970 | 0.970 | +0.0% |
| Diversity | 0.400 | 0.407 | +1.7% |
| Format Compliance | 1.000 | 1.000 | +0.0% |
| Cost Efficiency | 0.986 | 0.652 | -33.9% |

## 💡 Key Insights

### Strengths
- DSPy shows 10.9% improvement in diversity

### Patterns
- DSPy needs improvement on qa_complex tasks (-39.7%)

## 🎯 Recommendations
1. Leverage DSPy's cost efficiency for large-scale data generation
2. Improve format compliance for qa_complex tasks through schema validation
3. Apply BootstrapFewShot optimization to improve quality while maintaining efficiency