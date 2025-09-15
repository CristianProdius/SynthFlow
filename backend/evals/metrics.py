"""
Comprehensive metrics calculator for evaluating synthetic data generation
Includes accuracy, diversity, format compliance, and cost efficiency metrics
"""

import re
import json
import statistics
from typing import Dict, List, Any, Optional, Tuple, Set
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
import numpy as np
from difflib import SequenceMatcher


@dataclass
class MetricResult:
    """Container for metric calculation results"""
    metric_name: str
    value: float
    details: Dict[str, Any]
    timestamp: str = None

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()


class MetricsCalculator:
    """Calculate various metrics for synthetic data evaluation"""

    def __init__(self):
        self.task_schemas = {
            "sentiment": ["text", "sentiment", "confidence", "reasoning"],
            "qa_simple": ["context", "questions"],
            "qa_complex": ["context", "questions", "relevance_scores"],
            "reasoning": ["problem", "reasoning_steps", "solution", "confidence"],
            "instruction": ["task_type", "instruction", "output"],
            "conversation": ["context", "dialogue", "consistency_check"]
        }

    # ==================== ACCURACY METRICS ====================

    def calculate_accuracy(
        self,
        predictions: List[Dict],
        ground_truth: Optional[List[Dict]] = None,
        task_type: Optional[str] = None
    ) -> MetricResult:
        """
        Calculate accuracy based on validation scores or ground truth comparison
        """
        if not predictions:
            return MetricResult("accuracy", 0.0, {"error": "No predictions provided"})

        if ground_truth:
            # Compare with ground truth
            accuracy = self._calculate_exact_match_accuracy(predictions, ground_truth, task_type)
        else:
            # Use validation scores as proxy for accuracy
            accuracy = self._calculate_validation_accuracy(predictions)

        details = {
            "total_samples": len(predictions),
            "metric_type": "ground_truth" if ground_truth else "validation_based",
            "task_type": task_type
        }

        return MetricResult("accuracy", accuracy, details)

    def _calculate_exact_match_accuracy(
        self,
        predictions: List[Dict],
        ground_truth: List[Dict],
        task_type: Optional[str] = None
    ) -> float:
        """Calculate exact match accuracy against ground truth"""
        if len(predictions) != len(ground_truth):
            # Handle size mismatch
            min_len = min(len(predictions), len(ground_truth))
            predictions = predictions[:min_len]
            ground_truth = ground_truth[:min_len]

        correct = 0
        for pred, truth in zip(predictions, ground_truth):
            if self._compare_outputs(pred, truth, task_type):
                correct += 1

        return correct / len(predictions) if predictions else 0.0

    def _calculate_validation_accuracy(self, predictions: List[Dict]) -> float:
        """Calculate accuracy based on validation scores"""
        scores = []
        for pred in predictions:
            if isinstance(pred, dict):
                # Extract validation score from different possible locations
                score = pred.get('validation_score',
                               pred.get('metrics', {}).get('validation_score', 0.0))
                scores.append(score)

        return statistics.mean(scores) if scores else 0.0

    def _compare_outputs(self, pred: Dict, truth: Dict, task_type: Optional[str]) -> bool:
        """Compare two outputs for equality based on task type"""
        if task_type == "sentiment":
            pred_sentiment = self._extract_nested_value(pred, ['sentiment', 'output_data.sentiment'])
            truth_sentiment = self._extract_nested_value(truth, ['sentiment', 'output_data.sentiment'])
            return pred_sentiment == truth_sentiment

        elif task_type in ["qa_simple", "qa_complex"]:
            pred_qa = self._extract_nested_value(pred, ['questions', 'output_data.questions'])
            truth_qa = self._extract_nested_value(truth, ['questions', 'output_data.questions'])
            if pred_qa and truth_qa:
                return self._compare_qa_lists(pred_qa, truth_qa)

        # Default comparison
        return pred == truth

    def _compare_qa_lists(self, pred_qa: List, truth_qa: List) -> bool:
        """Compare QA pairs for similarity"""
        if len(pred_qa) != len(truth_qa):
            return False

        for p, t in zip(pred_qa, truth_qa):
            if isinstance(p, dict) and isinstance(t, dict):
                # Check if questions and answers are similar
                q_sim = self._string_similarity(
                    p.get('question', ''),
                    t.get('question', '')
                )
                a_sim = self._string_similarity(
                    p.get('answer', ''),
                    t.get('answer', '')
                )
                if q_sim < 0.8 or a_sim < 0.8:
                    return False
        return True

    def _string_similarity(self, str1: str, str2: str) -> float:
        """Calculate string similarity using SequenceMatcher"""
        return SequenceMatcher(None, str1.lower(), str2.lower()).ratio()

    # ==================== DIVERSITY METRICS ====================

    def calculate_diversity(
        self,
        samples: List[Dict],
        diversity_type: str = "all"
    ) -> MetricResult:
        """
        Calculate diversity scores for generated samples
        Types: lexical, semantic, structural, all
        """
        if not samples:
            return MetricResult("diversity", 0.0, {"error": "No samples provided"})

        diversity_scores = {}

        if diversity_type in ["lexical", "all"]:
            diversity_scores["lexical"] = self._calculate_lexical_diversity(samples)

        if diversity_type in ["semantic", "all"]:
            diversity_scores["semantic"] = self._calculate_semantic_diversity(samples)

        if diversity_type in ["structural", "all"]:
            diversity_scores["structural"] = self._calculate_structural_diversity(samples)

        if diversity_type in ["output", "all"]:
            diversity_scores["output"] = self._calculate_output_diversity(samples)

        # Calculate overall diversity score
        if diversity_type == "all":
            overall_score = statistics.mean(diversity_scores.values())
        else:
            overall_score = diversity_scores.get(diversity_type, 0.0)

        details = {
            "diversity_type": diversity_type,
            "scores": diversity_scores,
            "total_samples": len(samples)
        }

        return MetricResult("diversity", overall_score, details)

    def _calculate_lexical_diversity(self, samples: List[Dict]) -> float:
        """Calculate lexical diversity (unique words ratio)"""
        all_tokens = []
        for sample in samples:
            text = self._extract_text_content(sample)
            tokens = text.lower().split()
            all_tokens.extend(tokens)

        if not all_tokens:
            return 0.0

        unique_tokens = len(set(all_tokens))
        total_tokens = len(all_tokens)

        # Type-Token Ratio (TTR)
        ttr = unique_tokens / total_tokens if total_tokens > 0 else 0.0

        # Also calculate vocabulary size relative to samples
        vocab_per_sample = unique_tokens / len(samples) if samples else 0.0

        # Combine metrics
        return min((ttr + min(vocab_per_sample / 100, 1.0)) / 2, 1.0)

    def _calculate_semantic_diversity(self, samples: List[Dict]) -> float:
        """Calculate semantic diversity using n-gram overlap"""
        ngrams_list = []

        for sample in samples:
            text = self._extract_text_content(sample)
            ngrams = self._get_ngrams(text.lower(), n=3)
            ngrams_list.append(ngrams)

        if not ngrams_list:
            return 0.0

        # Calculate pairwise n-gram overlap
        overlaps = []
        for i in range(len(ngrams_list)):
            for j in range(i + 1, len(ngrams_list)):
                if ngrams_list[i] and ngrams_list[j]:
                    intersection = ngrams_list[i] & ngrams_list[j]
                    union = ngrams_list[i] | ngrams_list[j]
                    overlap = len(intersection) / len(union) if union else 0.0
                    overlaps.append(1 - overlap)  # Convert to diversity

        return statistics.mean(overlaps) if overlaps else 0.0

    def _calculate_structural_diversity(self, samples: List[Dict]) -> float:
        """Calculate structural diversity (format and length variation)"""
        structures = []

        for sample in samples:
            # Get structure signature
            structure = self._get_structure_signature(sample)
            structures.append(structure)

        if not structures:
            return 0.0

        # Calculate uniqueness of structures
        unique_structures = len(set(structures))
        total_structures = len(structures)

        structure_diversity = unique_structures / total_structures if total_structures > 0 else 0.0

        # Also calculate length diversity
        lengths = [len(self._extract_text_content(s)) for s in samples]
        if len(lengths) > 1:
            length_cv = statistics.stdev(lengths) / statistics.mean(lengths) if statistics.mean(lengths) > 0 else 0.0
            length_diversity = min(length_cv, 1.0)
        else:
            length_diversity = 0.0

        return (structure_diversity + length_diversity) / 2

    def _calculate_output_diversity(self, samples: List[Dict]) -> float:
        """Calculate diversity in output values (e.g., sentiment distribution)"""
        output_distributions = defaultdict(Counter)

        for sample in samples:
            # Extract key output fields
            if 'sentiment' in str(sample):
                sentiment = self._extract_nested_value(sample, ['sentiment', 'output_data.sentiment'])
                if sentiment:
                    output_distributions['sentiment'][sentiment] += 1

            if 'difficulty' in str(sample):
                difficulty = self._extract_nested_value(sample, ['difficulty', 'output_data.difficulty'])
                if difficulty:
                    output_distributions['difficulty'][difficulty] += 1

        if not output_distributions:
            return 0.0

        # Calculate entropy for each distribution
        entropies = []
        for dist_name, dist in output_distributions.items():
            total = sum(dist.values())
            if total > 0:
                probabilities = [count / total for count in dist.values()]
                # Shannon entropy
                entropy = -sum(p * np.log2(p) if p > 0 else 0 for p in probabilities)
                # Normalize by maximum possible entropy
                max_entropy = np.log2(len(dist)) if len(dist) > 1 else 1.0
                normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
                entropies.append(normalized_entropy)

        return statistics.mean(entropies) if entropies else 0.0

    def _get_ngrams(self, text: str, n: int = 3) -> Set[str]:
        """Extract n-grams from text"""
        words = text.split()
        ngrams = set()
        for i in range(len(words) - n + 1):
            ngram = ' '.join(words[i:i + n])
            ngrams.add(ngram)
        return ngrams

    def _get_structure_signature(self, sample: Dict) -> str:
        """Get a signature representing the structure of the sample"""
        def get_type_structure(obj, depth=0):
            if depth > 3:  # Limit recursion depth
                return "..."

            if isinstance(obj, dict):
                items = []
                for k in sorted(obj.keys())[:5]:  # Limit keys examined
                    items.append(f"{k}:{get_type_structure(obj[k], depth+1)}")
                return "{" + ",".join(items) + "}"
            elif isinstance(obj, list):
                if obj:
                    return f"[{get_type_structure(obj[0], depth+1)}*{len(obj)}]"
                return "[]"
            else:
                return type(obj).__name__

        return get_type_structure(sample)

    # ==================== FORMAT COMPLIANCE METRICS ====================

    def calculate_format_compliance(
        self,
        samples: List[Dict],
        task_type: str,
        strict: bool = False
    ) -> MetricResult:
        """Calculate format compliance rate for samples"""
        if not samples:
            return MetricResult("format_compliance", 0.0, {"error": "No samples provided"})

        compliant = 0
        issues = defaultdict(int)
        field_compliance = defaultdict(list)

        expected_fields = self.task_schemas.get(task_type, [])

        for sample in samples:
            is_compliant, sample_issues = self._check_format_compliance(
                sample, task_type, expected_fields, strict
            )

            if is_compliant:
                compliant += 1

            for issue in sample_issues:
                issues[issue] += 1

            # Track field-level compliance
            for field in expected_fields:
                has_field = self._has_field(sample, field)
                field_compliance[field].append(1 if has_field else 0)

        compliance_rate = compliant / len(samples) if samples else 0.0

        # Calculate field-level compliance rates
        field_rates = {}
        for field, values in field_compliance.items():
            field_rates[field] = statistics.mean(values) if values else 0.0

        details = {
            "total_samples": len(samples),
            "compliant_samples": compliant,
            "compliance_rate": compliance_rate,
            "task_type": task_type,
            "strict_mode": strict,
            "common_issues": dict(issues),
            "field_compliance": field_rates
        }

        return MetricResult("format_compliance", compliance_rate, details)

    def _check_format_compliance(
        self,
        sample: Dict,
        task_type: str,
        expected_fields: List[str],
        strict: bool
    ) -> Tuple[bool, List[str]]:
        """Check if a sample complies with expected format"""
        issues = []

        # Check for required fields
        for field in expected_fields:
            if not self._has_field(sample, field):
                issues.append(f"missing_field:{field}")

        # Task-specific checks
        if task_type == "sentiment":
            sentiment = self._extract_nested_value(sample, ['sentiment', 'output_data.sentiment'])
            if sentiment and sentiment not in ['positive', 'negative', 'neutral']:
                issues.append("invalid_sentiment_value")

            confidence = self._extract_nested_value(sample, ['confidence', 'output_data.confidence'])
            if confidence is not None:
                try:
                    conf_val = float(confidence)
                    if not (0 <= conf_val <= 1):
                        issues.append("confidence_out_of_range")
                except (ValueError, TypeError):
                    issues.append("invalid_confidence_type")

        elif task_type in ["qa_simple", "qa_complex"]:
            questions = self._extract_nested_value(sample, ['questions', 'output_data.questions'])
            if questions:
                if not isinstance(questions, list):
                    issues.append("questions_not_list")
                elif len(questions) == 0:
                    issues.append("empty_questions_list")
                else:
                    for i, q in enumerate(questions):
                        if not isinstance(q, dict):
                            issues.append(f"question_{i}_not_dict")
                        elif 'question' not in q or 'answer' not in q:
                            issues.append(f"question_{i}_missing_fields")

        elif task_type == "reasoning":
            steps = self._extract_nested_value(sample, ['reasoning_steps', 'output_data.reasoning_steps'])
            if steps:
                if not isinstance(steps, list):
                    issues.append("reasoning_steps_not_list")
                elif len(steps) < 2:
                    issues.append("insufficient_reasoning_steps")

        elif task_type == "conversation":
            dialogue = self._extract_nested_value(sample, ['dialogue', 'output_data.dialogue'])
            if dialogue:
                if not isinstance(dialogue, list):
                    issues.append("dialogue_not_list")
                elif len(dialogue) < 2:
                    issues.append("insufficient_dialogue_turns")
                else:
                    speakers = set()
                    for turn in dialogue:
                        if isinstance(turn, dict) and 'speaker' in turn:
                            speakers.add(turn['speaker'])
                    if len(speakers) < 2:
                        issues.append("single_speaker_conversation")

        # In strict mode, any issue means non-compliance
        if strict:
            is_compliant = len(issues) == 0
        else:
            # In non-strict mode, allow minor issues
            critical_issues = [i for i in issues if 'missing_field' in i or 'not_' in i]
            is_compliant = len(critical_issues) == 0

        return is_compliant, issues

    def _has_field(self, sample: Dict, field: str) -> bool:
        """Check if sample has a field (supports nested paths)"""
        if '.' in field:
            # Handle nested fields
            parts = field.split('.')
            current = sample
            for part in parts:
                if isinstance(current, dict) and part in current:
                    current = current[part]
                else:
                    return False
            return True
        else:
            # Check in main dict or common nested locations
            if field in sample:
                return True
            if 'output_data' in sample and isinstance(sample['output_data'], dict):
                if field in sample['output_data']:
                    return True
            if 'output' in sample and isinstance(sample['output'], dict):
                if field in sample['output']:
                    return True
            return False

    # ==================== COST EFFICIENCY METRICS ====================

    def calculate_cost_efficiency(
        self,
        samples: List[Dict],
        baseline_cost: Optional[float] = None
    ) -> MetricResult:
        """Calculate cost efficiency metrics"""
        if not samples:
            return MetricResult("cost_efficiency", 0.0, {"error": "No samples provided"})

        # Extract cost information
        costs = []
        tokens = []
        quality_scores = []

        for sample in samples:
            cost = sample.get('cost_usd', sample.get('cost', 0))
            token_count = sample.get('tokens_used', sample.get('tokens', 0))
            quality = sample.get('validation_score',
                               sample.get('metrics', {}).get('validation_score', 0))

            if cost:
                costs.append(cost)
            if token_count:
                tokens.append(token_count)
            if quality:
                quality_scores.append(quality)

        if not costs:
            return MetricResult("cost_efficiency", 0.0, {"error": "No cost data available"})

        total_cost = sum(costs)
        avg_cost = statistics.mean(costs)
        total_tokens = sum(tokens) if tokens else 0
        avg_tokens = statistics.mean(tokens) if tokens else 0

        # Calculate quality-adjusted cost
        avg_quality = statistics.mean(quality_scores) if quality_scores else 0.5
        quality_adjusted_cost = avg_cost / avg_quality if avg_quality > 0 else float('inf')

        # Calculate efficiency score
        if baseline_cost:
            # Relative to baseline
            cost_reduction = (baseline_cost - avg_cost) / baseline_cost if baseline_cost > 0 else 0
            efficiency_score = max(0, min(1, 0.5 + cost_reduction))
        else:
            # Absolute efficiency (lower cost = higher efficiency)
            # Normalize using a reasonable cost scale
            max_expected_cost = 0.001  # $0.001 per sample as baseline
            efficiency_score = max(0, 1 - (avg_cost / max_expected_cost))

        # Token efficiency
        if tokens:
            tokens_per_dollar = total_tokens / total_cost if total_cost > 0 else 0
        else:
            tokens_per_dollar = 0

        details = {
            "total_cost": total_cost,
            "average_cost": avg_cost,
            "total_tokens": total_tokens,
            "average_tokens": avg_tokens,
            "quality_adjusted_cost": quality_adjusted_cost,
            "tokens_per_dollar": tokens_per_dollar,
            "cost_per_thousand_tokens": (total_cost / total_tokens * 1000) if total_tokens > 0 else 0,
            "samples_analyzed": len(samples),
            "baseline_cost": baseline_cost
        }

        return MetricResult("cost_efficiency", efficiency_score, details)

    # ==================== COMPOSITE METRICS ====================

    def calculate_composite_score(
        self,
        samples: List[Dict],
        task_type: str,
        weights: Optional[Dict[str, float]] = None
    ) -> MetricResult:
        """Calculate a composite score combining multiple metrics"""
        if not samples:
            return MetricResult("composite_score", 0.0, {"error": "No samples provided"})

        # Default weights if not provided
        if weights is None:
            weights = {
                "accuracy": 0.3,
                "diversity": 0.2,
                "format_compliance": 0.3,
                "cost_efficiency": 0.2
            }

        # Calculate individual metrics
        metrics = {}
        metrics["accuracy"] = self.calculate_accuracy(samples, task_type=task_type)
        metrics["diversity"] = self.calculate_diversity(samples)
        metrics["format_compliance"] = self.calculate_format_compliance(samples, task_type)
        metrics["cost_efficiency"] = self.calculate_cost_efficiency(samples)

        # Calculate weighted composite score
        composite_score = 0.0
        for metric_name, weight in weights.items():
            if metric_name in metrics:
                composite_score += metrics[metric_name].value * weight

        details = {
            "weights": weights,
            "individual_scores": {
                name: metric.value for name, metric in metrics.items()
            },
            "task_type": task_type,
            "samples_analyzed": len(samples)
        }

        return MetricResult("composite_score", composite_score, details)

    # ==================== UTILITY METHODS ====================

    def _extract_text_content(self, sample: Dict) -> str:
        """Extract all text content from a sample"""
        texts = []

        def extract_text(obj):
            if isinstance(obj, str):
                texts.append(obj)
            elif isinstance(obj, dict):
                for value in obj.values():
                    extract_text(value)
            elif isinstance(obj, list):
                for item in obj:
                    extract_text(item)

        extract_text(sample)
        return ' '.join(texts)

    def _extract_nested_value(self, data: Dict, paths: List[str]) -> Any:
        """Extract value from nested dictionary trying multiple paths"""
        for path in paths:
            try:
                parts = path.split('.')
                value = data
                for part in parts:
                    if isinstance(value, dict):
                        value = value[part]
                    else:
                        break
                else:
                    return value
            except (KeyError, TypeError):
                continue
        return None

    def generate_metrics_report(
        self,
        samples: List[Dict],
        task_type: str,
        output_format: str = "markdown"
    ) -> str:
        """Generate a comprehensive metrics report"""
        # Calculate all metrics
        accuracy = self.calculate_accuracy(samples, task_type=task_type)
        diversity = self.calculate_diversity(samples)
        compliance = self.calculate_format_compliance(samples, task_type)
        efficiency = self.calculate_cost_efficiency(samples)
        composite = self.calculate_composite_score(samples, task_type)

        if output_format == "markdown":
            report = []
            report.append(f"# Metrics Report - {task_type}")
            report.append(f"\n*Generated: {datetime.now().isoformat()}*")
            report.append(f"\n## Summary")
            report.append(f"- **Samples Analyzed**: {len(samples)}")
            report.append(f"- **Composite Score**: {composite.value:.3f}")

            report.append(f"\n## Individual Metrics")
            report.append(f"\n### Accuracy: {accuracy.value:.3f}")
            for key, value in accuracy.details.items():
                report.append(f"- {key}: {value}")

            report.append(f"\n### Diversity: {diversity.value:.3f}")
            if 'scores' in diversity.details:
                for div_type, score in diversity.details['scores'].items():
                    report.append(f"- {div_type}: {score:.3f}")

            report.append(f"\n### Format Compliance: {compliance.value:.3f}")
            report.append(f"- Compliant Samples: {compliance.details.get('compliant_samples', 0)}/{len(samples)}")
            if 'field_compliance' in compliance.details:
                report.append("- Field Compliance:")
                for field, rate in compliance.details['field_compliance'].items():
                    report.append(f"  - {field}: {rate:.1%}")

            report.append(f"\n### Cost Efficiency: {efficiency.value:.3f}")
            report.append(f"- Average Cost: ${efficiency.details.get('average_cost', 0):.5f}")
            report.append(f"- Tokens per Dollar: {efficiency.details.get('tokens_per_dollar', 0):.0f}")

            return '\n'.join(report)

        elif output_format == "json":
            return json.dumps({
                "task_type": task_type,
                "samples_analyzed": len(samples),
                "metrics": {
                    "accuracy": {"value": accuracy.value, "details": accuracy.details},
                    "diversity": {"value": diversity.value, "details": diversity.details},
                    "format_compliance": {"value": compliance.value, "details": compliance.details},
                    "cost_efficiency": {"value": efficiency.value, "details": efficiency.details},
                    "composite_score": {"value": composite.value, "details": composite.details}
                },
                "timestamp": datetime.now().isoformat()
            }, indent=2)

        else:
            return str({
                "accuracy": accuracy.value,
                "diversity": diversity.value,
                "format_compliance": compliance.value,
                "cost_efficiency": efficiency.value,
                "composite_score": composite.value
            })