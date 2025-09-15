from typing import Dict, List, Optional, Any
from datetime import datetime
from dataclasses import dataclass, field
from collections import defaultdict
import json


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __add__(self, other: 'TokenUsage') -> 'TokenUsage':
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens
        )


@dataclass
class CostEntry:
    model: str
    usage: TokenUsage
    cost_usd: float
    timestamp: datetime
    session_id: Optional[str] = None
    dataset_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class CostTracker:

    MODEL_COSTS_PER_MILLION = {
        "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": 0.18,
        "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo": 0.88,
        "meta-llama/Llama-3.2-11B-Vision-Instruct": 0.18,
        "mistralai/Mixtral-8x7B-Instruct-v0.1": 0.60,
        "8B-Instruct-Turbo": 0.18,
        "11B-Vision-Instruct": 0.18,
        "70B-Instruct-Turbo": 0.88,
        "Mixtral-8x7B": 0.60,
    }

    TASK_MODEL_MAPPING = {
        "sentiment": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        "qa_simple": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
        "qa_complex": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        "reasoning": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
        "instruction": "mistralai/Mixtral-8x7B-Instruct-v0.1",
        "conversation": "meta-llama/Llama-3.2-11B-Vision-Instruct",
        "evaluation": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
    }

    def __init__(self):
        self.cost_history: List[CostEntry] = []
        self.session_costs: Dict[str, List[CostEntry]] = defaultdict(list)
        self.dataset_costs: Dict[str, List[CostEntry]] = defaultdict(list)
        self.model_usage_stats: Dict[str, TokenUsage] = defaultdict(TokenUsage)
        self.total_cost_usd: float = 0.0

    def calculate_cost(
        self,
        model: str,
        token_usage: Dict[str, int],
        session_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> float:
        usage = TokenUsage(
            prompt_tokens=token_usage.get("prompt_tokens", 0),
            completion_tokens=token_usage.get("completion_tokens", 0),
            total_tokens=token_usage.get("total_tokens", 0)
        )

        if usage.total_tokens == 0:
            usage.total_tokens = usage.prompt_tokens + usage.completion_tokens

        cost_per_million = self._get_model_cost(model)
        cost_usd = (usage.total_tokens / 1_000_000) * cost_per_million

        entry = CostEntry(
            model=model,
            usage=usage,
            cost_usd=cost_usd,
            timestamp=datetime.now(),
            session_id=session_id,
            dataset_id=dataset_id,
            metadata=metadata or {}
        )

        self._record_cost(entry)

        return cost_usd

    def _get_model_cost(self, model: str) -> float:
        if model in self.MODEL_COSTS_PER_MILLION:
            return self.MODEL_COSTS_PER_MILLION[model]

        for short_name, cost in self.MODEL_COSTS_PER_MILLION.items():
            if short_name in model or model in short_name:
                return cost

        return 0.18

    def _record_cost(self, entry: CostEntry):
        self.cost_history.append(entry)
        self.total_cost_usd += entry.cost_usd

        self.model_usage_stats[entry.model] = (
            self.model_usage_stats[entry.model] + entry.usage
        )

        if entry.session_id:
            self.session_costs[entry.session_id].append(entry)

        if entry.dataset_id:
            self.dataset_costs[entry.dataset_id].append(entry)

    def get_session_cost(self, session_id: str) -> Dict[str, Any]:
        entries = self.session_costs.get(session_id, [])

        if not entries:
            return {
                "session_id": session_id,
                "total_cost_usd": 0.0,
                "total_tokens": 0,
                "entry_count": 0,
                "models_used": [],
                "start_time": None,
                "end_time": None
            }

        total_cost = sum(e.cost_usd for e in entries)
        total_tokens = sum(e.usage.total_tokens for e in entries)
        models = list(set(e.model for e in entries))

        return {
            "session_id": session_id,
            "total_cost_usd": total_cost,
            "total_tokens": total_tokens,
            "entry_count": len(entries),
            "models_used": models,
            "start_time": min(e.timestamp for e in entries).isoformat(),
            "end_time": max(e.timestamp for e in entries).isoformat(),
            "breakdown": self._get_model_breakdown(entries)
        }

    def get_dataset_cost(self, dataset_id: str) -> Dict[str, Any]:
        entries = self.dataset_costs.get(dataset_id, [])

        if not entries:
            return {
                "dataset_id": dataset_id,
                "total_cost_usd": 0.0,
                "total_tokens": 0,
                "example_count": 0,
                "models_used": [],
                "generation_time": None
            }

        total_cost = sum(e.cost_usd for e in entries)
        total_tokens = sum(e.usage.total_tokens for e in entries)
        models = list(set(e.model for e in entries))

        example_count = len(set(
            e.metadata.get("example_id") for e in entries
            if "example_id" in e.metadata
        ))

        start_time = min(e.timestamp for e in entries)
        end_time = max(e.timestamp for e in entries)
        generation_time = (end_time - start_time).total_seconds()

        return {
            "dataset_id": dataset_id,
            "total_cost_usd": total_cost,
            "total_tokens": total_tokens,
            "example_count": example_count or len(entries),
            "models_used": models,
            "generation_time_seconds": generation_time,
            "cost_per_example": total_cost / (example_count or len(entries)),
            "breakdown": self._get_model_breakdown(entries)
        }

    def _get_model_breakdown(self, entries: List[CostEntry]) -> Dict[str, Dict]:
        breakdown = defaultdict(lambda: {
            "cost_usd": 0.0,
            "tokens": 0,
            "calls": 0
        })

        for entry in entries:
            breakdown[entry.model]["cost_usd"] += entry.cost_usd
            breakdown[entry.model]["tokens"] += entry.usage.total_tokens
            breakdown[entry.model]["calls"] += 1

        return dict(breakdown)

    def get_cumulative_session_costs(self) -> Dict[str, Any]:
        all_sessions = {}
        for session_id in self.session_costs.keys():
            all_sessions[session_id] = self.get_session_cost(session_id)

        total_cost = sum(s["total_cost_usd"] for s in all_sessions.values())
        total_tokens = sum(s["total_tokens"] for s in all_sessions.values())

        return {
            "total_sessions": len(all_sessions),
            "total_cost_usd": total_cost,
            "total_tokens": total_tokens,
            "average_cost_per_session": total_cost / len(all_sessions) if all_sessions else 0,
            "sessions": all_sessions
        }

    def get_cumulative_dataset_costs(self) -> Dict[str, Any]:
        all_datasets = {}
        for dataset_id in self.dataset_costs.keys():
            all_datasets[dataset_id] = self.get_dataset_cost(dataset_id)

        total_cost = sum(d["total_cost_usd"] for d in all_datasets.values())
        total_tokens = sum(d["total_tokens"] for d in all_datasets.values())
        total_examples = sum(d["example_count"] for d in all_datasets.values())

        return {
            "total_datasets": len(all_datasets),
            "total_cost_usd": total_cost,
            "total_tokens": total_tokens,
            "total_examples": total_examples,
            "average_cost_per_dataset": total_cost / len(all_datasets) if all_datasets else 0,
            "average_cost_per_example": total_cost / total_examples if total_examples else 0,
            "datasets": all_datasets
        }

    def get_model_stats(self) -> Dict[str, Dict]:
        stats = {}

        for model, usage in self.model_usage_stats.items():
            model_entries = [e for e in self.cost_history if e.model == model]

            if model_entries:
                total_cost = sum(e.cost_usd for e in model_entries)
                stats[model] = {
                    "total_tokens": usage.total_tokens,
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_cost_usd": total_cost,
                    "call_count": len(model_entries),
                    "average_tokens_per_call": usage.total_tokens / len(model_entries),
                    "average_cost_per_call": total_cost / len(model_entries)
                }

        return stats

    def get_cost_summary(self) -> Dict[str, Any]:
        return {
            "total_cost_usd": self.total_cost_usd,
            "total_entries": len(self.cost_history),
            "total_tokens": sum(e.usage.total_tokens for e in self.cost_history),
            "model_stats": self.get_model_stats(),
            "session_summary": {
                "count": len(self.session_costs),
                "total_cost": sum(
                    sum(e.cost_usd for e in entries)
                    for entries in self.session_costs.values()
                )
            },
            "dataset_summary": {
                "count": len(self.dataset_costs),
                "total_cost": sum(
                    sum(e.cost_usd for e in entries)
                    for entries in self.dataset_costs.values()
                )
            }
        }

    def get_optimal_model_for_task(self, task_type: str) -> str:
        return self.TASK_MODEL_MAPPING.get(task_type, "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo")

    def estimate_batch_cost(
        self,
        model: str,
        estimated_tokens_per_example: int,
        batch_size: int
    ) -> Dict[str, float]:
        cost_per_million = self._get_model_cost(model)
        total_tokens = estimated_tokens_per_example * batch_size
        estimated_cost = (total_tokens / 1_000_000) * cost_per_million

        return {
            "model": model,
            "batch_size": batch_size,
            "estimated_tokens": total_tokens,
            "estimated_cost_usd": estimated_cost,
            "cost_per_example": estimated_cost / batch_size
        }

    def export_cost_report(self, filepath: Optional[str] = None) -> str:
        report = {
            "generated_at": datetime.now().isoformat(),
            "summary": self.get_cost_summary(),
            "sessions": self.get_cumulative_session_costs(),
            "datasets": self.get_cumulative_dataset_costs(),
            "model_costs": self.MODEL_COSTS_PER_MILLION,
            "history_entries": len(self.cost_history)
        }

        report_json = json.dumps(report, indent=2)

        if filepath:
            with open(filepath, 'w') as f:
                f.write(report_json)

        return report_json

    def reset_tracker(self):
        self.cost_history.clear()
        self.session_costs.clear()
        self.dataset_costs.clear()
        self.model_usage_stats.clear()
        self.total_cost_usd = 0.0

    def reset_session(self, session_id: str):
        if session_id in self.session_costs:
            entries_to_remove = self.session_costs[session_id]
            for entry in entries_to_remove:
                self.total_cost_usd -= entry.cost_usd
                self.cost_history.remove(entry)
            del self.session_costs[session_id]

    def reset_dataset(self, dataset_id: str):
        if dataset_id in self.dataset_costs:
            entries_to_remove = self.dataset_costs[dataset_id]
            for entry in entries_to_remove:
                self.total_cost_usd -= entry.cost_usd
                self.cost_history.remove(entry)
            del self.dataset_costs[dataset_id]