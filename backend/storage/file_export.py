"""
File export utilities for saving generated data in various formats.
Supports JSONL, CSV, Parquet, and HuggingFace datasets format.
"""

import json
import csv
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class FileExporter:
    """Handles exporting synthetic data to various file formats."""

    def __init__(self, base_dir: str = "./exports"):
        """Initialize file exporter."""
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def export_dataset(
        self,
        dataset_id: str,
        data: List[Dict[str, Any]],
        format: str = "jsonl",
        include_metadata: bool = True
    ) -> str:
        """
        Export dataset to specified format.

        Args:
            dataset_id: Unique identifier for the dataset
            data: List of examples to export
            format: Export format (jsonl, csv, parquet, huggingface)
            include_metadata: Whether to include metadata in export

        Returns:
            Path to exported file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{dataset_id}_{timestamp}.{format}"

        if format == "jsonl":
            return self._export_jsonl(data, filename, include_metadata)
        elif format == "csv":
            return self._export_csv(data, filename, include_metadata)
        elif format == "parquet":
            return self._export_parquet(data, filename, include_metadata)
        elif format == "huggingface":
            return self._export_huggingface(data, dataset_id, include_metadata)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def _export_jsonl(
        self,
        data: List[Dict[str, Any]],
        filename: str,
        include_metadata: bool
    ) -> str:
        """Export data to JSONL format."""
        filepath = self.base_dir / filename

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                for example in data:
                    # Prepare record
                    record = self._prepare_record(example, include_metadata)
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            logger.info(f"Exported {len(data)} examples to {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"Failed to export JSONL: {e}")
            raise

    def _export_csv(
        self,
        data: List[Dict[str, Any]],
        filename: str,
        include_metadata: bool
    ) -> str:
        """Export data to CSV format."""
        filepath = self.base_dir / filename

        if not data:
            logger.warning("No data to export")
            return str(filepath)

        try:
            # Flatten nested structures for CSV
            flattened_data = []
            for example in data:
                flat_record = self._flatten_dict(
                    self._prepare_record(example, include_metadata)
                )
                flattened_data.append(flat_record)

            # Get all unique keys
            all_keys = set()
            for record in flattened_data:
                all_keys.update(record.keys())

            # Write CSV
            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=sorted(all_keys))
                writer.writeheader()
                writer.writerows(flattened_data)

            logger.info(f"Exported {len(data)} examples to {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"Failed to export CSV: {e}")
            raise

    def _export_parquet(
        self,
        data: List[Dict[str, Any]],
        filename: str,
        include_metadata: bool
    ) -> str:
        """Export data to Parquet format."""
        filepath = self.base_dir / filename.replace(".parquet", ".parquet")

        try:
            # Prepare records
            records = [
                self._prepare_record(example, include_metadata)
                for example in data
            ]

            # Convert to DataFrame
            df = pd.DataFrame(records)

            # Handle nested structures by converting to JSON strings
            for col in df.columns:
                if df[col].dtype == "object":
                    # Check if column contains dicts or lists
                    first_val = df[col].iloc[0] if len(df) > 0 else None
                    if isinstance(first_val, (dict, list)):
                        df[col] = df[col].apply(json.dumps)

            # Save to Parquet
            df.to_parquet(filepath, engine="pyarrow", index=False)

            logger.info(f"Exported {len(data)} examples to {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"Failed to export Parquet: {e}")
            raise

    def _export_huggingface(
        self,
        data: List[Dict[str, Any]],
        dataset_id: str,
        include_metadata: bool
    ) -> str:
        """Export data in HuggingFace datasets format."""
        dataset_dir = self.base_dir / f"hf_{dataset_id}"
        dataset_dir.mkdir(exist_ok=True)

        try:
            # Create train.jsonl
            train_file = dataset_dir / "train.jsonl"
            with open(train_file, "w", encoding="utf-8") as f:
                for example in data:
                    record = self._prepare_record(example, include_metadata)
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            # Create dataset_info.json
            info = {
                "dataset_name": dataset_id,
                "dataset_size": len(data),
                "features": self._infer_features(data[0] if data else {}),
                "splits": {
                    "train": len(data)
                },
                "version": "1.0.0",
                "created_at": datetime.now().isoformat()
            }

            info_file = dataset_dir / "dataset_info.json"
            with open(info_file, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=2)

            logger.info(f"Exported {len(data)} examples to HuggingFace format at {dataset_dir}")
            return str(dataset_dir)

        except Exception as e:
            logger.error(f"Failed to export HuggingFace format: {e}")
            raise

    def _prepare_record(
        self,
        example: Dict[str, Any],
        include_metadata: bool
    ) -> Dict[str, Any]:
        """Prepare a record for export."""
        record = {}

        # Core fields
        if "input" in example:
            record.update(example["input"] if isinstance(example["input"], dict) else {"input": example["input"]})

        if "output" in example:
            record.update(example["output"] if isinstance(example["output"], dict) else {"output": example["output"]})

        # Metadata fields
        if include_metadata:
            metadata_fields = [
                "example_id", "task_type", "model", "method",
                "validation_score", "cost_usd", "tokens", "created_at"
            ]
            for field in metadata_fields:
                if field in example:
                    record[f"_metadata_{field}"] = example[field]

        return record

    def _flatten_dict(
        self,
        d: Dict[str, Any],
        parent_key: str = "",
        sep: str = "."
    ) -> Dict[str, Any]:
        """Flatten nested dictionary for CSV export."""
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep=sep).items())
            elif isinstance(v, list):
                # Convert list to JSON string
                items.append((new_key, json.dumps(v)))
            else:
                items.append((new_key, v))
        return dict(items)

    def _infer_features(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """Infer feature schema from example."""
        features = {}

        for key, value in example.items():
            if isinstance(value, str):
                features[key] = {"dtype": "string"}
            elif isinstance(value, (int, float)):
                features[key] = {"dtype": "float32"}
            elif isinstance(value, bool):
                features[key] = {"dtype": "bool"}
            elif isinstance(value, list):
                features[key] = {"dtype": "list"}
            elif isinstance(value, dict):
                features[key] = {"dtype": "dict"}
            else:
                features[key] = {"dtype": "string"}

        return features

    def export_comparison_report(
        self,
        comparison_data: Dict[str, Any],
        filename: Optional[str] = None
    ) -> str:
        """Export comparison report as JSON."""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"comparison_report_{timestamp}.json"

        filepath = self.base_dir / filename

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(comparison_data, f, indent=2, default=str)

            logger.info(f"Exported comparison report to {filepath}")
            return str(filepath)

        except Exception as e:
            logger.error(f"Failed to export comparison report: {e}")
            raise

    def export_metrics_report(
        self,
        metrics_data: Dict[str, Any],
        format: str = "json"
    ) -> str:
        """Export metrics report."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if format == "json":
            filename = f"metrics_report_{timestamp}.json"
            filepath = self.base_dir / filename

            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(metrics_data, f, indent=2, default=str)

        elif format == "csv":
            filename = f"metrics_report_{timestamp}.csv"
            filepath = self.base_dir / filename

            # Flatten metrics for CSV
            flat_metrics = self._flatten_dict(metrics_data)

            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["Metric", "Value"])
                for key, value in flat_metrics.items():
                    writer.writerow([key, value])

        else:
            raise ValueError(f"Unsupported format: {format}")

        logger.info(f"Exported metrics report to {filepath}")
        return str(filepath)