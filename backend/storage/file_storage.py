"""
File-based storage system for synthetic data with versioning and metadata tracking.
Supports JSONL format with additional export capabilities.
"""

import json
import gzip
import shutil
from pathlib import Path
from typing import Dict, List, Any, Optional, Iterator, Union
from datetime import datetime
from dataclasses import dataclass, asdict
import hashlib
import uuid
from collections import defaultdict
from enum import Enum


class ExportFormat(Enum):
    JSONL = "jsonl"
    JSON = "json"
    CSV = "csv"
    PARQUET = "parquet"
    HUGGINGFACE = "huggingface"


@dataclass
class DataRecord:
    """Standard record structure for generated data"""
    task_type: str
    approach: str  # "baseline" or "dspy"
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    metrics: Dict[str, Any]
    timestamp: str
    record_id: Optional[str] = None
    model: Optional[str] = None
    validation_score: Optional[float] = None
    cost_usd: Optional[float] = None
    latency_ms: Optional[float] = None
    tokens_used: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if self.record_id is None:
            self.record_id = str(uuid.uuid4())
        if self.timestamp is None:
            self.timestamp = datetime.now().isoformat()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class DatasetMetadata:
    """Metadata for a dataset version"""
    dataset_id: str
    version: str
    created_at: str
    description: Optional[str] = None
    total_records: int = 0
    task_distribution: Dict[str, int] = None
    approach_distribution: Dict[str, int] = None
    average_validation_score: float = 0.0
    total_cost_usd: float = 0.0
    total_tokens: int = 0
    models_used: List[str] = None
    checksum: Optional[str] = None
    parent_version: Optional[str] = None
    tags: List[str] = None

    def __post_init__(self):
        if self.task_distribution is None:
            self.task_distribution = {}
        if self.approach_distribution is None:
            self.approach_distribution = {}
        if self.models_used is None:
            self.models_used = []
        if self.tags is None:
            self.tags = []


class DataStorage:
    """
    File-based storage system with versioning and metadata tracking.
    Stores data in JSONL format with compression support.
    """

    def __init__(self, base_path: str = "backend/data"):
        self.base_path = Path(base_path)
        self.datasets_path = self.base_path / "datasets"
        self.metadata_path = self.base_path / "metadata"
        self.exports_path = self.base_path / "exports"

        # Create directory structure
        self.datasets_path.mkdir(parents=True, exist_ok=True)
        self.metadata_path.mkdir(parents=True, exist_ok=True)
        self.exports_path.mkdir(parents=True, exist_ok=True)

        # In-memory caches
        self._metadata_cache: Dict[str, DatasetMetadata] = {}
        self._write_buffer: List[DataRecord] = []
        self._buffer_size = 100  # Flush after 100 records

    def create_dataset(
        self,
        dataset_id: str,
        description: Optional[str] = None,
        tags: Optional[List[str]] = None
    ) -> DatasetMetadata:
        """Create a new dataset with initial metadata"""
        version = self._generate_version()
        metadata = DatasetMetadata(
            dataset_id=dataset_id,
            version=version,
            created_at=datetime.now().isoformat(),
            description=description,
            tags=tags or []
        )

        # Create dataset directory
        dataset_dir = self.datasets_path / dataset_id / version
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata
        self._save_metadata(metadata)
        self._metadata_cache[f"{dataset_id}:{version}"] = metadata

        return metadata

    def write_record(
        self,
        dataset_id: str,
        record: DataRecord,
        version: Optional[str] = None
    ) -> str:
        """Write a single record to dataset"""
        if version is None:
            version = self._get_latest_version(dataset_id)

        # Add to buffer
        self._write_buffer.append(record)

        # Flush if buffer is full
        if len(self._write_buffer) >= self._buffer_size:
            self.flush_buffer(dataset_id, version)

        return record.record_id

    def write_batch(
        self,
        dataset_id: str,
        records: List[DataRecord],
        version: Optional[str] = None,
        compress: bool = False
    ) -> List[str]:
        """Write multiple records in batch"""
        if version is None:
            version = self._get_latest_version(dataset_id)

        dataset_dir = self.datasets_path / dataset_id / version
        dataset_dir.mkdir(parents=True, exist_ok=True)

        # Determine file path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"batch_{timestamp}.jsonl"
        if compress:
            filename += ".gz"

        file_path = dataset_dir / filename

        # Write records
        record_ids = []
        if compress:
            with gzip.open(file_path, 'wt', encoding='utf-8') as f:
                for record in records:
                    f.write(record.to_json() + '\n')
                    record_ids.append(record.record_id)
        else:
            with open(file_path, 'w', encoding='utf-8') as f:
                for record in records:
                    f.write(record.to_json() + '\n')
                    record_ids.append(record.record_id)

        # Update metadata
        self._update_metadata(dataset_id, version, records)

        return record_ids

    def flush_buffer(
        self,
        dataset_id: str,
        version: Optional[str] = None
    ):
        """Flush write buffer to disk"""
        if not self._write_buffer:
            return

        if version is None:
            version = self._get_latest_version(dataset_id)

        self.write_batch(dataset_id, self._write_buffer, version)
        self._write_buffer.clear()

    def read_dataset(
        self,
        dataset_id: str,
        version: Optional[str] = None,
        task_type: Optional[str] = None,
        approach: Optional[str] = None,
        limit: Optional[int] = None
    ) -> Iterator[DataRecord]:
        """Read records from dataset with optional filtering"""
        if version is None:
            version = self._get_latest_version(dataset_id)

        dataset_dir = self.datasets_path / dataset_id / version
        if not dataset_dir.exists():
            raise ValueError(f"Dataset {dataset_id} version {version} not found")

        count = 0
        for file_path in sorted(dataset_dir.glob("*.jsonl*")):
            if file_path.suffix == '.gz':
                opener = gzip.open(file_path, 'rt', encoding='utf-8')
            else:
                opener = open(file_path, 'r', encoding='utf-8')

            with opener as f:
                for line in f:
                    if limit and count >= limit:
                        return

                    data = json.loads(line)
                    record = DataRecord(**data)

                    # Apply filters
                    if task_type and record.task_type != task_type:
                        continue
                    if approach and record.approach != approach:
                        continue

                    yield record
                    count += 1

    def get_metadata(
        self,
        dataset_id: str,
        version: Optional[str] = None
    ) -> DatasetMetadata:
        """Get metadata for a dataset version"""
        if version is None:
            version = self._get_latest_version(dataset_id)

        cache_key = f"{dataset_id}:{version}"
        if cache_key in self._metadata_cache:
            return self._metadata_cache[cache_key]

        metadata_file = self.metadata_path / f"{dataset_id}_{version}.json"
        if not metadata_file.exists():
            raise ValueError(f"Metadata for {dataset_id} version {version} not found")

        with open(metadata_file, 'r') as f:
            data = json.load(f)
            metadata = DatasetMetadata(**data)
            self._metadata_cache[cache_key] = metadata
            return metadata

    def list_datasets(self) -> List[str]:
        """List all available datasets"""
        return [d.name for d in self.datasets_path.iterdir() if d.is_dir()]

    def list_versions(self, dataset_id: str) -> List[str]:
        """List all versions of a dataset"""
        dataset_dir = self.datasets_path / dataset_id
        if not dataset_dir.exists():
            return []

        return sorted([v.name for v in dataset_dir.iterdir() if v.is_dir()])

    def create_version(
        self,
        dataset_id: str,
        parent_version: Optional[str] = None,
        description: Optional[str] = None
    ) -> str:
        """Create a new version of a dataset"""
        new_version = self._generate_version()

        # Get parent metadata if specified
        if parent_version:
            parent_metadata = self.get_metadata(dataset_id, parent_version)
            metadata = DatasetMetadata(
                dataset_id=dataset_id,
                version=new_version,
                created_at=datetime.now().isoformat(),
                description=description or f"Derived from {parent_version}",
                parent_version=parent_version,
                tags=parent_metadata.tags.copy()
            )
        else:
            metadata = DatasetMetadata(
                dataset_id=dataset_id,
                version=new_version,
                created_at=datetime.now().isoformat(),
                description=description
            )

        # Create version directory
        version_dir = self.datasets_path / dataset_id / new_version
        version_dir.mkdir(parents=True, exist_ok=True)

        # Save metadata
        self._save_metadata(metadata)

        return new_version

    def export_dataset(
        self,
        dataset_id: str,
        format: ExportFormat,
        version: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> str:
        """Export dataset to different formats"""
        if version is None:
            version = self._get_latest_version(dataset_id)

        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{dataset_id}_v{version}_{timestamp}.{format.value}"
            output_path = self.exports_path / filename
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == ExportFormat.JSONL:
            return self._export_jsonl(dataset_id, version, output_path)
        elif format == ExportFormat.JSON:
            return self._export_json(dataset_id, version, output_path)
        elif format == ExportFormat.CSV:
            return self._export_csv(dataset_id, version, output_path)
        elif format == ExportFormat.PARQUET:
            return self._export_parquet(dataset_id, version, output_path)
        elif format == ExportFormat.HUGGINGFACE:
            return self._export_huggingface(dataset_id, version, output_path)
        else:
            raise ValueError(f"Unsupported export format: {format}")

    def _export_jsonl(self, dataset_id: str, version: str, output_path: Path) -> str:
        """Export to JSONL format"""
        with open(output_path, 'w') as f:
            for record in self.read_dataset(dataset_id, version):
                f.write(record.to_json() + '\n')
        return str(output_path)

    def _export_json(self, dataset_id: str, version: str, output_path: Path) -> str:
        """Export to JSON format"""
        records = [record.to_dict() for record in self.read_dataset(dataset_id, version)]
        metadata = self.get_metadata(dataset_id, version)

        export_data = {
            "metadata": asdict(metadata),
            "records": records
        }

        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)

        return str(output_path)

    def _export_csv(self, dataset_id: str, version: str, output_path: Path) -> str:
        """Export to CSV format"""
        import csv

        records = list(self.read_dataset(dataset_id, version))
        if not records:
            return str(output_path)

        # Flatten nested structures for CSV
        flat_records = []
        for record in records:
            flat_record = {
                "record_id": record.record_id,
                "task_type": record.task_type,
                "approach": record.approach,
                "input": json.dumps(record.input_data),
                "output": json.dumps(record.output_data),
                "validation_score": record.validation_score,
                "cost_usd": record.cost_usd,
                "latency_ms": record.latency_ms,
                "tokens_used": record.tokens_used,
                "model": record.model,
                "timestamp": record.timestamp
            }
            # Add metrics as separate columns
            for key, value in record.metrics.items():
                flat_record[f"metric_{key}"] = value
            flat_records.append(flat_record)

        # Write CSV
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=flat_records[0].keys())
            writer.writeheader()
            writer.writerows(flat_records)

        return str(output_path)

    def _export_parquet(self, dataset_id: str, version: str, output_path: Path) -> str:
        """Export to Parquet format"""
        try:
            import pandas as pd
            import pyarrow.parquet as pq
        except ImportError:
            raise ImportError("pandas and pyarrow required for Parquet export")

        records = []
        for record in self.read_dataset(dataset_id, version):
            flat_record = {
                "record_id": record.record_id,
                "task_type": record.task_type,
                "approach": record.approach,
                "validation_score": record.validation_score,
                "cost_usd": record.cost_usd,
                "latency_ms": record.latency_ms,
                "tokens_used": record.tokens_used,
                "model": record.model,
                "timestamp": record.timestamp
            }
            # Store complex fields as JSON strings
            flat_record["input_data"] = json.dumps(record.input_data)
            flat_record["output_data"] = json.dumps(record.output_data)
            flat_record["metrics"] = json.dumps(record.metrics)
            records.append(flat_record)

        df = pd.DataFrame(records)
        df.to_parquet(output_path, engine='pyarrow', compression='snappy')

        return str(output_path)

    def _export_huggingface(self, dataset_id: str, version: str, output_path: Path) -> str:
        """Export in HuggingFace datasets format"""
        output_path.mkdir(parents=True, exist_ok=True)

        # Create splits
        train_path = output_path / "train.jsonl"
        val_path = output_path / "validation.jsonl"

        records = list(self.read_dataset(dataset_id, version))
        split_point = int(len(records) * 0.8)

        # Write train split
        with open(train_path, 'w') as f:
            for record in records[:split_point]:
                f.write(record.to_json() + '\n')

        # Write validation split
        with open(val_path, 'w') as f:
            for record in records[split_point:]:
                f.write(record.to_json() + '\n')

        # Create dataset_info.json
        metadata = self.get_metadata(dataset_id, version)
        info = {
            "dataset_name": dataset_id,
            "version": version,
            "description": metadata.description,
            "features": {
                "task_type": {"dtype": "string"},
                "approach": {"dtype": "string"},
                "input_data": {"dtype": "string"},
                "output_data": {"dtype": "string"},
                "validation_score": {"dtype": "float32"}
            },
            "splits": {
                "train": {"num_examples": split_point},
                "validation": {"num_examples": len(records) - split_point}
            }
        }

        with open(output_path / "dataset_info.json", 'w') as f:
            json.dump(info, f, indent=2)

        return str(output_path)

    def merge_datasets(
        self,
        dataset_ids: List[str],
        new_dataset_id: str,
        description: Optional[str] = None
    ) -> DatasetMetadata:
        """Merge multiple datasets into a new one"""
        metadata = self.create_dataset(
            new_dataset_id,
            description or f"Merged from {', '.join(dataset_ids)}"
        )

        all_records = []
        for dataset_id in dataset_ids:
            for record in self.read_dataset(dataset_id):
                all_records.append(record)

        # Write merged records
        self.write_batch(new_dataset_id, all_records, metadata.version)

        return self.get_metadata(new_dataset_id, metadata.version)

    def calculate_statistics(
        self,
        dataset_id: str,
        version: Optional[str] = None
    ) -> Dict[str, Any]:
        """Calculate detailed statistics for a dataset"""
        if version is None:
            version = self._get_latest_version(dataset_id)

        stats = {
            "total_records": 0,
            "task_distribution": defaultdict(int),
            "approach_distribution": defaultdict(int),
            "model_distribution": defaultdict(int),
            "validation_scores": [],
            "costs": [],
            "latencies": [],
            "tokens": []
        }

        for record in self.read_dataset(dataset_id, version):
            stats["total_records"] += 1
            stats["task_distribution"][record.task_type] += 1
            stats["approach_distribution"][record.approach] += 1

            if record.model:
                stats["model_distribution"][record.model] += 1
            if record.validation_score is not None:
                stats["validation_scores"].append(record.validation_score)
            if record.cost_usd is not None:
                stats["costs"].append(record.cost_usd)
            if record.latency_ms is not None:
                stats["latencies"].append(record.latency_ms)
            if record.tokens_used is not None:
                stats["tokens"].append(record.tokens_used)

        # Calculate aggregates
        if stats["validation_scores"]:
            stats["avg_validation_score"] = sum(stats["validation_scores"]) / len(stats["validation_scores"])
            stats["min_validation_score"] = min(stats["validation_scores"])
            stats["max_validation_score"] = max(stats["validation_scores"])

        if stats["costs"]:
            stats["total_cost"] = sum(stats["costs"])
            stats["avg_cost"] = stats["total_cost"] / len(stats["costs"])

        if stats["latencies"]:
            stats["avg_latency"] = sum(stats["latencies"]) / len(stats["latencies"])

        if stats["tokens"]:
            stats["total_tokens"] = sum(stats["tokens"])
            stats["avg_tokens"] = stats["total_tokens"] / len(stats["tokens"])

        # Convert defaultdicts to regular dicts
        stats["task_distribution"] = dict(stats["task_distribution"])
        stats["approach_distribution"] = dict(stats["approach_distribution"])
        stats["model_distribution"] = dict(stats["model_distribution"])

        # Remove raw lists to reduce size
        del stats["validation_scores"]
        del stats["costs"]
        del stats["latencies"]
        del stats["tokens"]

        return stats

    def cleanup_old_versions(
        self,
        dataset_id: str,
        keep_versions: int = 5
    ):
        """Remove old versions keeping only the most recent ones"""
        versions = self.list_versions(dataset_id)

        if len(versions) <= keep_versions:
            return

        versions_to_remove = versions[:-keep_versions]

        for version in versions_to_remove:
            version_dir = self.datasets_path / dataset_id / version
            metadata_file = self.metadata_path / f"{dataset_id}_{version}.json"

            # Remove data directory
            if version_dir.exists():
                shutil.rmtree(version_dir)

            # Remove metadata
            if metadata_file.exists():
                metadata_file.unlink()

            # Clear from cache
            cache_key = f"{dataset_id}:{version}"
            if cache_key in self._metadata_cache:
                del self._metadata_cache[cache_key]

    def _generate_version(self) -> str:
        """Generate a version identifier"""
        return datetime.now().strftime("%Y%m%d_%H%M%S")

    def _get_latest_version(self, dataset_id: str) -> str:
        """Get the latest version of a dataset"""
        versions = self.list_versions(dataset_id)
        if not versions:
            # Create initial version if none exists
            metadata = self.create_dataset(dataset_id)
            return metadata.version
        return versions[-1]

    def _save_metadata(self, metadata: DatasetMetadata):
        """Save metadata to disk"""
        metadata_file = self.metadata_path / f"{metadata.dataset_id}_{metadata.version}.json"
        with open(metadata_file, 'w') as f:
            json.dump(asdict(metadata), f, indent=2)

    def _update_metadata(
        self,
        dataset_id: str,
        version: str,
        records: List[DataRecord]
    ):
        """Update metadata with new records"""
        metadata = self.get_metadata(dataset_id, version)

        for record in records:
            metadata.total_records += 1
            metadata.task_distribution[record.task_type] = \
                metadata.task_distribution.get(record.task_type, 0) + 1
            metadata.approach_distribution[record.approach] = \
                metadata.approach_distribution.get(record.approach, 0) + 1

            if record.model and record.model not in metadata.models_used:
                metadata.models_used.append(record.model)

            if record.cost_usd:
                metadata.total_cost_usd += record.cost_usd

            if record.tokens_used:
                metadata.total_tokens += record.tokens_used

        # Recalculate average validation score
        validation_scores = []
        for record in self.read_dataset(dataset_id, version):
            if record.validation_score is not None:
                validation_scores.append(record.validation_score)

        if validation_scores:
            metadata.average_validation_score = sum(validation_scores) / len(validation_scores)

        # Save updated metadata
        self._save_metadata(metadata)
        self._metadata_cache[f"{dataset_id}:{version}"] = metadata

    def compute_checksum(self, dataset_id: str, version: str) -> str:
        """Compute checksum for dataset integrity"""
        hasher = hashlib.sha256()

        for record in self.read_dataset(dataset_id, version):
            hasher.update(record.to_json().encode())

        checksum = hasher.hexdigest()

        # Update metadata with checksum
        metadata = self.get_metadata(dataset_id, version)
        metadata.checksum = checksum
        self._save_metadata(metadata)

        return checksum