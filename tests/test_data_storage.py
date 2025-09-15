#!/usr/bin/env python3
"""
Test script for DataStorage class functionality
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json
from datetime import datetime
from backend.storage.file_storage import DataStorage, DataRecord, ExportFormat


def test_data_storage():
    """Test DataStorage functionality"""
    print("Testing DataStorage...")
    print("=" * 60)

    # Initialize storage
    storage = DataStorage("backend/data/test")

    # 1. Create a new dataset
    print("\n1. Creating dataset...")
    metadata = storage.create_dataset(
        dataset_id="test_dataset",
        description="Test dataset for validation",
        tags=["test", "validation"]
    )
    print(f"   Created: {metadata.dataset_id} v{metadata.version}")

    # 2. Create sample records
    print("\n2. Creating sample records...")
    records = []
    for i in range(5):
        record = DataRecord(
            task_type="sentiment",
            approach="baseline" if i % 2 == 0 else "dspy",
            input_data={"text": f"Sample text {i}"},
            output_data={
                "sentiment": "positive" if i % 2 == 0 else "negative",
                "confidence": 0.85 + (i * 0.02)
            },
            metrics={
                "validation_score": 0.9 + (i * 0.01),
                "is_valid": True
            },
            timestamp=datetime.now().isoformat(),
            model="meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            validation_score=0.9 + (i * 0.01),
            cost_usd=0.0001 * (i + 1),
            latency_ms=500 + (i * 100),
            tokens_used=100 + (i * 20)
        )
        records.append(record)
        print(f"   Created record {i+1}: {record.record_id[:8]}...")

    # 3. Write records in batch
    print("\n3. Writing batch...")
    record_ids = storage.write_batch("test_dataset", records)
    print(f"   Wrote {len(record_ids)} records")

    # 4. Read dataset
    print("\n4. Reading dataset...")
    read_records = list(storage.read_dataset("test_dataset"))
    print(f"   Read {len(read_records)} records")

    # 5. Filter by task type and approach
    print("\n5. Filtering records...")
    baseline_records = list(storage.read_dataset(
        "test_dataset",
        approach="baseline"
    ))
    print(f"   Found {len(baseline_records)} baseline records")

    dspy_records = list(storage.read_dataset(
        "test_dataset",
        approach="dspy"
    ))
    print(f"   Found {len(dspy_records)} dspy records")

    # 6. Get metadata
    print("\n6. Getting metadata...")
    metadata = storage.get_metadata("test_dataset")
    print(f"   Total records: {metadata.total_records}")
    print(f"   Task distribution: {metadata.task_distribution}")
    print(f"   Approach distribution: {metadata.approach_distribution}")
    print(f"   Average validation score: {metadata.average_validation_score:.3f}")
    print(f"   Total cost: ${metadata.total_cost_usd:.4f}")
    print(f"   Total tokens: {metadata.total_tokens}")

    # 7. Calculate statistics
    print("\n7. Calculating statistics...")
    stats = storage.calculate_statistics("test_dataset")
    print(f"   Statistics:")
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"     {key}: {dict(value)}")
        elif isinstance(value, float):
            print(f"     {key}: {value:.3f}")
        else:
            print(f"     {key}: {value}")

    # 8. Create a new version
    print("\n8. Creating new version...")
    new_version = storage.create_version(
        "test_dataset",
        parent_version=metadata.version,
        description="Updated version with more data"
    )
    print(f"   Created version: {new_version}")

    # Add more records to new version
    new_records = []
    for i in range(3):
        record = DataRecord(
            task_type="qa_simple",
            approach="dspy",
            input_data={"context": f"Context {i}"},
            output_data={"question": f"Question {i}", "answer": f"Answer {i}"},
            metrics={"validation_score": 0.95},
            timestamp=datetime.now().isoformat()
        )
        new_records.append(record)

    storage.write_batch("test_dataset", new_records, new_version)
    print(f"   Added {len(new_records)} records to new version")

    # 9. List versions
    print("\n9. Listing versions...")
    versions = storage.list_versions("test_dataset")
    print(f"   Found {len(versions)} versions: {versions}")

    # 10. Export dataset
    print("\n10. Exporting dataset...")

    # Export as JSONL
    jsonl_path = storage.export_dataset(
        "test_dataset",
        ExportFormat.JSONL,
        version=metadata.version
    )
    print(f"   Exported to JSONL: {jsonl_path}")

    # Export as JSON
    json_path = storage.export_dataset(
        "test_dataset",
        ExportFormat.JSON,
        version=metadata.version
    )
    print(f"   Exported to JSON: {json_path}")

    # Export as CSV
    csv_path = storage.export_dataset(
        "test_dataset",
        ExportFormat.CSV,
        version=metadata.version
    )
    print(f"   Exported to CSV: {csv_path}")

    # 11. Test write buffer
    print("\n11. Testing write buffer...")
    storage._buffer_size = 3  # Set small buffer for testing

    for i in range(5):
        record = DataRecord(
            task_type="instruction",
            approach="baseline",
            input_data={"instruction": f"Instruction {i}"},
            output_data={"response": f"Response {i}"},
            metrics={"score": 0.9},
            timestamp=datetime.now().isoformat()
        )
        storage.write_record("test_dataset", record, new_version)
        print(f"   Buffered record {i+1} (buffer size: {len(storage._write_buffer)})")

    # Flush remaining buffer
    storage.flush_buffer("test_dataset", new_version)
    print("   Flushed remaining buffer")

    # 12. Merge datasets
    print("\n12. Testing dataset merge...")

    # Create another dataset
    metadata2 = storage.create_dataset(
        dataset_id="test_dataset_2",
        description="Second test dataset"
    )

    records2 = [
        DataRecord(
            task_type="reasoning",
            approach="dspy",
            input_data={"problem": f"Problem {i}"},
            output_data={"solution": f"Solution {i}"},
            metrics={"score": 0.88},
            timestamp=datetime.now().isoformat()
        )
        for i in range(3)
    ]
    storage.write_batch("test_dataset_2", records2)

    # Merge datasets
    merged_metadata = storage.merge_datasets(
        ["test_dataset", "test_dataset_2"],
        "merged_dataset",
        description="Merged test datasets"
    )
    print(f"   Created merged dataset: {merged_metadata.dataset_id}")

    merged_stats = storage.calculate_statistics("merged_dataset")
    print(f"   Merged dataset has {merged_stats['total_records']} records")
    print(f"   Task types: {merged_stats['task_distribution']}")

    # 13. Compute checksum
    print("\n13. Computing checksum...")
    checksum = storage.compute_checksum("test_dataset", metadata.version)
    print(f"   Checksum: {checksum[:16]}...")

    # 14. List all datasets
    print("\n14. Listing all datasets...")
    datasets = storage.list_datasets()
    print(f"   Found {len(datasets)} datasets: {datasets}")

    print("\n" + "=" * 60)
    print("✅ All DataStorage tests passed!")
    print("=" * 60)


def test_integration_with_day1_data():
    """Test DataStorage with actual Day 1 generated data"""
    print("\n\nTesting with Day 1 Data...")
    print("=" * 60)

    storage = DataStorage()

    # Check if Day 1 data exists
    day1_file = "backend/data/outputs/day1_outputs.jsonl"
    if not os.path.exists(day1_file):
        print("⚠️  Day 1 data not found. Run generate_day1_data.py first.")
        return

    print("\n1. Loading Day 1 data...")
    # Create dataset for Day 1 data
    metadata = storage.create_dataset(
        dataset_id="day1_synthetic",
        description="Day 1 baseline vs DSPy comparison data",
        tags=["day1", "baseline", "dspy", "comparison"]
    )

    # Load and store Day 1 data
    records = []
    with open(day1_file, 'r') as f:
        for line in f:
            data = json.loads(line)
            record = DataRecord(
                task_type=data["task_type"],
                approach=data["approach"],
                input_data=data["input_data"],
                output_data=data["output_data"],
                metrics=data["metrics"],
                timestamp=data["timestamp"],
                record_id=data.get("example_id"),
                model=data.get("model"),
                validation_score=data["metrics"].get("validation_score"),
                cost_usd=data.get("cost_usd"),
                latency_ms=data.get("latency_ms"),
                tokens_used=data.get("tokens_used")
            )
            records.append(record)

    print(f"   Loaded {len(records)} records")

    # Write to storage
    print("\n2. Storing in DataStorage...")
    storage.write_batch("day1_synthetic", records)
    print("   ✅ Stored successfully")

    # Analyze stored data
    print("\n3. Analyzing stored data...")
    stats = storage.calculate_statistics("day1_synthetic")

    print(f"\n   Overall Statistics:")
    print(f"   - Total records: {stats['total_records']}")
    print(f"   - Task distribution: {stats['task_distribution']}")
    print(f"   - Approach distribution: {stats['approach_distribution']}")

    if 'avg_validation_score' in stats:
        print(f"   - Avg validation score: {stats['avg_validation_score']:.3f}")
    if 'total_cost' in stats:
        print(f"   - Total cost: ${stats['total_cost']:.4f}")
    if 'avg_latency' in stats:
        print(f"   - Avg latency: {stats['avg_latency']:.0f}ms")

    # Compare baseline vs DSPy
    print("\n4. Comparing approaches...")
    baseline_records = list(storage.read_dataset("day1_synthetic", approach="baseline"))
    dspy_records = list(storage.read_dataset("day1_synthetic", approach="dspy"))

    baseline_scores = [r.validation_score for r in baseline_records if r.validation_score]
    dspy_scores = [r.validation_score for r in dspy_records if r.validation_score]

    if baseline_scores and dspy_scores:
        baseline_avg = sum(baseline_scores) / len(baseline_scores)
        dspy_avg = sum(dspy_scores) / len(dspy_scores)

        print(f"   Baseline:")
        print(f"   - Records: {len(baseline_records)}")
        print(f"   - Avg score: {baseline_avg:.3f}")

        print(f"   DSPy:")
        print(f"   - Records: {len(dspy_records)}")
        print(f"   - Avg score: {dspy_avg:.3f}")

        improvement = ((dspy_avg - baseline_avg) / baseline_avg * 100) if baseline_avg > 0 else 0
        print(f"   - Improvement: {improvement:+.1f}%")

    # Export for analysis
    print("\n5. Exporting for analysis...")
    export_path = storage.export_dataset(
        "day1_synthetic",
        ExportFormat.JSON
    )
    print(f"   Exported to: {export_path}")

    print("\n" + "=" * 60)
    print("✅ Day 1 data successfully integrated with DataStorage!")
    print("=" * 60)


if __name__ == "__main__":
    # Run basic tests
    test_data_storage()

    # Test with Day 1 data if available
    test_integration_with_day1_data()