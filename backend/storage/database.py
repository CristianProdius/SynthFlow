"""
Database manager for storing generated synthetic data.
Uses SQLite for the MVP, easily replaceable with PostgreSQL for production.
"""

import sqlite3
import json
from typing import Dict, List, Any, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages database operations for synthetic data storage."""

    def __init__(self, database_url: str = "sqlite:///./synthflow.db"):
        """Initialize database manager."""
        # Extract database path from URL
        if database_url.startswith("sqlite:///"):
            self.db_path = database_url.replace("sqlite:///", "")
        else:
            self.db_path = "./synthflow.db"

        self.connection = None
        self.is_initialized = False

    async def initialize(self):
        """Initialize database and create tables."""
        try:
            # Ensure directory exists
            db_dir = Path(self.db_path).parent
            db_dir.mkdir(parents=True, exist_ok=True)

            # Create connection
            self.connection = sqlite3.connect(self.db_path)
            self.connection.row_factory = sqlite3.Row

            # Create tables
            await self._create_tables()
            self.is_initialized = True
            logger.info(f"Database initialized at {self.db_path}")

        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise

    async def _create_tables(self):
        """Create database tables."""
        cursor = self.connection.cursor()

        # Generations table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id TEXT NOT NULL,
                example_id TEXT NOT NULL,
                task_type TEXT,
                input_data TEXT,
                output_data TEXT,
                model TEXT,
                method TEXT,
                cost_usd REAL,
                tokens INTEGER,
                validation_score REAL,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(dataset_id, example_id)
            )
        """)

        # Datasets table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id TEXT UNIQUE NOT NULL,
                name TEXT,
                description TEXT,
                task_type TEXT,
                total_examples INTEGER DEFAULT 0,
                total_cost_usd REAL DEFAULT 0,
                average_score REAL DEFAULT 0,
                metadata TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Optimization runs table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS optimization_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                task_type TEXT,
                baseline_score REAL,
                optimized_score REAL,
                improvement_percentage REAL,
                cost_reduction_percentage REAL,
                config TEXT,
                results TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        self.connection.commit()

    def save_generation(self, data: Dict[str, Any]):
        """Save a single generation to database."""
        if not self.is_initialized:
            raise RuntimeError("Database not initialized. Call initialize() first.")

        cursor = self.connection.cursor()

        try:
            cursor.execute("""
                INSERT OR REPLACE INTO generations
                (dataset_id, example_id, task_type, input_data, output_data,
                 model, method, cost_usd, tokens, validation_score, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                data.get("dataset_id"),
                data.get("example_id"),
                data.get("task_type"),
                json.dumps(data.get("input", {})),
                json.dumps(data.get("output", {})),
                data.get("model"),
                data.get("method", "unknown"),
                data.get("cost_usd", 0),
                data.get("tokens", 0),
                data.get("validation_score", 0),
                json.dumps(data.get("metadata", {}))
            ))

            # Update dataset statistics
            self._update_dataset_stats(data.get("dataset_id"))

            self.connection.commit()
            return cursor.lastrowid

        except Exception as e:
            logger.error(f"Failed to save generation: {e}")
            self.connection.rollback()
            raise

    def save_batch(self, generations: List[Dict[str, Any]]):
        """Save multiple generations in a batch."""
        if not self.is_initialized:
            raise RuntimeError("Database not initialized. Call initialize() first.")

        cursor = self.connection.cursor()

        try:
            for data in generations:
                cursor.execute("""
                    INSERT OR REPLACE INTO generations
                    (dataset_id, example_id, task_type, input_data, output_data,
                     model, method, cost_usd, tokens, validation_score, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    data.get("dataset_id"),
                    data.get("example_id"),
                    data.get("task_type"),
                    json.dumps(data.get("input", {})),
                    json.dumps(data.get("output", {})),
                    data.get("model"),
                    data.get("method", "unknown"),
                    data.get("cost_usd", 0),
                    data.get("tokens", 0),
                    data.get("validation_score", 0),
                    json.dumps(data.get("metadata", {}))
                ))

            # Update dataset statistics for all unique dataset_ids
            dataset_ids = set(g.get("dataset_id") for g in generations if g.get("dataset_id"))
            for dataset_id in dataset_ids:
                self._update_dataset_stats(dataset_id)

            self.connection.commit()
            logger.info(f"Saved batch of {len(generations)} generations")

        except Exception as e:
            logger.error(f"Failed to save batch: {e}")
            self.connection.rollback()
            raise

    def get_dataset(self, dataset_id: str) -> List[Dict[str, Any]]:
        """Retrieve all generations for a dataset."""
        if not self.is_initialized:
            raise RuntimeError("Database not initialized. Call initialize() first.")

        cursor = self.connection.cursor()
        cursor.execute("""
            SELECT * FROM generations
            WHERE dataset_id = ?
            ORDER BY created_at DESC
        """, (dataset_id,))

        rows = cursor.fetchall()
        results = []

        for row in rows:
            results.append({
                "id": row["id"],
                "dataset_id": row["dataset_id"],
                "example_id": row["example_id"],
                "task_type": row["task_type"],
                "input": json.loads(row["input_data"]) if row["input_data"] else {},
                "output": json.loads(row["output_data"]) if row["output_data"] else {},
                "model": row["model"],
                "method": row["method"],
                "cost_usd": row["cost_usd"],
                "tokens": row["tokens"],
                "validation_score": row["validation_score"],
                "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                "created_at": row["created_at"]
            })

        return results

    def get_dataset_info(self, dataset_id: str) -> Optional[Dict[str, Any]]:
        """Get dataset metadata and statistics."""
        if not self.is_initialized:
            raise RuntimeError("Database not initialized. Call initialize() first.")

        cursor = self.connection.cursor()
        cursor.execute("""
            SELECT * FROM datasets WHERE dataset_id = ?
        """, (dataset_id,))

        row = cursor.fetchone()
        if row:
            return {
                "dataset_id": row["dataset_id"],
                "name": row["name"],
                "description": row["description"],
                "task_type": row["task_type"],
                "total_examples": row["total_examples"],
                "total_cost_usd": row["total_cost_usd"],
                "average_score": row["average_score"],
                "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                "created_at": row["created_at"],
                "updated_at": row["updated_at"]
            }
        return None

    def list_datasets(self) -> List[Dict[str, Any]]:
        """List all datasets."""
        if not self.is_initialized:
            raise RuntimeError("Database not initialized. Call initialize() first.")

        cursor = self.connection.cursor()
        cursor.execute("""
            SELECT * FROM datasets ORDER BY created_at DESC
        """)

        rows = cursor.fetchall()
        results = []

        for row in rows:
            results.append({
                "dataset_id": row["dataset_id"],
                "name": row["name"],
                "task_type": row["task_type"],
                "total_examples": row["total_examples"],
                "total_cost_usd": row["total_cost_usd"],
                "average_score": row["average_score"],
                "created_at": row["created_at"]
            })

        return results

    def save_optimization_run(self, run_data: Dict[str, Any]):
        """Save optimization run results."""
        if not self.is_initialized:
            raise RuntimeError("Database not initialized. Call initialize() first.")

        cursor = self.connection.cursor()

        try:
            cursor.execute("""
                INSERT INTO optimization_runs
                (run_id, task_type, baseline_score, optimized_score,
                 improvement_percentage, cost_reduction_percentage, config, results)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                run_data.get("run_id"),
                run_data.get("task_type"),
                run_data.get("baseline_score"),
                run_data.get("optimized_score"),
                run_data.get("improvement_percentage"),
                run_data.get("cost_reduction_percentage"),
                json.dumps(run_data.get("config", {})),
                json.dumps(run_data.get("results", {}))
            ))

            self.connection.commit()
            logger.info(f"Saved optimization run {run_data.get('run_id')}")

        except Exception as e:
            logger.error(f"Failed to save optimization run: {e}")
            self.connection.rollback()
            raise

    def _update_dataset_stats(self, dataset_id: str):
        """Update dataset statistics."""
        if not dataset_id:
            return

        cursor = self.connection.cursor()

        # Calculate statistics
        cursor.execute("""
            SELECT
                COUNT(*) as total,
                SUM(cost_usd) as total_cost,
                AVG(validation_score) as avg_score
            FROM generations
            WHERE dataset_id = ?
        """, (dataset_id,))

        stats = cursor.fetchone()

        # Get task type
        cursor.execute("""
            SELECT task_type FROM generations
            WHERE dataset_id = ?
            LIMIT 1
        """, (dataset_id,))

        task_row = cursor.fetchone()
        task_type = task_row["task_type"] if task_row else None

        # Update or insert dataset record
        cursor.execute("""
            INSERT OR REPLACE INTO datasets
            (dataset_id, task_type, total_examples, total_cost_usd,
             average_score, updated_at)
            VALUES (?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
        """, (
            dataset_id,
            task_type,
            stats["total"] or 0,
            stats["total_cost"] or 0,
            stats["avg_score"] or 0
        ))

    def delete_dataset(self, dataset_id: str):
        """Delete a dataset and all its generations."""
        if not self.is_initialized:
            raise RuntimeError("Database not initialized. Call initialize() first.")

        cursor = self.connection.cursor()

        try:
            cursor.execute("DELETE FROM generations WHERE dataset_id = ?", (dataset_id,))
            cursor.execute("DELETE FROM datasets WHERE dataset_id = ?", (dataset_id,))
            self.connection.commit()
            logger.info(f"Deleted dataset {dataset_id}")

        except Exception as e:
            logger.error(f"Failed to delete dataset: {e}")
            self.connection.rollback()
            raise

    def close(self):
        """Close database connection."""
        if self.connection:
            self.connection.close()
            self.is_initialized = False
            logger.info("Database connection closed")

    def __del__(self):
        """Cleanup on deletion."""
        self.close()