"""
Cache for DSPy optimized programs to avoid re-optimization.
"""

import json
import pickle
from pathlib import Path
from typing import Any, Optional, Dict
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class ProgramCache:
    """Cache for storing and retrieving optimized DSPy programs."""

    def __init__(self, cache_dir: str = "./cache/programs"):
        """Initialize program cache."""
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.memory_cache: Dict[str, Any] = {}
        self.cache_stats = {
            "hits": 0,
            "misses": 0,
            "saves": 0
        }

    def get(self, key: str) -> Optional[Any]:
        """
        Retrieve a cached program.

        Args:
            key: Cache key for the program

        Returns:
            Cached program or None if not found
        """
        # Check memory cache first
        if key in self.memory_cache:
            self.cache_stats["hits"] += 1
            logger.debug(f"Cache hit (memory): {key}")
            return self.memory_cache[key]

        # Check disk cache
        cache_file = self.cache_dir / f"{key}.pkl"
        if cache_file.exists():
            try:
                with open(cache_file, "rb") as f:
                    program = pickle.load(f)
                # Store in memory cache for faster access
                self.memory_cache[key] = program
                self.cache_stats["hits"] += 1
                logger.debug(f"Cache hit (disk): {key}")
                return program
            except Exception as e:
                logger.error(f"Failed to load cached program {key}: {e}")

        self.cache_stats["misses"] += 1
        logger.debug(f"Cache miss: {key}")
        return None

    def set(self, key: str, program: Any, metadata: Optional[Dict] = None):
        """
        Store a program in cache.

        Args:
            key: Cache key for the program
            program: The program to cache
            metadata: Optional metadata about the program
        """
        try:
            # Store in memory cache
            self.memory_cache[key] = program

            # Store on disk
            cache_file = self.cache_dir / f"{key}.pkl"
            with open(cache_file, "wb") as f:
                pickle.dump(program, f)

            # Store metadata if provided
            if metadata:
                metadata_file = self.cache_dir / f"{key}_metadata.json"
                metadata["cached_at"] = datetime.now().isoformat()
                with open(metadata_file, "w") as f:
                    json.dump(metadata, f, indent=2)

            self.cache_stats["saves"] += 1
            logger.info(f"Cached program: {key}")

        except Exception as e:
            logger.error(f"Failed to cache program {key}: {e}")

    def invalidate(self, key: str):
        """
        Remove a program from cache.

        Args:
            key: Cache key to invalidate
        """
        # Remove from memory cache
        if key in self.memory_cache:
            del self.memory_cache[key]

        # Remove from disk
        cache_file = self.cache_dir / f"{key}.pkl"
        metadata_file = self.cache_dir / f"{key}_metadata.json"

        if cache_file.exists():
            cache_file.unlink()
        if metadata_file.exists():
            metadata_file.unlink()

        logger.info(f"Invalidated cache: {key}")

    def clear(self):
        """Clear all cached programs."""
        # Clear memory cache
        self.memory_cache.clear()

        # Clear disk cache
        for file in self.cache_dir.glob("*.pkl"):
            file.unlink()
        for file in self.cache_dir.glob("*.json"):
            file.unlink()

        logger.info("Cleared all cached programs")

    def get_stats(self) -> Dict[str, int]:
        """Get cache statistics."""
        return {
            "hits": self.cache_stats["hits"],
            "misses": self.cache_stats["misses"],
            "saves": self.cache_stats["saves"],
            "hit_rate": (
                self.cache_stats["hits"] /
                (self.cache_stats["hits"] + self.cache_stats["misses"])
                if (self.cache_stats["hits"] + self.cache_stats["misses"]) > 0
                else 0
            ),
            "memory_items": len(self.memory_cache),
            "disk_items": len(list(self.cache_dir.glob("*.pkl")))
        }

    def list_cached_programs(self) -> Dict[str, Dict]:
        """List all cached programs with metadata."""
        programs = {}

        for pkl_file in self.cache_dir.glob("*.pkl"):
            key = pkl_file.stem
            metadata_file = self.cache_dir / f"{key}_metadata.json"

            program_info = {
                "key": key,
                "file": str(pkl_file),
                "size_bytes": pkl_file.stat().st_size,
                "modified": datetime.fromtimestamp(pkl_file.stat().st_mtime).isoformat()
            }

            if metadata_file.exists():
                try:
                    with open(metadata_file, "r") as f:
                        metadata = json.load(f)
                    program_info["metadata"] = metadata
                except Exception as e:
                    logger.error(f"Failed to load metadata for {key}: {e}")

            programs[key] = program_info

        return programs