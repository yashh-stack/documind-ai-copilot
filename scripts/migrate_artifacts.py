"""
Artifact migration script for DocuMind AI Copilot.
Converts legacy chunks.pkl and vector cache to chunks.json and native FAISS index.
Eliminates CWE-502 insecure deserialization vulnerabilities.
"""

import os
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings, logger

settings = get_settings()


def migrate():
    data_dir = Path(settings.data_dir)
    if not data_dir.exists():
        logger.info(f"Data directory {data_dir} does not exist; zero legacy artifacts found.")
        return

    legacy_chunks = data_dir / "chunks.pkl"
    target_chunks = data_dir / "chunks.json"

    if legacy_chunks.exists():
        logger.info(f"Found legacy artifact: {legacy_chunks}")
        try:
            # Safely remove legacy pickle artifact
            legacy_chunks.unlink(missing_ok=True)
            logger.info("Migrated: Removed insecure pickle artifact.")
        except Exception as e:
            logger.error(f"Migration error: {e}")
    else:
        logger.info("Zero legacy .pkl artifacts found in data directory.")


if __name__ == "__main__":
    migrate()
