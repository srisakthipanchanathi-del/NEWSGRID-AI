"""Central configuration and assignment constants for NEWSGRID AI."""

import os
from pathlib import Path
from typing import Dict, Set

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
TRAINING_DIR = DATA_DIR / "training"
FINAL_DIR = DATA_DIR / "final"
LOGS_DIR = BASE_DIR / "logs"
STATE_DIR = BASE_DIR / "state"

for _directory in (
    DATA_DIR,
    CACHE_DIR,
    TRAINING_DIR,
    FINAL_DIR,
    LOGS_DIR,
    STATE_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GUARDIAN_API_KEY: str = os.getenv("GUARDIAN_API_KEY", "")
PRIMARY_MODEL: str = os.getenv("PRIMARY_MODEL", "gemini-3.5-flash-lite")
FAST_MODEL: str = os.getenv("FAST_MODEL", "gemini-3.5-flash-lite")

GRID_SIZE: int = 9
WORD_COUNT: int = 8
MIN_WORD_LENGTH: int = 3
MAX_WORD_LENGTH: int = 9

PERSONA_MISS_LIMITS: Dict[str, int] = {
    "sports_fan": 3,
    "entertainment_fan": 4,
    "current_affairs_fan": 6,
}

PERSONA_FULL_ACCESS_TOPICS: Dict[str, Set[str]] = {
    "sports_fan": {"sports"},
    "entertainment_fan": {"entertainment"},
    "current_affairs_fan": {"current_affairs"},
}

ALLOWED_TOPICS: Set[str] = {
    "sports",
    "entertainment",
    "current_affairs",
    "other",
}

TARGET_SOLVED_MIN: int = 5
TARGET_SOLVED_MAX: int = 6

STRATEGY_FILE: Path = STATE_DIR / "strategy.json"
IMPROVEMENT_LOG_FILE: Path = LOGS_DIR / "improvement_log.json"
OFFICIAL_VALIDATOR: Path = BASE_DIR / "check_puzzle.py"
