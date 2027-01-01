"""Strict data-isolation contracts between Creator/Judge and Player agents."""

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from config import (
    ALLOWED_TOPICS,
    GRID_SIZE,
    MAX_WORD_LENGTH,
    MIN_WORD_LENGTH,
    PERSONA_FULL_ACCESS_TOPICS,
    WORD_COUNT,
)
from models.schemas import ArticleSource, Direction, PersonaName, Topic


def _default_topic_weights() -> Dict[Topic, float]:
    return {
        "sports": 0.25,
        "entertainment": 0.25,
        "current_affairs": 0.25,
        "other": 0.25,
    }


class NewsArticle(BaseModel):
    """Full fetched news article available only to the Creator/pipeline layer."""

    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    published_date: str = Field(min_length=1)
    topic: Topic
    body: str = Field(default="")


class CandidateWord(BaseModel):
    """Extracted crossword candidate word prior to grid placement."""

    answer: str = Field(
        min_length=MIN_WORD_LENGTH,
        max_length=MAX_WORD_LENGTH,
        pattern=r"^[A-Z]+$",
    )
    topic: Topic
    familiarity: float = Field(ge=0.0, le=1.0)
    source_article: ArticleSource
    context_snippet: str = Field(default="")


class PublicWordClue(BaseModel):
    """Player-visible clue entry. MUST NOT contain answer or source fields."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    direction: Direction
    row: int = Field(ge=1, le=GRID_SIZE)
    col: int = Field(ge=1, le=GRID_SIZE)
    length: int = Field(ge=MIN_WORD_LENGTH, le=MAX_WORD_LENGTH)
    clue: str = Field(min_length=1)
    topic: Topic


class PersonaNewsItem(BaseModel):
    """Persona-scoped news view; body is populated only for full-access topics."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1)
    topic: Topic
    body: Optional[str] = None


class PublicPuzzle(BaseModel):
    """The sole puzzle representation permitted to cross into the Player Agent."""

    model_config = ConfigDict(extra="forbid")

    puzzle_id: str = Field(min_length=1)
    news_date: str = Field(min_length=1)
    blank_grid: List[str] = Field(min_length=GRID_SIZE, max_length=GRID_SIZE)
    clues: List[PublicWordClue] = Field(min_length=WORD_COUNT, max_length=WORD_COUNT)

    @field_validator("blank_grid")
    @classmethod
    def validate_blank_grid_dimensions(cls, rows: List[str]) -> List[str]:
        for idx, row in enumerate(rows, start=1):
            if len(row) != GRID_SIZE:
                raise ValueError(
                    f"Blank grid row {idx} must have length {GRID_SIZE}, got {len(row)}."
                )
            if set(row) - {"_", "#"}:
                raise ValueError("blank grid contains letters")
        return rows


class PersonaContext(BaseModel):
    """Complete isolated input packet handed to a simulated player persona."""

    model_config = ConfigDict(extra="forbid")

    persona: PersonaName
    miss_limit: int = Field(ge=1)
    puzzle: PublicPuzzle
    accessible_news: List[PersonaNewsItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def enforce_news_isolation(self) -> "PersonaContext":
        full_access = PERSONA_FULL_ACCESS_TOPICS[self.persona]
        for item in self.accessible_news:
            if item.topic not in full_access and item.body is not None:
                raise ValueError(
                    f"Persona '{self.persona}' cannot receive body text for "
                    f"non-privileged topic '{item.topic}'."
                )
        return self


class StrategyState(BaseModel):
    """Persistent tuning parameters updated across self-improvement rounds."""

    round_completed: int = Field(default=0, ge=0)
    topic_weights: Dict[Topic, float] = Field(default_factory=_default_topic_weights)
    clue_specificity: float = Field(default=0.5, ge=0.0, le=1.0)
    headline_accessibility_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    body_info_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    preferred_min_length: int = Field(
        default=4, ge=MIN_WORD_LENGTH, le=MAX_WORD_LENGTH
    )
    preferred_max_length: int = Field(
        default=7, ge=MIN_WORD_LENGTH, le=MAX_WORD_LENGTH
    )
    target_familiarity: float = Field(default=0.7, ge=0.3, le=0.9)
    topic_solved_counts: Dict[str, int] = Field(default_factory=dict)
    topic_miss_counts: Dict[str, int] = Field(default_factory=dict)

    @field_validator("topic_weights")
    @classmethod
    def validate_topic_weights(cls, weights: Dict[Topic, float]) -> Dict[Topic, float]:
        if set(weights.keys()) != ALLOWED_TOPICS:
            raise ValueError(
                f"topic_weights must contain exactly {sorted(ALLOWED_TOPICS)}."
            )
        for topic, weight in weights.items():
            if not (0.0 <= weight <= 1.0):
                raise ValueError(
                    f"Weight for topic '{topic}' must be in [0.0, 1.0], got {weight}."
                )
        return weights

    @model_validator(mode="after")
    def validate_length_bounds(self) -> "StrategyState":
        if self.preferred_min_length > self.preferred_max_length:
            raise ValueError(
                "preferred_min_length cannot exceed preferred_max_length."
            )
        return self
