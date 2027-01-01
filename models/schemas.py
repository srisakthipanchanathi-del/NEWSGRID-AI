"""Authoritative Pydantic v2 schemas for NEWSGRID AI official puzzle files."""

from typing import List, Literal

from pydantic import BaseModel, Field, field_validator

from config import GRID_SIZE, MAX_WORD_LENGTH, MIN_WORD_LENGTH, WORD_COUNT

Topic = Literal["sports", "entertainment", "current_affairs", "other"]
Direction = Literal["across", "down"]
PersonaName = Literal["sports_fan", "entertainment_fan", "current_affairs_fan"]


class ArticleSource(BaseModel):
    """Provenance metadata for the news article behind a puzzle answer."""

    title: str = Field(min_length=1)
    url: str = Field(min_length=1)
    published_date: str = Field(min_length=1)


class PuzzleWord(BaseModel):
    """A single placed answer word with its clue, topic, and source article."""

    id: str = Field(min_length=1)
    direction: Direction
    row: int = Field(ge=1, le=GRID_SIZE)
    col: int = Field(ge=1, le=GRID_SIZE)
    answer: str = Field(
        min_length=MIN_WORD_LENGTH,
        max_length=MAX_WORD_LENGTH,
        pattern=r"^[A-Z]+$",
    )
    clue: str = Field(min_length=1)
    topic: Topic
    source: ArticleSource


class Attempt(BaseModel):
    """A single word guess submitted by a player persona."""

    word: str = Field(min_length=1)
    guess: str = Field(default="")


class PersonaPlay(BaseModel):
    """Evaluation trace for a single persona attempting a puzzle."""

    persona: PersonaName
    attempts: List[Attempt] = Field(default_factory=list)
    gave_up: bool
    words_solved: int = Field(ge=0, le=WORD_COUNT)


class OfficialPuzzle(BaseModel):
    """Complete official puzzle record including solution grid, words, and plays."""

    puzzle_id: str = Field(min_length=1)
    news_date: str = Field(min_length=1)
    grid: List[str] = Field(min_length=GRID_SIZE, max_length=GRID_SIZE)
    words: List[PuzzleWord] = Field(min_length=WORD_COUNT, max_length=WORD_COUNT)
    plays: List[PersonaPlay] = Field(default_factory=list)

    @field_validator("grid")
    @classmethod
    def validate_grid_dimensions(cls, rows: List[str]) -> List[str]:
        for idx, row in enumerate(rows, start=1):
            if len(row) != GRID_SIZE:
                raise ValueError(
                    f"Grid row {idx} must have length {GRID_SIZE}, got {len(row)}."
                )
        return rows
