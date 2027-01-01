"""Isolated, stateless Player Agent simulating the three NEWSGRID AI personas."""

import json
import logging
import random
import re
import time
from typing import Dict, List, Optional, Protocol, Set

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import (
    FAST_MODEL,
    GEMINI_API_KEY,
    PERSONA_FULL_ACCESS_TOPICS,
    PERSONA_MISS_LIMITS,
)
from models.contracts import (
    NewsArticle,
    PersonaContext,
    PersonaNewsItem,
    PublicPuzzle,
    PublicWordClue,
)
from models.schemas import Attempt, PersonaName

logger = logging.getLogger(__name__)

_UPPER_ALPHA_RE = re.compile(r"^[A-Z]+$")
_RETRYABLE_TOKENS = (
    "429",
    "500",
    "502",
    "503",
    "504",
    "RESOURCE_EXHAUSTED",
    "UNAVAILABLE",
    "DEADLINE_EXCEEDED",
    "RATE_LIMIT",
)

PERSONA_DESCRIPTIONS: Dict[PersonaName, str] = {
    "sports_fan": (
        "You are a passionate sports fan. You follow sports news closely and read full "
        "sports articles, while only glancing at headlines for other topics. You are "
        "impatient with puzzles and give up after 3 consecutive misses. Tackle sports "
        "clues first when possible."
    ),
    "entertainment_fan": (
        "You are an avid entertainment fan. You read full articles on movies, TV, music, "
        "and pop culture, while only scanning headlines for other topics. You are "
        "moderately patient and give up after 4 consecutive misses. Tackle entertainment "
        "clues first when possible."
    ),
    "current_affairs_fan": (
        "You are a dedicated current affairs reader. You read full articles on world "
        "news, politics, business, and technology, while only scanning headlines for "
        "other topics. You are patient and methodical, giving up only after 6 consecutive "
        "misses. Tackle current affairs clues first when possible."
    ),
}


class _RawAttempt(BaseModel):
    word: str = Field(min_length=1)
    guess: str = Field(default="")


class _PlayerAttemptsResponse(BaseModel):
    attempts: List[_RawAttempt] = Field(default_factory=list)


class PlayerModelAdapter(Protocol):
    """Minimal pluggable backend interface for the Player Agent."""

    def solve_clues(self, prompt: str) -> str:
        """Return a JSON string containing attempted guesses for the prompt."""
        ...


def _is_retryable_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).upper()
    return any(token in msg for token in _RETRYABLE_TOKENS)


class GeminiPlayerAdapter:
    """Default stateless Gemini adapter using structured JSON output."""

    def __init__(
        self,
        model: str = FAST_MODEL,
        api_key: Optional[str] = None,
        max_retries: int = 4,
        base_delay: float = 1.5,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.max_retries = max_retries
        self.base_delay = base_delay

    def solve_clues(self, prompt: str) -> str:
        resolved_key = self.api_key if self.api_key is not None else GEMINI_API_KEY
        if not resolved_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env or the "
                "environment before running GeminiPlayerAdapter."
            )

        client = genai.Client(api_key=resolved_key)
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.3,
                        response_mime_type="application/json",
                        response_schema=_PlayerAttemptsResponse,
                    ),
                )
                raw_text = (getattr(response, "text", None) or "").strip()
                if raw_text:
                    return raw_text
                parsed = getattr(response, "parsed", None)
                if isinstance(parsed, _PlayerAttemptsResponse):
                    return parsed.model_dump_json()
                return json.dumps({"attempts": []})
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                delay = self.base_delay * (2 ** attempt) + random.uniform(0.0, 0.75)
                logger.warning(
                    "Gemini player retryable error (attempt %d/%d): %s. Sleeping %.2fs.",
                    attempt + 1,
                    self.max_retries,
                    exc,
                    delay,
                )
                time.sleep(delay)

        assert last_exc is not None
        raise last_exc


class OpenRouterPlayerAdapter:
    """Placeholder hook for post-training OpenRouter model benchmarking."""

    def __init__(self, model: str, api_key: Optional[str] = None) -> None:
        self.model = model
        self.api_key = api_key

    def solve_clues(self, prompt: str) -> str:
        raise NotImplementedError(
            "OpenRouterPlayerAdapter is a post-training benchmark hook and is not "
            "enabled yet. Pass GeminiPlayerAdapter or a custom PlayerModelAdapter."
        )


class OllamaPlayerAdapter:
    """Optional local Ollama adapter for post-training cross-model benchmarking."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        timeout: int = 60,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def solve_clues(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        resp = requests.post(
            url,
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "format": "json",
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("response", '{"attempts": []}'))


def build_persona_context(
    persona: PersonaName,
    public_puzzle: PublicPuzzle,
    articles: List[NewsArticle],
) -> PersonaContext:
    """Apply the persona news firewall, exposing article body only for owned topics."""
    full_access_topics = PERSONA_FULL_ACCESS_TOPICS[persona]
    accessible_news: List[PersonaNewsItem] = [
        PersonaNewsItem(
            title=article.title,
            topic=article.topic,
            body=article.body if article.topic in full_access_topics else None,
        )
        for article in articles
    ]
    return PersonaContext(
        persona=persona,
        miss_limit=PERSONA_MISS_LIMITS[persona],
        puzzle=public_puzzle,
        accessible_news=accessible_news,
    )


def _ordered_clues_for_persona(
    persona: PersonaName,
    clues: List[PublicWordClue],
) -> List[PublicWordClue]:
    preferred_topics = PERSONA_FULL_ACCESS_TOPICS[persona]
    return sorted(
        clues,
        key=lambda c: (0 if c.topic in preferred_topics else 1, c.row, c.col, c.id),
    )


def _build_prompt(context: PersonaContext) -> str:
    persona_desc = PERSONA_DESCRIPTIONS[context.persona]
    ordered_clues = _ordered_clues_for_persona(context.persona, context.puzzle.clues)

    grid_block = "\n".join(context.puzzle.blank_grid)
    clue_lines = [
        (
            f"- {c.id} ({c.direction}, row {c.row}, col {c.col}, length {c.length}, "
            f"topic={c.topic}): {c.clue}"
        )
        for c in ordered_clues
    ]
    clues_block = "\n".join(clue_lines)

    news_lines: List[str] = []
    for item in context.accessible_news:
        if item.body is not None:
            full_body = item.body.strip()
            news_lines.append(f"- [{item.topic}] {item.title}\n  BODY: {full_body}")
        else:
            news_lines.append(f"- [{item.topic}] {item.title}")
    news_block = "\n".join(news_lines) if news_lines else "(No news articles provided.)"

    return (
        f"{persona_desc}\n\n"
        f"PUZZLE DATE: {context.puzzle.news_date}\n"
        f"MISS LIMIT: {context.miss_limit} consecutive misses ends your attempt.\n\n"
        "BLANK GRID ('_' = letter, '#' = blocked cell):\n"
        f"{grid_block}\n\n"
        "CLUES (ordered with your preferred topic first):\n"
        f"{clues_block}\n\n"
        "NEWS YOU HAVE READ:\n"
        f"{news_block}\n\n"
        "INSTRUCTIONS:\n"
        "- Respond ONLY with JSON matching {\"attempts\": [{\"word\": \"<ID>\", \"guess\": \"<UPPERCASE_WORD_OR_EMPTY>\"}, ...]}.\n"
        "- Include every clue ID exactly once, ordered in the sequence you choose to attempt them (prefer your interest topic first).\n"
        "- Each non-empty guess MUST be uppercase ASCII letters A-Z matching the clue's exact length.\n"
        "- Use \"\" if you are genuinely unsure.\n"
        "- Base your knowledge strictly on the news provided above and general knowledge consistent with your persona."
    )


def _normalize_guess(raw_guess: str, expected_length: int) -> str:
    cleaned = re.sub(r"[\s\-]+", "", (raw_guess or "").strip().upper())
    if not cleaned:
        return ""
    if not _UPPER_ALPHA_RE.match(cleaned) or len(cleaned) != expected_length:
        return ""
    return cleaned


def _parse_attempts(raw_json: str, context: PersonaContext) -> List[Attempt]:
    clue_lengths: Dict[str, int] = {c.id: c.length for c in context.puzzle.clues}
    ordered_clues = _ordered_clues_for_persona(context.persona, context.puzzle.clues)

    try:
        parsed = json.loads(raw_json)
    except (TypeError, ValueError) as exc:
        raise ValueError("unusable player reply") from exc

    raw_items: List[dict] = []
    if isinstance(parsed, dict) and isinstance(parsed.get("attempts"), list):
        raw_items = [x for x in parsed["attempts"] if isinstance(x, dict)]
    elif isinstance(parsed, list):
        raw_items = [x for x in parsed if isinstance(x, dict)]

    if not raw_items:
        raise ValueError("unusable player reply")

    attempts: List[Attempt] = []
    seen_ids: Set[str] = set()

    for item in raw_items:
        word_id = str(item.get("word", "")).strip()
        if word_id not in clue_lengths or word_id in seen_ids:
            continue
        seen_ids.add(word_id)
        guess = _normalize_guess(str(item.get("guess", "")), clue_lengths[word_id])
        attempts.append(Attempt(word=word_id, guess=guess))

    if not attempts:
        raise ValueError("unusable player reply")

    for clue in ordered_clues:
        if clue.id not in seen_ids:
            seen_ids.add(clue.id)
            attempts.append(Attempt(word=clue.id, guess=""))

    return attempts


class PlayerAgent:
    """Stateless simulated player that only ever receives a PersonaContext."""

    def __init__(self, model_adapter: Optional[PlayerModelAdapter] = None) -> None:
        self._model_adapter = model_adapter

    def _get_adapter(self) -> PlayerModelAdapter:
        if self._model_adapter is None:
            return GeminiPlayerAdapter()
        return self._model_adapter

    def play_persona(self, context: PersonaContext) -> List[Attempt]:
        """Solve a puzzle strictly from ``context`` with zero cross-call memory."""
        prompt = _build_prompt(context)
        raw_response = self._get_adapter().solve_clues(prompt)
        return _parse_attempts(raw_response, context)
