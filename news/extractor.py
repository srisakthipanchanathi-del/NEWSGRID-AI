"""Grounded crossword candidate word extractor backed by Google Gemini."""

import json
import logging
import random
import re
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import (
    CACHE_DIR,
    FAST_MODEL,
    GEMINI_API_KEY,
    MAX_WORD_LENGTH,
    MIN_WORD_LENGTH,
)
from models.contracts import CandidateWord, NewsArticle
from models.schemas import ArticleSource, Topic

logger = logging.getLogger(__name__)

_ANSWER_RE = re.compile(rf"^[A-Z]{{{MIN_WORD_LENGTH},{MAX_WORD_LENGTH}}}$")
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


class _ExtractedCandidateRaw(BaseModel):
    article_index: int = Field(ge=0)
    answer: str
    topic: Topic
    familiarity: float = Field(ge=0.0, le=1.0)
    context_snippet: str = Field(default="")


class _ExtractionBatchResponse(BaseModel):
    candidates: List[_ExtractedCandidateRaw] = Field(default_factory=list)


def _candidates_cache_path(news_date: str) -> Path:
    return CACHE_DIR / f"{news_date}_candidates.json"


def _load_cached_candidates(news_date: str) -> Optional[List[CandidateWord]]:
    path = _candidates_cache_path(news_date)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [CandidateWord.model_validate(item) for item in raw]
    except Exception as exc:
        logger.warning("Failed to load candidate cache %s: %s", path, exc)
        return None


def _save_cached_candidates(news_date: str, candidates: List[CandidateWord]) -> None:
    path = _candidates_cache_path(news_date)
    payload = [cand.model_dump() for cand in candidates]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _is_retryable_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).upper()
    return any(token in msg for token in _RETRYABLE_TOKENS)


def _strip_accents(text: str) -> str:
    """Fold accented characters (e.g. 'Mbappé' -> 'Mbappe') for ASCII matching."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _find_word_match(answer: str, text: str) -> Optional[re.Match]:
    folded_answer = _strip_accents(answer)
    folded_text = _strip_accents(text or "")
    pattern = re.compile(
        rf"(?<![A-Za-z]){re.escape(folded_answer)}(?![A-Za-z])",
        flags=re.IGNORECASE,
    )
    return pattern.search(folded_text)


def _extract_snippet(text: str, match: re.Match, window: int = 90) -> str:
    start = max(0, match.start() - window)
    end = min(len(text), match.end() + window)
    snippet = text[start:end].replace("\n", " ").strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


def _verify_grounding(answer: str, article: NewsArticle) -> Optional[str]:
    """Return a grounded context snippet if ``answer`` appears in article text."""
    folded_title = _strip_accents(article.title)
    title_match = _find_word_match(answer, folded_title)
    if title_match is not None:
        return _extract_snippet(folded_title, title_match, window=100)

    folded_body = _strip_accents(article.body)
    body_match = _find_word_match(answer, folded_body)
    if body_match is not None:
        return _extract_snippet(folded_body, body_match, window=90)

    return None


def _build_batch_prompt(batch: List[NewsArticle]) -> str:
    items = []
    for idx, article in enumerate(batch):
        excerpt = _strip_accents(article.body or "")[:1200]
        folded_title = _strip_accents(article.title)
        items.append(
            f"[{idx}] TOPIC: {article.topic}\n"
            f"TITLE: {folded_title}\n"
            f"BODY: {excerpt}\n"
        )
    joined = "\n---\n".join(items)
    return (
        "You are a crossword word extractor for NEWSGRID AI.\n"
        "From the news articles below, extract memorable, clueable single words that are "
        "CENTRAL to each story — key people's surnames, teams, places, organizations, or "
        "events at the heart of the article, NOT incidental nouns, filler verbs, or passing references.\n\n"
        "STRICT RULES:\n"
        f"- Each `answer` MUST be a SINGLE UPPERCASE ASCII word (A-Z only), length {MIN_WORD_LENGTH} to {MAX_WORD_LENGTH}.\n"
        "- No spaces, hyphens, apostrophes, punctuation, or digits.\n"
        "- Each `answer` MUST literally appear as a whole word in that article's TITLE or BODY.\n"
        "- Extract 3 to 6 strong, diverse candidate words per article.\n"
        "- Avoid generic stopwords (THE, AND, FOR, NEWS, SAID, WITH, FROM, THAT, THIS, WILL, HAVE).\n"
        "- `topic` must be one of: sports, entertainment, current_affairs, other.\n"
        "- `familiarity` is 0.0 to 1.0 estimating how recognizable the word/entity is to general readers.\n"
        "- `context_snippet` must quote a short sentence fragment from the article containing the word.\n"
        "- `article_index` must match the bracketed integer [i] of the source article.\n\n"
        f"ARTICLES:\n{joined}"
    )


def _call_gemini_with_retry(
    client: genai.Client,
    model: str,
    prompt: str,
    max_retries: int = 4,
    base_delay: float = 1.5,
) -> _ExtractionBatchResponse:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    response_mime_type="application/json",
                    response_schema=_ExtractionBatchResponse,
                ),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, _ExtractionBatchResponse):
                return parsed
            raw_text = (getattr(response, "text", None) or "").strip()
            if not raw_text:
                return _ExtractionBatchResponse(candidates=[])
            return _ExtractionBatchResponse.model_validate(json.loads(raw_text))
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0.0, 0.75)
            logger.warning(
                "Gemini retryable error (attempt %d/%d): %s. Sleeping %.2fs.",
                attempt + 1,
                max_retries,
                exc,
                delay,
            )
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc


def extract_candidates(
    articles: List[NewsArticle],
    news_date: Optional[str] = None,
    use_cache: bool = True,
    batch_size: int = 8,
    model: str = FAST_MODEL,
    api_key: Optional[str] = None,
) -> List[CandidateWord]:
    """Extract and deterministically ground crossword CandidateWords from articles."""
    if use_cache and news_date:
        cached = _load_cached_candidates(news_date)
        if cached is not None:
            logger.info("Loaded %d cached candidates for %s.", len(cached), news_date)
            return cached

    if not articles:
        return []

    resolved_key = api_key if api_key is not None else GEMINI_API_KEY
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env or the environment "
            "before running news.extractor.extract_candidates."
        )

    client = genai.Client(api_key=resolved_key)
    deduped: Dict[str, CandidateWord] = {}
    body_lengths: Dict[str, int] = {}

    for start in range(0, len(articles), batch_size):
        batch = articles[start : start + batch_size]
        prompt = _build_batch_prompt(batch)
        result = _call_gemini_with_retry(client, model=model, prompt=prompt)

        for raw in result.candidates:
            if not (0 <= raw.article_index < len(batch)):
                continue

            answer = raw.answer.strip().upper()
            if not _ANSWER_RE.match(answer):
                logger.info(
                    "Skipping invalid candidate answer %r (does not match %s)",
                    raw.answer,
                    _ANSWER_RE.pattern,
                )
                continue

            article = batch[raw.article_index]
            grounded_snippet = _verify_grounding(answer, article)
            if grounded_snippet is None:
                logger.debug(
                    "Rejected ungrounded candidate '%s' for article '%s'",
                    answer,
                    article.title,
                )
                continue

            # Always use the deterministically grounded snippet and true article topic.
            snippet = grounded_snippet

            candidate = CandidateWord(
                answer=answer,
                topic=article.topic,
                familiarity=raw.familiarity,
                source_article=ArticleSource(
                    title=article.title,
                    url=article.url,
                    published_date=article.published_date,
                ),
                context_snippet=snippet,
            )

            art_body_len = len(article.body or "")
            existing = deduped.get(answer)
            if existing is None or (
                (candidate.familiarity, art_body_len)
                > (existing.familiarity, body_lengths.get(answer, 0))
            ):
                deduped[answer] = candidate
                body_lengths[answer] = art_body_len

    candidates = sorted(
        deduped.values(),
        key=lambda c: (-c.familiarity, c.answer),
    )

    if news_date and candidates:
        _save_cached_candidates(news_date, candidates)
        logger.info(
            "Cached %d grounded candidates for %s at %s",
            len(candidates),
            news_date,
            _candidates_cache_path(news_date),
        )

    return candidates
