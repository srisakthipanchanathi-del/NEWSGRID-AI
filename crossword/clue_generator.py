"""Gemini-powered grounded crossword clue generator with strict anti-leak guard."""

import json
import logging
import random
import re
import time
import unicodedata
from typing import Dict, List, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from config import GEMINI_API_KEY, PRIMARY_MODEL
from crossword.grid_generator import PlacedWord
from models.contracts import StrategyState

logger = logging.getLogger(__name__)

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


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def leaks_answer(answer: str, clue: str) -> bool:
    """Exact accent-aware anti-leak check matching check_puzzle.py."""
    norm_answer = re.sub(r"[^a-z]", "", _strip_accents(answer).lower())
    norm_clue = re.sub(r"[^a-z]", "", _strip_accents(clue).lower())
    return norm_answer in norm_clue


class _ClueItem(BaseModel):
    id: str = Field(min_length=1)
    clue: str = Field(min_length=1)


class _ClueBatchResponse(BaseModel):
    clues: List[_ClueItem] = Field(default_factory=list)


class _SingleClueResponse(BaseModel):
    clue: str = Field(min_length=1)


def _is_retryable_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 502, 503, 504):
        return True
    msg = str(exc).upper()
    return any(token in msg for token in _RETRYABLE_TOKENS)


def _resolve_specificity(strategy: StrategyState, topic: str) -> float:
    """Support either scalar float or per-topic dict clue_specificity."""
    spec_attr = strategy.clue_specificity
    if isinstance(spec_attr, dict):
        value = float(spec_attr.get(topic, 0.5))
    else:
        value = float(spec_attr)
    return max(0.0, min(1.0, value))


def _style_guidance(specificity: float) -> str:
    if specificity <= 0.3:
        return "slightly indirect and clever, avoiding obvious giveaways while staying fair"
    if specificity >= 0.7:
        return "direct, concrete, and accessible, grounded clearly in the news story"
    return "crisp and moderately specific, balancing clarity with crossword challenge"


def _call_with_retry(
    client: genai.Client,
    model: str,
    prompt: str,
    schema: type,
    max_retries: int = 4,
    base_delay: float = 1.5,
) -> object:
    last_exc: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.4,
                    response_mime_type="application/json",
                    response_schema=schema,
                ),
            )
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, schema):
                return parsed
            raw_text = (getattr(response, "text", None) or "").strip()
            return schema.model_validate(json.loads(raw_text))  # type: ignore[attr-defined]
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            delay = base_delay * (2 ** attempt) + random.uniform(0.0, 0.75)
            logger.warning(
                "Gemini clue retryable error (attempt %d/%d): %s. Sleeping %.2fs.",
                attempt + 1,
                max_retries,
                exc,
                delay,
            )
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc


def _build_batch_prompt(
    placed_words: List[PlacedWord],
    strategy: StrategyState,
) -> str:
    sections: List[str] = []
    for pw in placed_words:
        spec = _resolve_specificity(strategy, pw.candidate.topic)
        sections.append(
            f"ID: {pw.id}\n"
            f"ANSWER: {pw.answer} ({len(pw.answer)} letters)\n"
            f"TOPIC: {pw.candidate.topic}\n"
            f"STYLE: specificity={spec:.2f} ({_style_guidance(spec)})\n"
            f"SOURCE TITLE: {pw.candidate.source_article.title}\n"
            f"CONTEXT: {pw.candidate.context_snippet}\n"
        )

    joined = "\n---\n".join(sections)
    return (
        "You are an expert crossword clue writer for NEWSGRID AI.\n"
        "Write one crisp, factually grounded crossword clue (5 to 14 words) for each entry below.\n\n"
        "STRICT NEWS-ONLY CLUE RULES:\n"
        "- Build EVERY clue around a specific event, action, quote, or detail from that entry's CONTEXT.\n"
        "- NEVER write dictionary definitions, trivia facts, or general-knowledge clues "
        "(e.g., never clue DUBLIN as 'Irish capital home to Trinity College' or ALBANIA as 'nation whose capital is Tirana').\n"
        "- A reader who did NOT read that day's news story should find the clue genuinely hard to guess.\n\n"
        "CRITICAL ANTI-LEAK RULE:\n"
        "When all non-letter characters are removed and the clue is lowercased, "
        "the answer MUST NOT appear anywhere inside it as a substring — not even across word boundaries.\n"
        "(Example: if the answer is STAR, 'Last arena show' is FORBIDDEN because 'lastarena' contains 'star'.)\n"
        "Also do not reveal exact letter spelling or anagrams.\n\n"
        f"ENTRIES:\n{joined}"
    )


def _rewrite_leaked_clue(
    client: genai.Client,
    model: str,
    pw: PlacedWord,
    strategy: StrategyState,
    bad_clue: str,
    attempt_num: int,
) -> str:
    spec = _resolve_specificity(strategy, pw.candidate.topic)
    prompt = (
        f"Rewrite this crossword clue because it failed validation (attempt {attempt_num}/3).\n"
        f"ANSWER: {pw.answer} ({len(pw.answer)} letters)\n"
        f"TOPIC: {pw.candidate.topic}\n"
        f"STYLE: specificity={spec:.2f} ({_style_guidance(spec)})\n"
        f"SOURCE TITLE: {pw.candidate.source_article.title}\n"
        f"CONTEXT: {pw.candidate.context_snippet}\n"
        f"REJECTED CLUE: {bad_clue}\n\n"
        "STRICT NEWS-ONLY RULE: Anchor the clue in a specific event, action, quote, or detail from CONTEXT. "
        "NEVER write a dictionary definition, trivia fact, or general-knowledge clue — someone who did not "
        "read that day's story should find it genuinely hard to guess.\n"
        "STRICT ANTI-LEAK RULE: Lowercasing the clue and removing all spaces/punctuation MUST NOT "
        f"contain '{pw.answer.lower()}' anywhere (not even across word boundaries). "
        "Return a single concise, factually accurate clue."
    )
    resp = _call_with_retry(
        client=client,
        model=model,
        prompt=prompt,
        schema=_SingleClueResponse,
    )
    assert isinstance(resp, _SingleClueResponse)
    return resp.clue.strip()


def generate_clues(
    placed_words: List[PlacedWord],
    strategy: StrategyState,
    model: str = PRIMARY_MODEL,
    api_key: Optional[str] = None,
    max_clue_attempts: int = 3,
) -> Dict[str, str]:
    """Generate leak-free, factually grounded clues keyed by word ID."""
    if not placed_words:
        return {}

    resolved_key = api_key if api_key is not None else GEMINI_API_KEY
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env or the environment "
            "before running crossword.clue_generator.generate_clues."
        )

    client = genai.Client(api_key=resolved_key)
    batch_prompt = _build_batch_prompt(placed_words, strategy)
    batch_resp = _call_with_retry(
        client=client,
        model=model,
        prompt=batch_prompt,
        schema=_ClueBatchResponse,
    )
    assert isinstance(batch_resp, _ClueBatchResponse)

    raw_by_id: Dict[str, str] = {
        item.id.strip(): item.clue.strip() for item in batch_resp.clues if item.clue.strip()
    }

    final_clues: Dict[str, str] = {}
    for pw in placed_words:
        clue = raw_by_id.get(pw.id, "")
        attempt = 1

        while (not clue) or leaks_answer(pw.answer, clue):
            if attempt >= max_clue_attempts:
                raise RuntimeError(
                    f"Unable to generate a leak-free clue for word {pw.id} "
                    f"('{pw.answer}') after {max_clue_attempts} attempts. "
                    f"Last candidate clue: {clue!r}"
                )
            attempt += 1
            logger.warning(
                "Clue for %s ('%s') leaked or was empty (%r); retrying (%d/%d).",
                pw.id,
                pw.answer,
                clue,
                attempt,
                max_clue_attempts,
            )
            clue = _rewrite_leaked_clue(
                client=client,
                model=model,
                pw=pw,
                strategy=strategy,
                bad_clue=clue or "<empty>",
                attempt_num=attempt,
            )

        final_clues[pw.id] = clue

    return final_clues
