"""Guardian API news fetcher for real past-date full-body articles with caching."""

import json
import logging
import os
import re
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple
from urllib.parse import urlsplit, urlunsplit

import requests

from config import ALLOWED_TOPICS, CACHE_DIR, GUARDIAN_API_KEY
from models.contracts import NewsArticle
from models.schemas import Topic

logger = logging.getLogger(__name__)

GUARDIAN_SEARCH_URL = "https://content.guardianapis.com/search"
API_TIMEOUT: Tuple[int, int] = (8, 20)
PAGE_SIZE = 50

GUARDIAN_SECTIONS: Dict[Topic, str] = {
    "sports": "sport|football",
    "entertainment": "film|music|culture",
    "current_affairs": "politics|business|technology|world",
}

_TITLE_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def _is_valid_http_url(url: Optional[str]) -> bool:
    if not url:
        return False
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def _canonical_url(url: str) -> str:
    parts = urlsplit(url.strip())
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip("/"), "", ""))


def _normalize_title_key(title: str) -> str:
    return _TITLE_CLEAN_RE.sub(" ", title.lower()).strip()


def _cache_path(news_date: str) -> Path:
    return CACHE_DIR / f"{news_date}.json"


def _load_cached_articles(news_date: str) -> Optional[List[NewsArticle]]:
    path = _cache_path(news_date)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        articles = [NewsArticle.model_validate(item) for item in raw]
        return [
            a
            for a in articles
            if a.published_date == news_date
            and _is_valid_http_url(a.url)
            and a.topic in ALLOWED_TOPICS
        ]
    except Exception as exc:
        logger.warning("Failed to load article cache %s: %s", path, exc)
        return None


def _save_cached_articles(news_date: str, articles: List[NewsArticle]) -> None:
    path = _cache_path(news_date)
    payload = [article.model_dump() for article in articles]
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def fetch_news_for_date(
    news_date: str,
    use_cache: bool = True,
    max_per_topic: int = 12,
    tz_name: str = "UTC",
    fetch_full_body: bool = True,
) -> List[NewsArticle]:
    """Fetch real full-body Guardian articles strictly dated ``news_date``."""
    del tz_name, fetch_full_body  # Kept for signature compatibility.
    date.fromisoformat(news_date)

    if use_cache:
        cached = _load_cached_articles(news_date)
        if cached is not None:
            logger.info("Loaded %d cached articles for %s.", len(cached), news_date)
            return cached

    api_key = os.environ.get("GUARDIAN_API_KEY", "") or GUARDIAN_API_KEY
    if not api_key:
        raise RuntimeError(
            "GUARDIAN_API_KEY is not configured. Set GUARDIAN_API_KEY in .env or the "
            "environment before calling fetch_news_for_date."
        )

    session = requests.Session()
    articles: List[NewsArticle] = []
    seen_urls: Set[str] = set()
    seen_titles: Set[str] = set()

    for topic, section_query in GUARDIAN_SECTIONS.items():
        params = {
            "api-key": api_key,
            "section": section_query,
            "show-fields": "bodyText",
            "from-date": news_date,
            "to-date": news_date,
            "page-size": PAGE_SIZE,
            "type": "article",
        }
        resp = session.get(GUARDIAN_SEARCH_URL, params=params, timeout=API_TIMEOUT)
        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("response", {}).get("results", [])

        topic_count = 0
        for item in results:
            if topic_count >= max_per_topic:
                break
            if item.get("type") != "article":
                continue

            pub_date = str(item.get("webPublicationDate", ""))[:10]
            if pub_date != news_date:
                continue

            title = str(item.get("webTitle", "")).strip()
            url = str(item.get("webUrl", "")).strip()
            if not title or not _is_valid_http_url(url):
                continue

            canon_url = _canonical_url(url)
            title_key = _normalize_title_key(title)
            if not title_key or canon_url in seen_urls or title_key in seen_titles:
                continue

            body = str(item.get("fields", {}).get("bodyText", "") or "").strip()
            seen_urls.add(canon_url)
            seen_titles.add(title_key)
            topic_count += 1

            articles.append(
                NewsArticle(
                    title=title,
                    url=url,
                    published_date=news_date,
                    topic=topic,
                    body=body,
                )
            )

        logger.info(
            "Guardian [%s] section=%s -> %d results, %d kept for %s",
            topic,
            section_query,
            len(results),
            topic_count,
            news_date,
        )

    if articles:
        _save_cached_articles(news_date, articles)
        logger.info(
            "Cached %d Guardian articles for %s at %s",
            len(articles),
            news_date,
            _cache_path(news_date),
        )
    else:
        logger.warning("No Guardian articles matched date %s; cache not written.", news_date)

    return articles
