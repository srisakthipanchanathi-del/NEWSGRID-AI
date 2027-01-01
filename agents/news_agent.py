"""High-level NewsAgent orchestrating fetching, extraction, and ranking."""

from typing import List, Optional

from config import FAST_MODEL
from models.contracts import CandidateWord, NewsArticle, StrategyState
from news.candidate_selector import select_candidates
from news.extractor import extract_candidates
from news.fetcher import fetch_news_for_date


class NewsAgent:
    """Coordinates daily news ingestion, candidate extraction, and selection."""

    def __init__(
        self,
        model: str = FAST_MODEL,
        max_per_topic: int = 12,
        pool_size: int = 28,
        min_per_core_topic: int = 4,
        tz_name: str = "UTC",
        fetch_full_body: bool = True,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.max_per_topic = max_per_topic
        self.pool_size = pool_size
        self.min_per_core_topic = min_per_core_topic
        self.tz_name = tz_name
        self.fetch_full_body = fetch_full_body
        self.api_key = api_key

    def get_daily_corpus(
        self,
        news_date: str,
        use_cache: bool = True,
    ) -> List[NewsArticle]:
        """Fetch or load the strictly date-filtered corpus for ``news_date``."""
        return fetch_news_for_date(
            news_date=news_date,
            use_cache=use_cache,
            max_per_topic=self.max_per_topic,
            tz_name=self.tz_name,
            fetch_full_body=self.fetch_full_body,
        )

    def get_ranked_candidates(
        self,
        news_date: str,
        strategy: StrategyState,
        use_cache: bool = True,
        articles: Optional[List[NewsArticle]] = None,
    ) -> List[CandidateWord]:
        """Run corpus fetch (if not supplied) -> LLM extraction -> deterministic ranking."""
        corpus = (
            articles
            if articles is not None
            else self.get_daily_corpus(news_date=news_date, use_cache=use_cache)
        )
        candidates = extract_candidates(
            articles=corpus,
            news_date=news_date,
            use_cache=use_cache,
            model=self.model,
            api_key=self.api_key,
        )
        return select_candidates(
            candidates=candidates,
            strategy=strategy,
            pool_size=self.pool_size,
            min_per_core_topic=self.min_per_core_topic,
        )
