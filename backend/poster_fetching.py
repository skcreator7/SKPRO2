import asyncio
import re
from datetime import datetime
from typing import Dict, Any, List, Optional
from enum import Enum
import aiohttp
import json
import logging

logger = logging.getLogger(__name__)

TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w780"

# ⚠️ IMPORTANT: ImgBB page URL direct image URL nahi hai.
# ImgBB page kholke right-click -> "Copy image address" karo,
# woh URL (https://i.ibb.co/xxxx/xxxx.jpg) yahan daalo.
CUSTOM_POSTER_URL = "https://ibb.co/nNtb5NjS"

CACHE_TTL = 3600  # 1 hour


class PosterSource(Enum):
    TMDB = "tmdb"
    CUSTOM = "custom"
    NONE = "none"


class PosterFetcher:
    def __init__(self, config, redis=None):
        self.config = config
        self.redis = redis

        # TMDB keys only (8 keys rotate)
        self.tmdb_keys = [
            'ae4bd1b6fce2a5648671bfc171d15ba4',
            '257654f35e3dff105574f97fb4b97035',
            '2f4038e83265214a0dcd6ec2eb3276f5',
            '9e43f45f94705cc8e1d5a0400d19a7b7',
            'af6887753365e14160254ac7f4345dd2',
            '06f10fc8741a672af455421c239a1ffc',
            'fb7bb23f03b6994dafc674c074d01761',
            '09ad8ace66eec34302943272db0e8d2c',
        ]
        self._tmdb_key_index = 0

        self.poster_cache: Dict[str, tuple] = {}
        self.http_session: Optional[aiohttp.ClientSession] = None
        self.lock = asyncio.Lock()

        self.stats = {
            "tmdb": 0,
            "custom": 0,
            "cache_hits": 0,
        }

    async def get_http_session(self):
        async with self.lock:
            if not self.http_session or self.http_session.closed:
                self.http_session = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=10),
                    headers={
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                                      "Chrome/120.0.0.0 Safari/537.36"
                    },
                )
                logger.info("✅ HTTP session created")
            return self.http_session

    async def redis_get(self, key: str):
        if not self.redis:
            return None
        try:
            data = await self.redis.get(key)
            if data:
                self.stats["cache_hits"] += 1
                return json.loads(data)
        except Exception:
            pass
        return None

    async def redis_set(self, key: str, value: Dict[str, Any]):
        if not self.redis:
            return
        try:
            await self.redis.setex(key, CACHE_TTL, json.dumps(value))
        except Exception:
            pass

    def normalize_poster(self, poster: Dict[str, Any], title: str) -> Dict[str, Any]:
        return {
            "poster_url": poster.get("poster_url", ""),
            "source": poster.get("source", PosterSource.NONE.value),
            "title": poster.get("title", title),
            "year": poster.get("year", ""),
            "rating": poster.get("rating", "0.0"),
        }

    def clean_title(self, title: str) -> str:
        """Remove quality/tags for better TMDB match."""
        if not title:
            return ""
        return re.sub(
            r"\(.*?\)|\[.*?\]|\b(480p|720p|1080p|2160p|4K|HDTC|WEB-DL|WEBRip|"
            r"BluRay|HEVC|x265|Hindi|Dubbed|Dual Audio|Full Movie|ORG)\b",
            " ",
            title,
            flags=re.IGNORECASE,
        ).strip()

    async def fetch_from_tmdb(self, title: str):
        """Search TMDB (movie first, then tv) with key rotation."""
        session = await self.get_http_session()
        query = self.clean_title(title) or title

        for attempt in range(len(self.tmdb_keys)):
            key = self.tmdb_keys[(self._tmdb_key_index + attempt) % len(self.tmdb_keys)]
            if not key:
                continue
            try:
                # Try movie first
                async with session.get(
                    "https://api.themoviedb.org/3/search/movie",
                    params={"api_key": key, "query": query, "include_adult": "false"},
                ) as r:
                    if r.status == 200:
                        data = await r.json()
                        results = data.get("results") or []
                        if results:
                            m = results[0]
                            poster_path = m.get("poster_path") or m.get("backdrop_path")
                            if poster_path:
                                self._tmdb_key_index = (
                                    self._tmdb_key_index + attempt
                                ) % len(self.tmdb_keys)
                                self.stats["tmdb"] += 1
                                return {
                                    "poster_url": f"{TMDB_IMAGE_BASE}{poster_path}",
                                    "source": PosterSource.TMDB.value,
                                    "rating": str(m.get("vote_average", "0.0")),
                                    "year": (m.get("release_date") or "")[:4],
                                    "title": m.get("title", title),
                                }

                # Try TV if movie had no result
                async with session.get(
                    "https://api.themoviedb.org/3/search/tv",
                    params={"api_key": key, "query": query, "include_adult": "false"},
                ) as r:
                    if r.status == 200:
                        data = await r.json()
                        results = data.get("results") or []
                        if results:
                            t = results[0]
                            poster_path = t.get("poster_path") or t.get("backdrop_path")
                            if poster_path:
                                self._tmdb_key_index = (
                                    self._tmdb_key_index + attempt
                                ) % len(self.tmdb_keys)
                                self.stats["tmdb"] += 1
                                return {
                                    "poster_url": f"{TMDB_IMAGE_BASE}{poster_path}",
                                    "source": PosterSource.TMDB.value,
                                    "rating": str(t.get("vote_average", "0.0")),
                                    "year": (t.get("first_air_date") or "")[:4],
                                    "title": t.get("name", title),
                                }
            except Exception as e:
                logger.debug(f"TMDB key #{attempt} error: {e}")
                continue

        return None

    def get_custom_poster(self, title: str) -> Optional[Dict[str, Any]]:
        """Return custom fallback poster if configured."""
        if CUSTOM_POSTER_URL and CUSTOM_POSTER_URL.startswith("http"):
            self.stats["custom"] += 1
            return {
                "poster_url": CUSTOM_POSTER_URL,
                "source": PosterSource.CUSTOM.value,
                "title": title,
                "year": "",
                "rating": "0.0",
            }
        return None

    async def fetch_poster(self, title: str) -> Dict[str, Any]:
        """Get poster: TMDB first, then custom fallback, then empty."""
        key = f"poster:{title.lower().strip()}"

        cached = await self.redis_get(key)
        if cached:
            return cached

        if key in self.poster_cache:
            data, ts = self.poster_cache[key]
            if (datetime.now() - ts).seconds < CACHE_TTL:
                self.stats["cache_hits"] += 1
                return data

        # 1) TMDB
        tmdb_result = await self.fetch_from_tmdb(title)
        if tmdb_result and tmdb_result.get("poster_url", "").startswith("http"):
            normalized = self.normalize_poster(tmdb_result, title)
            self.poster_cache[key] = (normalized, datetime.now())
            await self.redis_set(key, normalized)
            return normalized

        # 2) Custom fallback
        custom_result = self.get_custom_poster(title)
        if custom_result:
            normalized = self.normalize_poster(custom_result, title)
            self.poster_cache[key] = (normalized, datetime.now())
            await self.redis_set(key, normalized)
            return normalized

        # 3) Empty (no fallback configured)
        empty_poster = {
            "poster_url": "",
            "source": PosterSource.NONE.value,
            "title": title,
            "year": "",
            "rating": "0.0",
        }
        self.poster_cache[key] = (empty_poster, datetime.now())
        await self.redis_set(key, empty_poster)
        return empty_poster

    async def fetch_batch_posters(self, titles: List[str]) -> Dict[str, Dict]:
        posters = await asyncio.gather(*(self.fetch_poster(t) for t in titles))
        return dict(zip(titles, posters))

    async def close(self):
        """Close HTTP session"""
        if self.http_session and not self.http_session.closed:
            await self.http_session.close()
            logger.info("✅ HTTP session closed")

    def get_stats(self):
        """Get poster fetcher statistics"""
        return self.stats
