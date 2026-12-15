"""Movie info + "Kahan dekhein" backend (TMDB only, official platforms only)."""
import json
import os
import time

import aiohttp
from fastapi import FastAPI, HTTPException, Query

TMDB_KEY = os.environ["TMDB_API_KEY"]
REDIS_URL = os.getenv("REDIS_URL", "")
DEFAULT_POSTER = os.getenv("DEFAULT_POSTER", "")  # direct image URL
API = "https://api.themoviedb.org/3"
IMG = "https://image.tmdb.org/t/p/w500"
TTL = 24 * 60 * 60
CREDIT = ("This product uses the TMDB API but is not endorsed or certified "
          "by TMDB. Streaming data: JustWatch.")

app = FastAPI(title="Kahan Dekhein")
memory: dict = {}
redis = None
if REDIS_URL:
    from redis.asyncio import from_url
    redis = from_url(REDIS_URL)


async def tmdb(path: str, **params):
    key = f"tmdb:{path}:{json.dumps(params, sort_keys=True)}"
    if redis:
        hit = await redis.get(key)
        if hit:
            return json.loads(hit)
    elif key in memory and memory[key][0] > time.time():
        return memory[key][1]

    timeout = aiohttp.ClientTimeout(total=10)
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.get(API + path,
                                   params={**params, "api_key": TMDB_KEY}) as r:
                if r.status == 404:
                    raise HTTPException(404, "Movie nahi mili")
                if r.status != 200:
                    raise HTTPException(502, "TMDB error")
                data = await r.json()
    except (aiohttp.ClientError, TimeoutError):
        raise HTTPException(502, "TMDB se connect nahi ho paya")

    if redis:
        await redis.setex(key, TTL, json.dumps(data))
    else:
        memory[key] = (time.time() + TTL, data)
    return data


def card(m: dict) -> dict:
    path = m.get("poster_path")
    return {
        "id": m["id"],
        "title": m.get("title", ""),
        "year": (m.get("release_date") or "")[:4],
        "rating": round(m.get("vote_average") or 0, 1),
        "poster": IMG + path if path else DEFAULT_POSTER,
    }


@app.get("/api/discover")
async def discover(page: int = Query(1, ge=1, le=500), language: str = "hi"):
    """India me official platforms par available popular movies."""
    data = await tmdb(
        "/discover/movie",
        page=page,
        watch_region="IN",
        with_original_language=language,
        with_watch_monetization_types="flatrate|free|ads|rent|buy",
        sort_by="popularity.desc",
    )
    return {"page": page, "total_pages": min(data["total_pages"], 500),
            "results": [card(m) for m in data["results"]], "credit": CREDIT}


@app.get("/api/movie/{movie_id}")
async def movie(movie_id: int):
    m = await tmdb(f"/movie/{movie_id}",
                   append_to_response="videos,watch/providers")
    india = m.get("watch/providers", {}).get("results", {}).get("IN", {})
    trailer = next((v["key"] for v in m.get("videos", {}).get("results", [])
                    if v["site"] == "YouTube" and v["type"] == "Trailer"), None)
    return {
        **card(m),
        "story": m.get("overview", ""),
        "trailer": f"https://www.youtube.com/embed/{trailer}" if trailer else None,
        "watch_on": {kind: [p["provider_name"] for p in india.get(kind, [])]
                     for kind in ("flatrate", "free", "ads", "rent", "buy")},
        "watch_link": india.get("link"),
        "credit": CREDIT,
    }
