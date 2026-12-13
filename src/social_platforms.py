"""Multi-platform social media discovery (public URLs, X API v2, and exported archives)."""

from io import BytesIO
from pathlib import Path
from typing import Callable, List, Optional
import hashlib
import re
import tempfile
import zipfile

from PIL import Image
import numpy as np
import requests
import yt_dlp

from src.face_matcher import FaceMatcher
from src.rate_limiter import consume_serper_quota
from src.scanner import (
    TimestampAppearance,
    VideoScanResult,
    annotate_face,
    scan_video_file,
)
from src.youtube_client import VideoCandidate, _detect_js_runtimes


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".webm", ".mkv", ".m4v"}

PLATFORM_DOMAINS = {
    "Instagram": "instagram.com",
    "X (Twitter)": "x.com",
    "TikTok": "tiktok.com",
    "Reddit": "reddit.com",
    "Facebook": "facebook.com",
    "Vimeo": "vimeo.com",
}


def _is_scannable_social_post_url(url: str) -> bool:
    """Return True for direct post/reel/video/image URLs, False for profiles/hashtags."""
    lowered = url.lower().split("?")[0]
    if any(lowered.endswith(ext) for ext in _IMAGE_EXTS | _VIDEO_EXTS):
        return True
    if "instagram.com" in lowered:
        return any(seg in lowered for seg in ("/p/", "/reel/", "/reels/", "/tv/"))
    if "x.com" in lowered or "twitter.com" in lowered:
        return "/status/" in lowered
    if "tiktok.com" in lowered:
        return "/video/" in lowered or "/photo/" in lowered
    if "reddit.com" in lowered:
        return "/comments/" in lowered
    return True


def _extract_og_image(url: str) -> Optional[str]:
    """Best-effort extraction of og:image / twitter:image for photo-only posts."""
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        if not resp.ok:
            return None
        match = re.search(
            r'<meta[^>]+(?:property=["\']og:image["\']|name=["\']twitter:image["\'])[^>]+content=["\']([^"\']+)["\']',
            resp.text,
            re.IGNORECASE,
        )
        return match.group(1) if match else None
    except Exception:
        return None


def detect_platform(url: str) -> str:
    """Identify the social media platform from a URL."""
    lowered = url.lower()
    if "youtube.com" in lowered or "youtu.be" in lowered:
        return "YouTube"
    if "x.com" in lowered or "twitter.com" in lowered:
        return "X (Twitter)"
    if "instagram.com" in lowered:
        return "Instagram"
    if "tiktok.com" in lowered:
        return "TikTok"
    if "reddit.com" in lowered or "redd.it" in lowered:
        return "Reddit"
    if "facebook.com" in lowered or "fb.watch" in lowered:
        return "Facebook"
    if "twitch.tv" in lowered:
        return "Twitch"
    if "vimeo.com" in lowered:
        return "Vimeo"
    return "Web / Social"


def discover_multi_platform_urls(
    urls_text: str,
    max_results: int = 50,
    max_duration_seconds: Optional[int] = None,
) -> List[VideoCandidate]:
    """Resolve public URLs from X, Instagram, TikTok, Reddit, YouTube, Vimeo, etc."""
    raw_urls = [
        line.strip()
        for line in re.split(r"[\n,]+", urls_text.strip())
        if line.strip()
    ]
    if not raw_urls:
        return []

    js_runtimes = _detect_js_runtimes()
    ydl_opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    if js_runtimes:
        ydl_opts["js_runtimes"] = js_runtimes
        ydl_opts["remote_components"] = ["ejs:github"]

    candidates: List[VideoCandidate] = []
    seen: set[str] = set()

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        for url in raw_urls[:max_results]:
            platform = detect_platform(url)
            clean_path = url.split("?")[0].lower()
            if any(clean_path.endswith(ext) for ext in _IMAGE_EXTS):
                cid = hashlib.sha256(url.encode("utf-8")).hexdigest()[:11]
                if cid not in seen:
                    seen.add(cid)
                    candidates.append(
                        VideoCandidate(
                            video_id=cid,
                            title=Path(clean_path).name or "Image Post",
                            url=url,
                            channel=platform,
                            duration_seconds=None,
                            thumbnail_url=url,
                            content_type="post_image",
                            platform=platform,
                        )
                    )
                continue

            try:
                info = ydl.extract_info(url, download=False)
                entries = info.get("entries") if isinstance(info, dict) and info.get("entries") else [info]
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    dur = entry.get("duration")
                    if max_duration_seconds and dur is not None and int(dur) > max_duration_seconds:
                        continue
                    vid = str(entry.get("id") or hashlib.sha256(url.encode("utf-8")).hexdigest()[:11])
                    if vid in seen:
                        continue
                    seen.add(vid)
                    item_url = str(entry.get("webpage_url") or url)
                    candidates.append(
                        VideoCandidate(
                            video_id=vid,
                            title=str(entry.get("title") or f"{platform} Post"),
                            url=item_url,
                            channel=str(entry.get("uploader") or entry.get("channel") or platform),
                            duration_seconds=int(dur) if dur is not None else None,
                            thumbnail_url=entry.get("thumbnail"),
                            content_type="short" if "/shorts/" in item_url or (dur is not None and dur <= 60) else "video",
                            platform=platform,
                        )
                    )
                    if len(candidates) >= max_results:
                        break
            except Exception as exc:
                err_lower = str(exc).lower()
                is_photo_only = any(
                    msg in err_lower
                    for msg in (
                        "no video in this post",
                        "no video could be found",
                        "no video formats found",
                    )
                )
                og_img = _extract_og_image(url) if is_photo_only else None
                cid = hashlib.sha256(url.encode("utf-8")).hexdigest()[:11]
                if cid not in seen:
                    seen.add(cid)
                    if og_img:
                        candidates.append(
                            VideoCandidate(
                                video_id=cid,
                                title=f"{platform} Photo Post",
                                url=url,
                                channel=platform,
                                duration_seconds=None,
                                thumbnail_url=og_img,
                                content_type="post_image",
                                platform=platform,
                            )
                        )
                    elif not is_photo_only:
                        candidates.append(
                            VideoCandidate(
                                video_id=cid,
                                title=f"{platform} URL",
                                url=url,
                                channel=platform,
                                duration_seconds=None,
                                thumbnail_url=None,
                                content_type="video",
                                platform=platform,
                            )
                        )
    return candidates


def search_social_via_serper(
    query: str,
    platforms: List[str],
    api_key: str,
    max_results: int = 10,
    max_duration_seconds: Optional[int] = None,
) -> List[VideoCandidate]:
    """Search public posts/videos across selected social apps via Serper (free-tier safe)."""
    if not query.strip() or not api_key.strip():
        return []

    selected = [p for p in platforms if p in PLATFORM_DOMAINS] or list(PLATFORM_DOMAINS.keys())
    platform_hints = {
        "Instagram": "instagram",
        "X (Twitter)": "twitter",
        "TikTok": "tiktok",
        "Reddit": "reddit",
        "Facebook": "facebook",
        "Vimeo": "vimeo",
    }
    allowed_domains = {
        *(PLATFORM_DOMAINS[p] for p in selected),
        *(("twitter.com",) if "X (Twitter)" in selected else ()),
    }

    discovered_urls: List[str] = []
    seen_urls: set[str] = set()
    per_platform = max(5, min(20, max_results))

    for plat in selected:
        if len(discovered_urls) >= max_results:
            break
        hint = platform_hints.get(plat, plat.lower())
        # Avoid `site:` operator because Serper free accounts reject `site:` queries.
        plain_query = f"{query.strip()} {hint}"
        consume_serper_quota(1)
        resp = requests.post(
            "https://google.serper.dev/search",
            headers={
                "X-API-KEY": api_key.strip(),
                "Content-Type": "application/json",
            },
            json={"q": plain_query, "num": per_platform},
            timeout=20,
        )
        if not resp.ok:
            try:
                err_detail = resp.json().get("message", resp.text)
            except Exception:
                err_detail = resp.text
            raise RuntimeError(f"Serper HTTP {resp.status_code}: {err_detail}")

        for item in resp.json().get("organic", []):
            link = item.get("link")
            if not link or link in seen_urls:
                continue
            lowered = link.lower()
            if any(dom in lowered for dom in allowed_domains) and _is_scannable_social_post_url(link):
                seen_urls.add(link)
                discovered_urls.append(link)
                if len(discovered_urls) >= max_results:
                    break

        # Always query Serper Images too so photo posts on Instagram/X/TikTok are discovered directly.
        try:
            consume_serper_quota(1)
            img_resp = requests.post(
                "https://google.serper.dev/images",
                headers={
                    "X-API-KEY": api_key.strip(),
                    "Content-Type": "application/json",
                },
                json={"q": plain_query, "num": per_platform},
                timeout=15,
            )
            if img_resp.ok:
                for item in img_resp.json().get("images", []):
                    if len(discovered_urls) >= max_results:
                        break
                    img_url = item.get("imageUrl") or item.get("thumbnailUrl")
                    src_link = item.get("link", "").lower()
                    if (
                        img_url
                        and img_url not in seen_urls
                        and any(dom in src_link for dom in allowed_domains)
                    ):
                        seen_urls.add(img_url)
                        discovered_urls.append(img_url)
        except Exception:
            pass

    if not discovered_urls:
        return []

    return discover_multi_platform_urls(
        "\n".join(discovered_urls),
        max_results=max_results,
        max_duration_seconds=max_duration_seconds,
    )


def search_social_via_google_cse(
    query: str,
    platforms: List[str],
    api_key: str,
    cx: str,
    max_results: int = 10,
    max_duration_seconds: Optional[int] = None,
) -> List[VideoCandidate]:
    """Search public posts/videos across selected social apps via Google Custom Search API."""
    if not query.strip() or not api_key.strip() or not cx.strip():
        return []

    domains = [PLATFORM_DOMAINS[p] for p in platforms if p in PLATFORM_DOMAINS]
    if not domains:
        domains = list(PLATFORM_DOMAINS.values())

    site_filter = " OR ".join(f"site:{d}" for d in domains)
    full_query = f"({query.strip()}) ({site_filter})"

    discovered_urls: List[str] = []
    start_idx = 1
    while len(discovered_urls) < max_results and start_idx <= 91:
        num = min(10, max_results - len(discovered_urls))
        resp = requests.get(
            "https://www.googleapis.com/customsearch/v1",
            params={
                "key": api_key.strip(),
                "cx": cx.strip(),
                "q": full_query,
                "num": num,
                "start": start_idx,
            },
            timeout=20,
        )
        if not resp.ok:
            try:
                err_detail = resp.json().get("error", {}).get("message", resp.text)
            except Exception:
                err_detail = resp.text
            raise RuntimeError(f"Google CSE HTTP {resp.status_code}: {err_detail}")
        items = resp.json().get("items", [])
        if not items:
            break
        for item in items:
            link = item.get("link")
            if link:
                discovered_urls.append(link)
        start_idx += len(items)

    if not discovered_urls:
        return []

    return discover_multi_platform_urls(
        "\n".join(discovered_urls),
        max_results=max_results,
        max_duration_seconds=max_duration_seconds,
    )


def search_x_recent_media(
    query: str,
    bearer_token: str,
    max_results: int = 20,
) -> List[VideoCandidate]:
    """Search recent public X (Twitter) posts with photo or video media via X API v2."""
    if not query.strip() or not bearer_token.strip():
        return []

    resp = requests.get(
        "https://api.twitter.com/2/tweets/search/recent",
        headers={"Authorization": f"Bearer {bearer_token.strip()}"},
        params={
            "query": f"({query.strip()}) has:media -is:retweet",
            "max_results": min(max(10, max_results), 100),
            "tweet.fields": "author_id,created_at,text",
            "expansions": "attachments.media_keys,author_id",
            "media.fields": "url,preview_image_url,type,variants",
            "user.fields": "username,name",
        },
        timeout=20,
    )
    resp.raise_for_status()
    payload = resp.json()

    includes = payload.get("includes", {})
    media_map = {m["media_key"]: m for m in includes.get("media", []) if "media_key" in m}
    user_map = {u["id"]: u for u in includes.get("users", []) if "id" in u}

    candidates: List[VideoCandidate] = []
    for tweet in payload.get("data", []):
        tweet_id = tweet.get("id", "")
        author = user_map.get(tweet.get("author_id", ""), {})
        username = author.get("username", "unknown")
        tweet_url = f"https://x.com/{username}/status/{tweet_id}"
        title = (tweet.get("text") or "X Post").replace("\n", " ")[:120]

        for idx, mkey in enumerate(tweet.get("attachments", {}).get("media_keys", [])):
            media = media_map.get(mkey)
            if not media:
                continue
            mtype = media.get("type")
            if mtype == "photo" and media.get("url"):
                candidates.append(
                    VideoCandidate(
                        video_id=f"{tweet_id}_{idx}",
                        title=title,
                        url=tweet_url,
                        channel=f"@{username}",
                        duration_seconds=None,
                        thumbnail_url=media["url"],
                        content_type="post_image",
                        platform="X (Twitter)",
                    )
                )
            elif mtype in ("video", "animated_gif"):
                candidates.append(
                    VideoCandidate(
                        video_id=f"{tweet_id}_{idx}",
                        title=title,
                        url=tweet_url,
                        channel=f"@{username}",
                        duration_seconds=None,
                        thumbnail_url=media.get("preview_image_url"),
                        content_type="video",
                        platform="X (Twitter)",
                    )
                )
            if len(candidates) >= max_results:
                return candidates

    return candidates


def scan_local_media_files(
    uploaded_files: list,
    matcher: FaceMatcher,
    reference_embeddings: np.ndarray,
    threshold: float = 0.62,
    sample_interval_sec: float = 2.0,
    max_video_seconds: Optional[int] = None,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> List[VideoScanResult]:
    """Scan uploaded social media images, videos, or exported .zip archives."""
    results: List[VideoScanResult] = []

    with tempfile.TemporaryDirectory(prefix="social_archive_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        media_paths: List[tuple[Path, str]] = []

        for uf in uploaded_files:
            name = Path(uf.name).name
            dest = tmp_root / name
            dest.write_bytes(uf.getbuffer())

            if dest.suffix.lower() == ".zip":
                with zipfile.ZipFile(dest, "r") as zf:
                    for member in zf.namelist():
                        member_path = Path(member)
                        if member_path.name.startswith(".") or "__MACOSX" in member_path.parts:
                            continue
                        ext = member_path.suffix.lower()
                        if ext in _IMAGE_EXTS or ext in _VIDEO_EXTS:
                            extracted = tmp_root / f"arc_{len(media_paths)}_{member_path.name}"
                            extracted.write_bytes(zf.read(member))
                            media_paths.append((extracted, member))
            else:
                ext = dest.suffix.lower()
                if ext in _IMAGE_EXTS or ext in _VIDEO_EXTS:
                    media_paths.append((dest, name))

        total = len(media_paths)
        for idx, (file_path, display_name) in enumerate(media_paths):
            if progress_callback:
                progress_callback(idx, total, f"Scanning archive item: {display_name}")

            ext = file_path.suffix.lower()
            cid = hashlib.sha256(display_name.encode("utf-8")).hexdigest()[:11]
            cand = VideoCandidate(
                video_id=cid,
                title=display_name,
                url=f"file://{display_name}",
                channel="Uploaded Archive / Media",
                duration_seconds=None,
                thumbnail_url=None,
                content_type="post_image" if ext in _IMAGE_EXTS else "video",
                platform="Archive / Local Media",
            )

            if ext in _IMAGE_EXTS:
                try:
                    img = Image.open(file_path).convert("RGB")
                    matches = matcher.match_image(
                        img, reference_embeddings, similarity_threshold=threshold
                    )
                    appearances: List[TimestampAppearance] = []
                    thumb_match = matches[0] if matches else None
                    if thumb_match is not None:
                        appearances.append(
                            TimestampAppearance(
                                timestamp_seconds=0.0,
                                similarity=thumb_match.similarity,
                                preview_image=annotate_face(img, thumb_match.bbox, thumb_match.similarity),
                                bbox=thumb_match.bbox,
                            )
                        )
                    results.append(
                        VideoScanResult(
                            candidate=cand,
                            thumbnail_match=thumb_match,
                            appearances=appearances,
                        )
                    )
                except Exception as exc:
                    results.append(VideoScanResult(candidate=cand, error=str(exc)))
            else:
                try:
                    appearances = scan_video_file(
                        file_path,
                        matcher=matcher,
                        reference_embeddings=reference_embeddings,
                        sample_interval_sec=sample_interval_sec,
                        threshold=threshold,
                        max_duration_sec=float(max_video_seconds) if max_video_seconds else None,
                    )
                    results.append(VideoScanResult(candidate=cand, appearances=appearances))
                except Exception as exc:
                    results.append(VideoScanResult(candidate=cand, error=str(exc)))

        if progress_callback:
            progress_callback(total, total, "Archive scan complete")

    results.sort(key=lambda item: (item.matched, item.best_similarity), reverse=True)
    return results
