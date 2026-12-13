"""YouTube discovery and resilient media retrieval across videos, Shorts, and posts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import json
import re
import shutil

import requests
import yt_dlp


@dataclass(frozen=True)
class VideoCandidate:
    """Metadata for a YouTube or social media video, Short, or image post to scan."""

    video_id: str
    title: str
    url: str
    channel: str
    duration_seconds: Optional[int]
    thumbnail_url: Optional[str]
    content_type: str = "video"  # "video", "short", or "post_image"
    platform: str = "YouTube"


class RestrictedVideoError(Exception):
    """Raised when a video cannot be scanned due to Private, Members-only, or 18+ restriction."""

    def __init__(self, category: str, message: str) -> None:
        self.category = category
        super().__init__(message)


class DurationExceededError(Exception):
    """Raised when a video's duration exceeds the user's configured maximum."""

    def __init__(self, duration_seconds: int, max_seconds: int) -> None:
        self.duration_seconds = duration_seconds
        self.max_seconds = max_seconds
        super().__init__(
            f"Duration {duration_seconds // 60}m {duration_seconds % 60}s exceeds {max_seconds // 60}m limit"
        )


_VIDEO_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|live/)([A-Za-z0-9_-]{11})")
_VALID_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_ISO_DURATION_RE = re.compile(
    r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$"
)
_CHANNEL_BASE_RE = re.compile(
    r"^(https?://(?:www\.|m\.)?youtube\.com/(?:@[^/?#]+|channel/[^/?#]+|c/[^/?#]+|user/[^/?#]+))"
    r"(?:/(?:videos|shorts|streams|live|posts|community))?/?(?:\?.*)?$",
    re.IGNORECASE,
)


def _detect_js_runtimes() -> Dict[str, dict]:
    """Detect installed JS runtimes (deno, node, bun) for yt-dlp YouTube extraction."""
    runtimes: Dict[str, dict] = {}
    for name in ("deno", "node", "bun"):
        found = shutil.which(name)
        if found:
            runtimes[name] = {"path": found}

    if "node" not in runtimes:
        nvm_nodes = sorted((Path.home() / ".nvm" / "versions" / "node").glob("*/bin/node"))
        if nvm_nodes:
            runtimes["node"] = {"path": str(nvm_nodes[-1])}
    return runtimes


def parse_iso8601_duration(duration_str: str) -> Optional[int]:
    """Convert an ISO-8601 duration (e.g. PT40M12S) to total seconds."""
    match = _ISO_DURATION_RE.match(duration_str.strip())
    if not match:
        return None
    hours = int(match.group(1) or 0)
    minutes = int(match.group(2) or 0)
    seconds = int(match.group(3) or 0)
    return hours * 3600 + minutes * 60 + seconds


def classify_restriction_error(error_text: str) -> Optional[str]:
    """Classify yt-dlp error into Private, Members-only, or Age-restricted (18+), or None."""
    lowered = error_text.lower()
    if "private video" in lowered or "this video is private" in lowered:
        return "Private video"
    if (
        "members-only" in lowered
        or "members only" in lowered
        or "join this channel" in lowered
        or "channel's members" in lowered
    ):
        return "Members-only video"
    if (
        "confirm your age" in lowered
        or "age-restricted" in lowered
        or "age restricted" in lowered
        or "inappropriate for some users" in lowered
    ):
        return "Age-restricted (18+)"
    return None


def extract_video_id(url_or_id: str) -> Optional[str]:
    """Extract an 11-character YouTube video ID from a URL or raw ID."""
    text = url_or_id.strip()
    if _VALID_ID_RE.fullmatch(text):
        return text
    match = _VIDEO_ID_RE.search(text)
    return match.group(1) if match else None


def _fetch_api_durations(video_ids: List[str], api_key: str) -> Dict[str, int]:
    """Batch-fetch video durations in seconds via YouTube Data API v3."""
    durations: Dict[str, int] = {}
    for idx in range(0, len(video_ids), 50):
        chunk = video_ids[idx : idx + 50]
        resp = requests.get(
            "https://www.googleapis.com/youtube/v3/videos",
            params={
                "part": "contentDetails",
                "id": ",".join(chunk),
                "key": api_key,
            },
            timeout=20,
        )
        resp.raise_for_status()
        for item in resp.json().get("items", []):
            vid = item.get("id")
            iso_dur = item.get("contentDetails", {}).get("duration", "")
            parsed = parse_iso8601_duration(iso_dur)
            if vid and parsed is not None:
                durations[vid] = parsed
    return durations


def discover_via_data_api(
    query: str,
    api_key: str,
    max_results: int = 10,
    max_duration_seconds: Optional[int] = None,
) -> List[VideoCandidate]:
    """Search YouTube using the official YouTube Data API v3 with duration filtering."""
    candidates: List[VideoCandidate] = []
    next_page_token: Optional[str] = None

    while len(candidates) < max_results:
        page_size = min(50, max(10, (max_results - len(candidates)) * 2))
        params = {
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": page_size,
            "key": api_key,
        }
        if next_page_token:
            params["pageToken"] = next_page_token

        resp = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params=params,
            timeout=20,
        )
        resp.raise_for_status()
        payload = resp.json()

        raw_items = payload.get("items", [])
        batch_ids = [
            item.get("id", {}).get("videoId")
            for item in raw_items
            if item.get("id", {}).get("videoId")
        ]
        durations = _fetch_api_durations(batch_ids, api_key) if batch_ids else {}

        for item in raw_items:
            video_id = item.get("id", {}).get("videoId")
            snippet = item.get("snippet", {})
            if not video_id:
                continue

            dur_sec = durations.get(video_id)
            if max_duration_seconds and dur_sec is not None and dur_sec > max_duration_seconds:
                continue

            thumbs = snippet.get("thumbnails", {})
            thumb_url = (
                thumbs.get("high", {}).get("url")
                or thumbs.get("medium", {}).get("url")
                or thumbs.get("default", {}).get("url")
            )
            content_type = "short" if dur_sec is not None and dur_sec <= 60 else "video"
            candidates.append(
                VideoCandidate(
                    video_id=video_id,
                    title=snippet.get("title", "Untitled"),
                    url=f"https://www.youtube.com/watch?v={video_id}",
                    channel=snippet.get("channelTitle", "Unknown"),
                    duration_seconds=dur_sec,
                    thumbnail_url=thumb_url,
                    content_type=content_type,
                )
            )
            if len(candidates) >= max_results:
                break

        next_page_token = payload.get("nextPageToken")
        if not next_page_token:
            break

    return candidates


def _entry_to_candidate(entry: dict, default_type: str = "video") -> Optional[VideoCandidate]:
    raw_id = entry.get("id") or ""
    url = entry.get("webpage_url") or entry.get("url") or ""
    video_id = raw_id if _VALID_ID_RE.fullmatch(str(raw_id)) else extract_video_id(str(url))
    if not video_id:
        return None
    if not url or not str(url).startswith("http"):
        url = f"https://www.youtube.com/watch?v={video_id}"
    duration = entry.get("duration")
    content_type = (
        "short"
        if ("/shorts/" in str(url) or default_type == "short" or (duration is not None and duration <= 60))
        else default_type
    )
    return VideoCandidate(
        video_id=video_id,
        title=entry.get("title") or "Untitled",
        url=str(url),
        channel=entry.get("channel") or entry.get("uploader") or "Unknown",
        duration_seconds=int(duration) if duration is not None else None,
        thumbnail_url=entry.get("thumbnail")
        or f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
        content_type=content_type,
    )


def _passes_duration(candidate: VideoCandidate, max_duration_seconds: Optional[int]) -> bool:
    if max_duration_seconds is None or candidate.duration_seconds is None:
        return True
    return candidate.duration_seconds <= max_duration_seconds


def _flatten_entries(
    entries: list,
    max_results: int,
    ydl: yt_dlp.YoutubeDL,
    seen_ids: set,
    max_duration_seconds: Optional[int] = None,
    default_type: str = "video",
) -> List[VideoCandidate]:
    """Recursively expand channel tabs/playlists into video candidates."""
    results: List[VideoCandidate] = []
    for entry in entries:
        if not entry or len(results) >= max_results:
            break

        if entry.get("_type") in ("playlist", "multi_video") or entry.get("ie_key") == "YoutubeTab":
            sub_entries = entry.get("entries")
            if sub_entries is None and entry.get("url"):
                try:
                    sub_info = ydl.extract_info(entry["url"], download=False)
                    sub_entries = sub_info.get("entries") if isinstance(sub_info, dict) else None
                except Exception:
                    sub_entries = None
            if sub_entries:
                needed = max_results - len(results)
                results.extend(
                    _flatten_entries(
                        list(sub_entries),
                        needed,
                        ydl,
                        seen_ids,
                        max_duration_seconds=max_duration_seconds,
                        default_type=default_type,
                    )
                )
            continue

        candidate = _entry_to_candidate(entry, default_type=default_type)
        if (
            candidate
            and candidate.video_id not in seen_ids
            and _passes_duration(candidate, max_duration_seconds)
        ):
            seen_ids.add(candidate.video_id)
            results.append(candidate)

    return results


def _extract_community_post_images(channel_base_url: str, max_posts: int = 10) -> List[VideoCandidate]:
    """Fetch image-only YouTube Community Posts from a channel's /posts page."""
    posts_url = f"{channel_base_url.rstrip('/')}/posts"
    try:
        resp = requests.get(
            posts_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        resp.raise_for_status()
        match = re.search(r"var ytInitialData = (\{.*?\});</script>", resp.text)
        if not match:
            return []
        data = json.loads(match.group(1))
    except Exception:
        return []

    candidates: List[VideoCandidate] = []
    seen_urls: set[str] = set()

    def walk(node: object) -> None:
        if len(candidates) >= max_posts:
            return
        if isinstance(node, dict):
            post_renderer = node.get("backstagePostRenderer")
            if isinstance(post_renderer, dict):
                post_id = post_renderer.get("postId", "")
                author = (
                    post_renderer.get("authorText", {})
                    .get("runs", [{}])[0]
                    .get("text", "Unknown")
                )
                runs = post_renderer.get("contentText", {}).get("runs", [])
                text = "".join(r.get("text", "") for r in runs).strip() or "Community Post"

                attachment = post_renderer.get("backstageAttachment", {})
                images_to_check: List[str] = []

                single_img = attachment.get("backstageImageRenderer", {}).get("image", {}).get("thumbnails", [])
                if single_img:
                    images_to_check.append(single_img[-1].get("url", ""))

                for multi in attachment.get("postMultiImageRenderer", {}).get("images", []):
                    thumbs = multi.get("backstageImageRenderer", {}).get("image", {}).get("thumbnails", [])
                    if thumbs:
                        images_to_check.append(thumbs[-1].get("url", ""))

                for idx, img_url in enumerate(images_to_check):
                    if img_url and img_url not in seen_urls and len(candidates) < max_posts:
                        seen_urls.add(img_url)
                        candidates.append(
                            VideoCandidate(
                                video_id=f"{post_id}_{idx}" if post_id else f"post_{len(candidates)}",
                                title=text[:120],
                                url=f"https://www.youtube.com/post/{post_id}" if post_id else posts_url,
                                channel=author,
                                duration_seconds=None,
                                thumbnail_url=img_url,
                                content_type="post_image",
                            )
                        )
            for val in node.values():
                walk(val)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(data)
    return candidates


def _interleave_lists(lists: List[List[VideoCandidate]], limit: int) -> List[VideoCandidate]:
    """Round-robin merge multiple candidate lists without duplicates."""
    merged: List[VideoCandidate] = []
    seen: set[str] = set()
    idx = 0
    while len(merged) < limit:
        added_any = False
        for bucket in lists:
            if idx < len(bucket):
                added_any = True
                cand = bucket[idx]
                if cand.video_id not in seen:
                    seen.add(cand.video_id)
                    merged.append(cand)
                    if len(merged) >= limit:
                        break
        if not added_any:
            break
        idx += 1
    return merged


def discover_videos(
    source_type: str,
    query_or_url: str,
    max_results: int = 10,
    api_key: Optional[str] = None,
    max_duration_seconds: Optional[int] = None,
    include_shorts: bool = True,
    include_posts: bool = True,
) -> List[VideoCandidate]:
    """Discover YouTube videos, Shorts, and Community Posts within optional duration limits."""
    cleaned = query_or_url.strip()
    if not cleaned:
        return []

    if source_type == "search" and api_key:
        return discover_via_data_api(
            cleaned,
            api_key=api_key,
            max_results=max_results,
            max_duration_seconds=max_duration_seconds,
        )

    js_runtimes = _detect_js_runtimes()
    base_ydl_opts: dict = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
    }
    if js_runtimes:
        base_ydl_opts["js_runtimes"] = js_runtimes
        base_ydl_opts["remote_components"] = ["ejs:github"]

    if source_type == "urls":
        raw_items = [
            line.strip()
            for line in re.split(r"[\n,]+", cleaned)
            if line.strip()
        ]
        candidates: List[VideoCandidate] = []
        seen: set[str] = set()
        with yt_dlp.YoutubeDL(base_ydl_opts) as ydl:
            for item in raw_items[:max_results]:
                try:
                    info = ydl.extract_info(item, download=False)
                    candidate = _entry_to_candidate(info)
                    if (
                        candidate
                        and candidate.video_id not in seen
                        and _passes_duration(candidate, max_duration_seconds)
                    ):
                        seen.add(candidate.video_id)
                        candidates.append(candidate)
                except Exception:
                    vid = extract_video_id(item)
                    if vid and vid not in seen:
                        seen.add(vid)
                        candidates.append(
                            VideoCandidate(
                                video_id=vid,
                                title=vid,
                                url=f"https://www.youtube.com/watch?v={vid}",
                                channel="Unknown",
                                duration_seconds=None,
                                thumbnail_url=f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg",
                            )
                        )
        return candidates

    # For channel URLs, query Videos + Shorts + Posts so Shorts and Posts are checked by default.
    channel_match = _CHANNEL_BASE_RE.match(cleaned) if source_type == "channel" else None
    if channel_match and "list=" not in cleaned:
        base_url = channel_match.group(1)
        fetch_cap = max(max_results * 2, max_results) if max_duration_seconds else max_results
        flat_opts = {
            **base_ydl_opts,
            "extract_flat": "in_playlist",
            "playlistend": fetch_cap,
        }
        buckets: List[List[VideoCandidate]] = []
        with yt_dlp.YoutubeDL(flat_opts) as ydl:
            tabs = [(f"{base_url}/videos", "video")]
            if include_shorts:
                tabs.append((f"{base_url}/shorts", "short"))
            if include_posts:
                tabs.append((f"{base_url}/posts", "video"))

            for tab_url, default_type in tabs:
                try:
                    info = ydl.extract_info(tab_url, download=False)
                    entries = info.get("entries") if isinstance(info, dict) else None
                    if entries:
                        buckets.append(
                            _flatten_entries(
                                list(entries),
                                max_results=max_results,
                                ydl=ydl,
                                seen_ids=set(),
                                max_duration_seconds=max_duration_seconds,
                                default_type=default_type,
                            )
                        )
                except Exception:
                    continue

        if include_posts:
            post_images = _extract_community_post_images(base_url, max_posts=max_results)
            if post_images:
                buckets.append(post_images)

        return _interleave_lists(buckets, limit=max_results)

    # Search query or explicit playlist URL: fetch extra when duration filter is active.
    fetch_count = min(max_results * 3, max_results + 30) if max_duration_seconds else max_results
    target = f"ytsearch{fetch_count}:{cleaned}" if source_type == "search" else cleaned
    flat_opts = {
        **base_ydl_opts,
        "extract_flat": "in_playlist",
        "playlistend": fetch_count,
    }
    with yt_dlp.YoutubeDL(flat_opts) as ydl:
        info = ydl.extract_info(target, download=False)
        entries = info.get("entries") if isinstance(info, dict) else None
        if entries is None:
            candidate = _entry_to_candidate(info) if isinstance(info, dict) else None
            if candidate and _passes_duration(candidate, max_duration_seconds):
                return [candidate]
            return []
        flattened = _flatten_entries(
            list(entries),
            max_results=max_results,
            ydl=ydl,
            seen_ids=set(),
            max_duration_seconds=max_duration_seconds,
        )
        if not include_shorts:
            flattened = [c for c in flattened if c.content_type != "short"]
        return flattened[:max_results]


def download_video_any_format(
    url: str,
    output_dir: Path,
    video_id: str,
    max_duration_seconds: Optional[int] = None,
) -> Path:
    """Download a video using multi-client and multi-format fallbacks (MP4, WebM, HLS, Shorts).

    Raises DurationExceededError if duration exceeds max_duration_seconds.
    Raises RestrictedVideoError only when the video is Private, Members-only, or 18+.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_template = str(output_dir / f"{video_id}.%(ext)s")

    attempts = [
        {
            "format": (
                "bestvideo[ext=mp4][vcodec^=avc1][height<=480]/"
                "bestvideo[ext=mp4][height<=480]/"
                "best[ext=mp4][height<=480]/"
                "bestvideo[height<=480]/"
                "best[height<=480]/"
                "bestvideo/best"
            ),
            "extractor_args": None,
        },
        {
            "format": "bestvideo[height<=720]/best[height<=720]/bestvideo/best/worst",
            "extractor_args": {"youtube": {"player_client": ["android", "ios", "tv", "web"]}},
        },
        {
            "format": "worstvideo/worst/best",
            "extractor_args": {"youtube": {"player_client": ["tv_embedded", "android_vr", "web"]}},
        },
    ]

    last_error: Optional[Exception] = None
    js_runtimes = _detect_js_runtimes()
    for attempt in attempts:
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "format": attempt["format"],
            "outtmpl": out_template,
            "noplaylist": True,
            "retries": 2,
        }
        if js_runtimes:
            ydl_opts["js_runtimes"] = js_runtimes
            ydl_opts["remote_components"] = ["ejs:github"]
        if attempt["extractor_args"]:
            ydl_opts["extractor_args"] = attempt["extractor_args"]

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                if max_duration_seconds is not None:
                    meta = ydl.extract_info(url, download=False)
                    dur = meta.get("duration") if isinstance(meta, dict) else None
                    if dur is not None and int(dur) > max_duration_seconds:
                        raise DurationExceededError(int(dur), max_duration_seconds)

                info = ydl.extract_info(url, download=True)
                downloaded = Path(ydl.prepare_filename(info))
                if downloaded.exists():
                    return downloaded
                matches = list(output_dir.glob(f"{video_id}.*"))
                if matches:
                    return matches[0]
        except DurationExceededError:
            raise
        except Exception as exc:
            restriction = classify_restriction_error(str(exc))
            if restriction:
                raise RestrictedVideoError(restriction, str(exc)) from exc
            last_error = exc

    raise RuntimeError(str(last_error) if last_error else "Unable to download video")
