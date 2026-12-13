"""Modular UI views for YouTube, Multi-Platform & Archive, and Adaptive Research Lab."""

from pathlib import Path
import os
import tempfile
from typing import List, Optional

import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components

from src.adaptive_sampler import (
    SamplingConfig,
    SamplingRunResult,
    run_sampling_engine,
)
from src.dino_game import DINO_GAME_HTML
from src.evaluation import (
    evaluate_run,
    export_appearances_csv,
    export_decision_logs_csv,
    export_experiment_json,
    parse_ground_truth_json,
    run_benchmark_suite,
)
from src.face_matcher import FaceMatcher
from src.rate_limiter import get_serper_quota_status
from src.scanner import VideoScanResult, export_results_json, scan_candidates
from src.snake_game import SNAKE_GAME_HTML
from src.social_platforms import (
    PLATFORM_DOMAINS,
    discover_multi_platform_urls,
    scan_local_media_files,
    search_social_via_serper,
    search_x_recent_media,
)
from src.video_io import inspect_video_file
from src.youtube_client import discover_videos


@st.cache_resource(show_spinner="Initializing face detection & recognition models...")
def get_matcher() -> FaceMatcher:
    return FaceMatcher(device="cpu")


def _render_status_pill(text: str, variant: str = "muted") -> None:
    cls = {
        "match": "sff-pill sff-pill-match",
        "warn": "sff-pill sff-pill-warn",
    }.get(variant, "sff-pill sff-pill-muted")
    st.markdown(f'<div style="text-align:right"><span class="{cls}">{text}</span></div>', unsafe_allow_html=True)


def _render_reference_uploader(key_prefix: str, max_photos: int = 5, label: str = "Reference Photos") -> List[Image.Image]:
    uploaded = st.file_uploader(
        label,
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key=f"{key_prefix}_refs",
    )
    images: List[Image.Image] = []
    if uploaded:
        cols = st.columns(min(5, len(uploaded)))
        for idx, file in enumerate(uploaded[:max_photos]):
            img = Image.open(file).convert("RGB")
            images.append(img)
            with cols[idx]:
                st.image(img, use_container_width=True)
    return images


def _render_wait_game(slot: st.delta_generator.DeltaGenerator, game_choice: str) -> None:
    with slot.container():
        if game_choice == "Snake":
            components.html(SNAKE_GAME_HTML, height=495)
        else:
            components.html(DINO_GAME_HTML, height=380)


def render_media_result_card(result: VideoScanResult) -> None:
    """Render a clean result card for a YouTube or social media item."""
    cand = result.candidate
    type_label = {
        "short": "Short",
        "post_image": "Image Post",
        "video": "Video",
    }.get(cand.content_type, "Video")

    with st.container(border=True):
        c_title, c_badge = st.columns([3, 1])
        with c_title:
            st.markdown(f"**[{cand.title}]({cand.url})**")
            dur = (
                f" · {cand.duration_seconds // 60}m {cand.duration_seconds % 60}s"
                if cand.duration_seconds is not None
                else ""
            )
            st.caption(f"{cand.platform} · {type_label} · {cand.channel}{dur}")
        with c_badge:
            if result.matched:
                _render_status_pill(f"Match {result.best_similarity:.0%}", "match")
            elif result.restriction_reason:
                _render_status_pill(result.restriction_reason, "warn")
            elif result.skipped_reason:
                _render_status_pill("Skipped (Duration)", "muted")
            elif result.error:
                _render_status_pill("Unavailable", "warn")
            else:
                _render_status_pill("No Match", "muted")

        if result.thumbnail_match is not None and cand.content_type != "post_image":
            st.caption(f"Matched in thumbnail ({result.thumbnail_match.similarity:.0%})")

        if result.appearances:
            preview_cols = st.columns(min(4, len(result.appearances)))
            for idx, app in enumerate(result.appearances):
                col = preview_cols[idx % len(preview_cols)]
                ts_int = int(app.timestamp_seconds)
                sep = "&" if "?" in cand.url else "?"
                ts_url = cand.url if cand.content_type == "post_image" else f"{cand.url}{sep}t={ts_int}s"
                caption = (
                    f"Post ({app.similarity:.0%})"
                    if cand.content_type == "post_image"
                    else f"{app.formatted_time} ({app.similarity:.0%})"
                )
                link_label = "Open Post" if cand.content_type == "post_image" else f"Jump to {app.formatted_time}"
                with col:
                    st.image(app.preview_image, caption=caption, use_container_width=True)
                    st.markdown(f"[{link_label}]({ts_url})")

        if result.restriction_reason:
            st.caption(f"Restricted stream: {result.restriction_reason}")
        elif result.skipped_reason:
            st.caption(result.skipped_reason)
        elif result.error:
            st.caption(result.error)


def _render_scan_results_panel(results: List[VideoScanResult], report_filename: str, dl_key: str) -> None:
    matched = [r for r in results if r.matched]
    other = [r for r in results if not r.matched]
    restricted = sum(1 for r in results if r.restriction_reason)
    hits = sum(len(r.appearances) for r in matched)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scanned", len(results))
    m2.metric("Matches", len(matched))
    m3.metric("Total Hits", hits)
    m4.metric("Restricted", restricted)

    st.download_button(
        "Download JSON Report",
        data=export_results_json(results),
        file_name=report_filename,
        mime="application/json",
        key=dl_key,
    )

    if matched:
        st.markdown("#### Matched Results")
        for res in matched:
            render_media_result_card(res)
    else:
        st.info("No matches found above the current threshold.")

    if other:
        with st.expander(f"Other Scanned Items ({len(other)})"):
            for res in other:
                render_media_result_card(res)


def render_youtube_view() -> None:
    """Clean 2-column YouTube scanner workspace."""
    left, right = st.columns([1.05, 1.95], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Target & Reference")
            ref_images = _render_reference_uploader("yt", max_photos=5, label="Reference Photos (1–5)")

            source_label = st.selectbox(
                "Source Type",
                ["Search Query", "Channel / Playlist URL", "Direct Video URLs"],
                key="yt_source_type",
            )
            source_type = {
                "Search Query": "search",
                "Channel / Playlist URL": "channel",
                "Direct Video URLs": "urls",
            }[source_label]

            if source_type == "urls":
                query_or_url = st.text_area(
                    "Video URLs",
                    placeholder="https://www.youtube.com/watch?v=...\nhttps://youtu.be/...",
                    height=90,
                    key="yt_urls",
                )
            elif source_type == "channel":
                query_or_url = st.text_input(
                    "Channel or Playlist URL",
                    placeholder="https://www.youtube.com/@channelname",
                    key="yt_channel",
                )
            else:
                query_or_url = st.text_input(
                    "Search Query",
                    placeholder="e.g. Tech conference keynote 2026",
                    key="yt_query",
                )

            c1, c2 = st.columns(2)
            max_videos = int(c1.number_input("Items to scan", min_value=1, max_value=500, value=10, step=1, key="yt_max"))
            max_dur_min = int(c2.number_input("Max duration (min, 0=all)", min_value=0, max_value=600, value=40, step=5, key="yt_dur"))

            with st.expander("Scan Options"):
                include_shorts = st.checkbox("Include YouTube Shorts", value=True, key="yt_shorts")
                include_posts = st.checkbox("Include Community Posts", value=True, key="yt_posts")
                scan_frames = st.checkbox("Scan video frames (uncheck for thumbnail-only)", value=True, key="yt_frames")
                threshold = st.slider("Match threshold", 0.40, 0.85, 0.56, 0.01, key="yt_thresh")
                sample_interval = st.slider("Sample interval (s)", 1.0, 10.0, 2.0, 0.5, disabled=not scan_frames, key="yt_interval")
                wait_game = st.selectbox("Wait-time mini-game", ["Dino Runner (Mobile)", "Snake"], key="yt_game")
                api_key = st.text_input("YouTube Data API v3 Key (optional)", value=os.getenv("YOUTUBE_API_KEY", ""), type="password", key="yt_api")

            run_btn = st.button(
                "Start YouTube Scan",
                type="primary",
                use_container_width=True,
                disabled=not (ref_images and query_or_url.strip()),
                key="yt_run",
            )

    with right:
        if not run_btn and "yt_last_results" not in st.session_state:
            with st.container(border=True):
                st.markdown("#### Ready to Scan")
                st.caption(
                    "Upload reference photos and enter a search query, channel URL, or video links on the left. "
                    "Shorts, Community Posts, and duration filtering are active."
                )
            return

        if run_btn:
            matcher = get_matcher()
            ref_embs, valid_cnt = matcher.build_reference_embeddings(ref_images)
            if valid_cnt == 0:
                st.error("No usable face detected in the uploaded reference photos.")
                return

            max_dur_sec: Optional[int] = max_dur_min * 60 if max_dur_min > 0 else None
            prog = st.progress(0.0)
            status_txt = st.empty()
            status_txt.caption(f"Discovering up to {max_videos} YouTube item(s)...")
            game_slot = st.empty()
            _render_wait_game(game_slot, wait_game)

            try:
                candidates = discover_videos(
                    source_type=source_type,
                    query_or_url=query_or_url,
                    max_results=max_videos,
                    api_key=api_key.strip() or None,
                    max_duration_seconds=max_dur_sec,
                    include_shorts=include_shorts,
                    include_posts=include_posts,
                )
            except Exception as exc:
                game_slot.empty()
                st.error(f"Discovery failed: {exc}")
                return

            if not candidates:
                game_slot.empty()
                st.warning("No matching YouTube items found.")
                return

            def on_prog(done: int, total: int, msg: str) -> None:
                prog.progress(min(1.0, done / total if total else 1.0))
                status_txt.caption(f"[{done}/{total}] {msg}")

            results = scan_candidates(
                candidates=candidates,
                matcher=matcher,
                reference_embeddings=ref_embs,
                sample_interval_sec=sample_interval,
                threshold=threshold,
                max_video_seconds=max_dur_sec,
                scan_video_frames=scan_frames,
                progress_callback=on_prog,
            )
            game_slot.empty()
            prog.empty()
            status_txt.empty()
            st.session_state["yt_last_results"] = results

        if "yt_last_results" in st.session_state:
            _render_scan_results_panel(st.session_state["yt_last_results"], "youtube_face_report.json", "yt_dl")


def _get_secret_or_env(name: str) -> str:
    val = os.getenv(name, "")
    if val:
        return val
    try:
        return str(st.secrets.get(name, ""))
    except Exception:
        return ""


def render_multiplatform_view() -> None:
    """Clean 2-column Multi-Platform & Archive workspace."""
    left, right = st.columns([1.05, 1.95], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Platforms & Reference")
            ref_images = _render_reference_uploader("mp", max_photos=5, label="Reference Photos (1–5)")

            mode = st.selectbox(
                "Discovery Mode",
                [
                    "Keyword Search (Serper)",
                    "Public Social URLs",
                    "X (Twitter) API v2",
                    "Exported Archive (.zip / Media)",
                ],
                key="mp_mode",
            )

            urls_input = ""
            serper_query = ""
            serper_plats: List[str] = []
            serper_key = ""
            x_query = ""
            x_token = ""
            archive_files = None

            serper_exhausted = False
            quota_slot = None
            if mode == "Keyword Search (Serper)":
                used, limit, serper_exhausted = get_serper_quota_status()
                serper_query = st.text_input("Keyword Query", placeholder="e.g. Tech keynote 2026", key="mp_sq")
                serper_plats = st.multiselect(
                    "Platforms",
                    list(PLATFORM_DOMAINS.keys()),
                    default=["Instagram", "X (Twitter)", "TikTok", "Reddit"],
                    key="mp_splats",
                )
                serper_key = _get_secret_or_env("SERPER_API_KEY")
                if not serper_key:
                    serper_key = st.text_input(
                        "Serper API Key (serper.dev)",
                        value="",
                        type="password",
                        key="mp_skey",
                    )
                quota_slot = st.empty()
                if serper_exhausted:
                    quota_slot.error(
                        f"Daily social media search limit ({limit:,}/day) reached. "
                        "YouTube Search, Public Social URLs, and Archive scanning remain available."
                    )
                else:
                    quota_slot.caption(
                        f"Daily social search quota: {used:,} / {limit:,} used ({limit - used:,} remaining)"
                    )
            elif mode == "Public Social URLs":
                urls_input = st.text_area(
                    "Post / Reel / Tweet / Image URLs",
                    placeholder="https://www.instagram.com/reel/...\nhttps://x.com/user/status/...",
                    height=100,
                    key="mp_urls",
                )
            elif mode == "X (Twitter) API v2":
                x_query = st.text_input("X Search Query", placeholder="e.g. AI Summit 2026", key="mp_xq")
                x_token = st.text_input("X Bearer Token", value=os.getenv("X_BEARER_TOKEN", ""), type="password", key="mp_xtok")
            else:
                archive_files = st.file_uploader(
                    "Upload .zip Export or Media Files",
                    type=["zip", "jpg", "jpeg", "png", "webp", "mp4", "mov", "avi", "webm", "mkv"],
                    accept_multiple_files=True,
                    key="mp_arch",
                )

            c1, c2 = st.columns(2)
            mp_max = int(c1.number_input("Max items", min_value=1, max_value=500, value=15, step=1, key="mp_max"))
            mp_thresh = c2.slider("Match threshold", 0.40, 0.85, 0.56, 0.01, key="mp_thresh")

            with st.expander("Scan Options"):
                mp_interval = st.slider("Sample interval (s)", 1.0, 10.0, 2.0, 0.5, key="mp_interval")
                mp_game = st.selectbox("Wait-time mini-game", ["Dino Runner (Mobile)", "Snake"], key="mp_game")

            ready = bool(
                ref_images
                and (
                    (mode == "Keyword Search (Serper)" and serper_query.strip() and serper_key.strip() and not serper_exhausted)
                    or (mode == "Public Social URLs" and urls_input.strip())
                    or (mode == "X (Twitter) API v2" and x_query.strip() and x_token.strip())
                    or (mode == "Exported Archive (.zip / Media)" and archive_files)
                )
            )
            run_btn = st.button("Start Social Scan", type="primary", use_container_width=True, disabled=not ready, key="mp_run")

    with right:
        if not run_btn and "mp_last_results" not in st.session_state:
            with st.container(border=True):
                st.markdown("#### Multi-Platform Coverage")
                st.caption(
                    "Search public posts on Instagram, X (Twitter), TikTok, Reddit, Facebook, and Vimeo, "
                    "paste direct URLs, or upload an exported social media .zip archive."
                )
            return

        if run_btn:
            matcher = get_matcher()
            ref_embs, valid_cnt = matcher.build_reference_embeddings(ref_images)
            if valid_cnt == 0:
                st.error("No usable face detected in the uploaded reference photos.")
                return

            prog = st.progress(0.0)
            status_txt = st.empty()
            game_slot = st.empty()
            _render_wait_game(game_slot, mp_game)

            def on_prog(done: int, total: int, msg: str) -> None:
                prog.progress(min(1.0, done / total if total else 1.0))
                status_txt.caption(f"[{done}/{total}] {msg}")

            try:
                if mode == "Exported Archive (.zip / Media)":
                    results = scan_local_media_files(
                        archive_files,
                        matcher=matcher,
                        reference_embeddings=ref_embs,
                        threshold=mp_thresh,
                        sample_interval_sec=mp_interval,
                        progress_callback=on_prog,
                    )
                else:
                    if mode == "Keyword Search (Serper)":
                        status_txt.caption("Searching social platforms via Serper...")
                        candidates = search_social_via_serper(
                            serper_query,
                            platforms=serper_plats,
                            api_key=serper_key,
                            max_results=mp_max,
                        )
                        if quota_slot is not None:
                            u_now, lim_now, ex_now = get_serper_quota_status()
                            if ex_now:
                                quota_slot.error(f"Daily social media search limit ({lim_now:,}/day) reached.")
                            else:
                                quota_slot.caption(
                                    f"Daily social search quota: {u_now:,} / {lim_now:,} used ({lim_now - u_now:,} remaining)"
                                )
                    elif mode == "X (Twitter) API v2":
                        status_txt.caption("Searching X API v2...")
                        candidates = search_x_recent_media(x_query, x_token, max_results=mp_max)
                    else:
                        status_txt.caption("Resolving public URLs...")
                        candidates = discover_multi_platform_urls(urls_input, max_results=mp_max)

                    if not candidates:
                        game_slot.empty()
                        prog.empty()
                        st.warning("No scannable posts or media found.")
                        return

                    results = scan_candidates(
                        candidates=candidates,
                        matcher=matcher,
                        reference_embeddings=ref_embs,
                        sample_interval_sec=mp_interval,
                        threshold=mp_thresh,
                        scan_video_frames=True,
                        progress_callback=on_prog,
                    )
            except Exception as exc:
                game_slot.empty()
                prog.empty()
                st.error(f"Scan failed: {exc}")
                return

            game_slot.empty()
            prog.empty()
            status_txt.empty()
            st.session_state["mp_last_results"] = results

        if "mp_last_results" in st.session_state:
            _render_scan_results_panel(st.session_state["mp_last_results"], "multi_platform_face_report.json", "mp_dl")


def _cleanup_lab_temp_files() -> None:
    tmp_path = st.session_state.pop("lab_video_path", None)
    if tmp_path:
        Path(tmp_path).unlink(missing_ok=True)
    for key in ("lab_last_run", "lab_benchmark_suite"):
        st.session_state.pop(key, None)


def render_research_lab_view() -> None:
    """Clean 2-column Adaptive Video Frame Sampling Research Lab."""
    left, right = st.columns([1.05, 1.95], gap="large")

    with left:
        with st.container(border=True):
            st.markdown("#### Experiment Setup")
            consent_ok = st.checkbox(
                "Participant consented & video is authorised",
                key="lab_consent",
            )
            ref_files = st.file_uploader(
                "Reference Photos (3–10 recommended)",
                type=["png", "jpg", "jpeg", "webp"],
                accept_multiple_files=True,
                key="lab_refs",
            )
            video_file = st.file_uploader(
                "Authorised Video (MP4, MOV, AVI)",
                type=["mp4", "mov", "avi", "webm", "mkv"],
                accept_multiple_files=False,
                key="lab_vid",
            )

            strategy_label = st.selectbox(
                "Sampling Strategy",
                ["Adaptive (Proposed P1)", "Fixed 1s (B1)", "Fixed 2s (B2)", "Fixed 5s (B3)"],
                key="lab_strat",
            )

            with st.expander("Adaptive & Evaluation Parameters"):
                c1, c2, c3 = st.columns(3)
                t_init = c1.number_input("Tinit (s)", 0.5, 15.0, 2.0, 0.5, key="lab_ti")
                t_min = c2.number_input("Tmin (s)", 0.1, 5.0, 0.25, 0.05, key="lab_tmin")
                t_max = c3.number_input("Tmax (s)", 1.0, 30.0, 8.0, 0.5, key="lab_tmax")

                verified_th = st.slider("Verified threshold", 0.45, 0.90, 0.65, 0.01, key="lab_vth")
                candidate_th = st.slider("Candidate threshold", 0.40, 0.85, 0.55, 0.01, key="lab_cth")
                uncertain_th = st.slider("Uncertain threshold", 0.30, 0.75, 0.45, 0.01, key="lab_uth")
                recheck_budget = int(st.number_input("Dense recheck budget", 0, 200, 40, 5, key="lab_bud"))

                use_scene = st.checkbox("Scene-change signal", value=True, key="lab_sc")
                use_recheck = st.checkbox("Dense rechecking", value=True, key="lab_rc")
                use_tracking = st.checkbox("Face tracking", value=True, key="lab_tr")
                include_ablation = st.checkbox("Include A2–A4 ablations in benchmark", value=False, key="lab_abl")

                gt_raw = st.text_area(
                    "Ground-Truth Intervals JSON (optional)",
                    placeholder='[{"start_timestamp": 4.0, "end_timestamp": 9.5}]',
                    height=68,
                    key="lab_gt",
                )

            can_run = bool(consent_ok and ref_files and video_file)
            b1, b2 = st.columns(2)
            run_single = b1.button("Run Strategy", type="primary", use_container_width=True, disabled=not can_run, key="lab_go")
            run_bench = b2.button("Run Benchmark", use_container_width=True, disabled=not can_run, key="lab_bench")

            if st.button("Delete Biometric Data", use_container_width=True, key="lab_del"):
                _cleanup_lab_temp_files()
                st.success("Biometric data and temporary files cleared.")
                st.rerun()

    selected_strategy = {
        "Adaptive (Proposed P1)": "adaptive",
        "Fixed 1s (B1)": "fixed_1s",
        "Fixed 2s (B2)": "fixed_2s",
        "Fixed 5s (B3)": "fixed_5s",
    }[strategy_label]

    config = SamplingConfig.from_strategy(
        selected_strategy,
        initial_interval_sec=float(t_init),
        min_interval_sec=float(t_min),
        max_interval_sec=float(t_max),
        verified_threshold=float(verified_th),
        candidate_threshold=float(candidate_th),
        uncertain_threshold=float(uncertain_th),
        dense_recheck_budget=recheck_budget,
        use_scene_change=use_scene,
        use_dense_recheck=use_recheck,
        use_tracking=use_tracking,
    )

    with right:
        if (run_single or run_bench) and can_run:
            matcher = get_matcher()
            ref_images = [Image.open(f).convert("RGB") for f in ref_files[:10]]
            ref_embs, valid_cnt, reports = matcher.build_reference_embeddings_with_report(ref_images)

            with st.expander(f"Reference Photo Validation ({valid_cnt}/{len(ref_images)} accepted)", expanded=valid_cnt == 0):
                for rep in reports:
                    tag = "Accepted" if rep.accepted else "Rejected"
                    st.caption(
                        f"Photo #{rep.index + 1} [{tag}]: {rep.reason} · "
                        f"prob={rep.detection_prob:.2f}, area={rep.face_area}px², sharpness={rep.sharpness:.1f}"
                    )

            if valid_cnt == 0:
                st.error("No usable faces found in reference photographs.")
                return

            _cleanup_lab_temp_files()
            suffix = Path(video_file.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix="lab_vid_") as tmp:
                tmp.write(video_file.getbuffer())
                tmp_video_path = Path(tmp.name)
            st.session_state["lab_video_path"] = str(tmp_video_path)

            meta = inspect_video_file(tmp_video_path)
            if not meta.is_valid:
                st.error(f"Invalid video file: {meta.error}")
                return

            ground_truth = None
            if gt_raw.strip():
                try:
                    ground_truth = parse_ground_truth_json(gt_raw)
                except Exception as exc:
                    st.warning(f"Invalid ground-truth JSON: {exc}")

            if run_single:
                prog = st.progress(0.0)
                status_lbl = st.empty()

                def on_prog(curr: float, total_dur: float, msg: str) -> None:
                    prog.progress(min(1.0, curr / max(total_dur, 0.01)))
                    status_lbl.caption(f"Analysing {msg} / {total_dur:.1f}s")

                run_res = run_sampling_engine(tmp_video_path, matcher, ref_embs, config, progress_callback=on_prog)
                prog.empty()
                status_lbl.empty()
                st.session_state["lab_last_run"] = (run_res, ground_truth)

            if run_bench:
                with st.spinner("Running B1 (1s), B2 (2s), B3 (5s), and P1 (Adaptive) benchmark..."):
                    suite = run_benchmark_suite(
                        tmp_video_path,
                        matcher,
                        ref_embs,
                        adaptive_config=config,
                        ground_truth=ground_truth,
                        include_ablation=include_ablation,
                    )
                st.session_state["lab_benchmark_suite"] = suite
                st.session_state["lab_last_run"] = (suite["P1: Proposed Adaptive"][0], ground_truth)

        if "lab_last_run" not in st.session_state:
            with st.container(border=True):
                st.markdown("#### Research Workspace")
                st.caption(
                    "Configure consent, reference photos, and an authorised video on the left to run adaptive "
                    "sampling or benchmark against fixed-interval baselines (B1–B3)."
                )
            return

        run_res: SamplingRunResult
        run_res, gt_intervals = st.session_state["lab_last_run"]
        stats = run_res.stats
        meta = run_res.metadata

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Duration", f"{meta.duration_seconds:.1f}s")
        m2.metric("Analysed", stats.frames_analysed)
        m3.metric("Skipped", stats.frames_skipped)
        m4.metric("Time", f"{stats.processing_duration_sec:.2f}s")
        m5.metric("Memory", f"{stats.peak_memory_mb:.1f} MB")

        st.caption(
            f"Video `{meta.video_id}` · {meta.width}x{meta.height} @ {meta.fps:.1f}fps · "
            f"{stats.avg_ms_per_frame:.1f} ms/frame · {stats.verified_appearances} verified"
        )

        metrics = evaluate_run(run_res, ground_truth=gt_intervals) if gt_intervals else None
        ec1, ec2, ec3 = st.columns(3)
        ec1.download_button("Appearances CSV", data=export_appearances_csv(run_res), file_name="appearances.csv", mime="text/csv")
        ec2.download_button("Decision Logs CSV", data=export_decision_logs_csv(run_res), file_name="sampling_decisions.csv", mime="text/csv")
        ec3.download_button("Experiment JSON", data=export_experiment_json(run_res, metrics=metrics), file_name="experiment_report.json", mime="application/json")

        st.markdown(f"#### Grouped Appearances ({len(run_res.appearances)})")
        if run_res.appearances:
            for app in run_res.appearances:
                with st.container(border=True):
                    ac1, ac2 = st.columns([2, 1])
                    with ac1:
                        st.markdown(
                            f"**{app.appearance_id}** · `{app.start_timestamp:.2f}s` – `{app.end_timestamp:.2f}s` "
                            f"(peak `{app.best_timestamp:.2f}s`)"
                        )
                        st.caption(
                            f"Status: {app.verification_status} · Similarity: {app.similarity_score:.3f} · "
                            f"Quality: {app.detection_quality:.2f} · Frames: {app.supporting_frames}"
                        )
                    with ac2:
                        st.image(app.best_frame_image, use_container_width=True)
        else:
            st.info("No candidate or verified appearances detected.")

        with st.expander("Frame-Selection Timeline & Decision Log"):
            log_df = pd.DataFrame([
                {
                    "timestamp_sec": d.timestamp_sec,
                    "state": d.state,
                    "interval_sec": d.interval_chosen_sec,
                    "scene_change": d.scene_change_score,
                    "faces": d.faces_detected,
                    "similarity": d.best_similarity,
                    "status": d.best_status,
                    "ms": d.processing_ms,
                }
                for d in run_res.decision_logs
            ])
            if not log_df.empty:
                st.line_chart(log_df.set_index("timestamp_sec")[["interval_sec", "similarity"]])
                st.dataframe(log_df, use_container_width=True)

        if "lab_benchmark_suite" in st.session_state:
            st.markdown("#### Baseline & Ablation Comparison")
            suite = st.session_state["lab_benchmark_suite"]
            rows = [
                {
                    "Experiment": label,
                    "Frames": ev.frames_analysed,
                    "Frames/Min": ev.frames_per_minute,
                    "Frame Reduction (%)": ev.frame_reduction_pct or 0.0,
                    "Time (s)": ev.processing_duration_sec,
                    "Time Reduction (%)": ev.time_reduction_pct or 0.0,
                    "Appearances": len(r_res.appearances),
                    "Precision": ev.precision,
                    "Recall": ev.recall,
                    "F1": ev.f1_score,
                    "MAE (s)": ev.mean_timestamp_error_sec,
                }
                for label, (r_res, ev) in suite.items()
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
