"""Streamlit UI for Social Face Finder: Adaptive Sampling Research Lab + YouTube Scanner."""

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
from src.evaluation import (
    evaluate_run,
    export_appearances_csv,
    export_decision_logs_csv,
    export_experiment_json,
    parse_ground_truth_json,
    run_benchmark_suite,
)
from src.dino_game import DINO_GAME_HTML
from src.face_matcher import FaceMatcher
from src.scanner import VideoScanResult, export_results_json, scan_candidates
from src.snake_game import SNAKE_GAME_HTML
from src.video_io import inspect_video_file
from src.youtube_client import discover_videos


st.set_page_config(
    page_title="Social Face Finder — Adaptive CV Engine",
    page_icon="🔍",
    layout="wide",
)


def _inject_custom_theme() -> None:
    """Apply Inter font, smooth transitions, and a strict black/white/blue palette."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"], .stApp, button, input, select, textarea {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }
        .stApp {
            background-color: #05070B;
            color: #F8FAFC;
        }
        section[data-testid="stSidebar"] {
            background-color: #0B111E;
            border-right: 1px solid #1E293B;
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 600;
            border: 1px solid #1E3A8A;
            background-color: #0F172A;
            color: #F8FAFC;
            transition: all 0.18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: #3B82F6;
            background-color: #1E3A8A;
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"] {
            background-color: #2563EB;
            border-color: #3B82F6;
            color: #FFFFFF;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            border-color: #60A5FA;
        }
        [data-testid="stMetric"] {
            background-color: #0B111E;
            border: 1px solid #1E293B;
            border-radius: 12px;
            padding: 12px 16px;
            transition: border-color 0.2s ease;
        }
        [data-testid="stMetric"]:hover {
            border-color: #3B82F6;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 8px 16px;
            color: #CBD5E1;
            transition: background-color 0.18s ease, color 0.18s ease;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1E3A8A !important;
            color: #FFFFFF !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading face detection & recognition models...")
def get_matcher() -> FaceMatcher:
    return FaceMatcher(device="cpu")


def _cleanup_lab_temp_files() -> None:
    tmp_path = st.session_state.pop("lab_video_path", None)
    if tmp_path:
        Path(tmp_path).unlink(missing_ok=True)
    for key in ("lab_last_run", "lab_benchmark_suite"):
        st.session_state.pop(key, None)


def render_yt_result_card(result: VideoScanResult) -> None:
    """Render a matched or scanned YouTube video, Short, or Community Post card."""
    cand = result.candidate
    type_label = {
        "short": "Short",
        "post_image": "Community Post",
        "video": "Video",
    }.get(cand.content_type, "Video")

    with st.container(border=True):
        cols = st.columns([3, 1])
        with cols[0]:
            st.markdown(f"### [{cand.title}]({cand.url})")
            dur_str = (
                f"  |  Duration: {cand.duration_seconds // 60}m {cand.duration_seconds % 60}s"
                if cand.duration_seconds is not None
                else ""
            )
            st.caption(
                f"Type: **{type_label}**  |  Channel: {cand.channel}  |  "
                f"ID: `{cand.video_id}`{dur_str}"
            )
        with cols[1]:
            if result.matched:
                st.success(f"Match: {result.best_similarity:.0%}")
            elif result.restriction_reason:
                st.warning(result.restriction_reason)
            elif result.skipped_reason:
                st.info("Skipped (duration)")
            elif result.error:
                st.error("Scan error")
            else:
                st.info("No match")

        if result.thumbnail_match is not None and cand.content_type != "post_image":
            st.write(
                f"Matched in **video thumbnail** "
                f"(confidence: {result.thumbnail_match.similarity:.0%})"
            )

        if result.appearances:
            label = (
                "Matched post image:"
                if cand.content_type == "post_image"
                else f"**Appearances found ({len(result.appearances)}):**"
            )
            st.write(label)
            preview_cols = st.columns(min(4, len(result.appearances)))
            for idx, app in enumerate(result.appearances):
                col = preview_cols[idx % len(preview_cols)]
                ts_int = int(app.timestamp_seconds)
                sep = "&" if "?" in cand.url else "?"
                ts_url = (
                    cand.url
                    if cand.content_type == "post_image"
                    else f"{cand.url}{sep}t={ts_int}s"
                )
                caption = (
                    f"Post ({app.similarity:.0%})"
                    if cand.content_type == "post_image"
                    else f"{app.formatted_time} ({app.similarity:.0%})"
                )
                link_text = (
                    "View Post"
                    if cand.content_type == "post_image"
                    else f"Jump to {app.formatted_time}"
                )
                with col:
                    st.image(app.preview_image, caption=caption, use_container_width=True)
                    st.markdown(f"[{link_text}]({ts_url})")

        if result.restriction_reason:
            st.caption(f"Skipped video stream: {result.restriction_reason}")
        elif result.skipped_reason:
            st.caption(result.skipped_reason)
        elif result.error:
            st.caption(f"Error: {result.error}")


def render_research_lab() -> None:
    """Render PRD Sections 4–9: Adaptive Video Frame Sampling Research Lab."""
    st.subheader("🔬 Adaptive Video Frame Sampling Engine (Research Lab)")
    st.write(
        "Upload consenting participant reference photos (3–10 recommended) and an authorised "
        "video file (MP4, MOV, AVI) to run adaptive sampling or benchmark against fixed-interval baselines."
    )

    col_consent, col_privacy = st.columns([3, 1])
    with col_consent:
        consent_ok = st.checkbox(
            "I confirm the participant has explicitly consented to biometric processing and this video is authorised.",
            key="lab_consent",
        )
    with col_privacy:
        if st.button("🗑️ Delete Biometric Data", help="Clear stored temporary videos, embeddings, and results"):
            _cleanup_lab_temp_files()
            st.success("Temporary biometric data and results cleared.")
            st.rerun()

    up_col1, up_col2 = st.columns(2)
    with up_col1:
        ref_files = st.file_uploader(
            "Reference Photographs (3–10 recommended)",
            type=["png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            key="lab_ref_files",
        )
    with up_col2:
        video_file = st.file_uploader(
            "Authorised Video File (MP4, MOV, AVI)",
            type=["mp4", "mov", "avi", "webm", "mkv"],
            accept_multiple_files=False,
            key="lab_video_file",
        )

    with st.expander("⚙️ Sampling & Research Configuration", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        strategy_label = c1.selectbox(
            "Sampling Strategy",
            ["Adaptive (Proposed P1)", "Fixed 1s (B1)", "Fixed 2s (B2)", "Fixed 5s (B3)"],
        )
        t_init = c2.number_input("Initial Interval (s)", min_value=0.5, max_value=15.0, value=2.0, step=0.5)
        t_min = c3.number_input("Min Interval Tmin (s)", min_value=0.1, max_value=5.0, value=0.25, step=0.05)
        t_max = c4.number_input("Max Interval Tmax (s)", min_value=1.0, max_value=30.0, value=8.0, step=0.5)

        t1, t2, t3, t4 = st.columns(4)
        verified_th = t1.slider("Verified Threshold", 0.45, 0.90, 0.65, 0.01)
        candidate_th = t2.slider("Candidate Threshold", 0.40, 0.85, 0.55, 0.01)
        uncertain_th = t3.slider("Uncertain Threshold", 0.30, 0.75, 0.45, 0.01)
        recheck_budget = int(t4.number_input("Dense Recheck Budget", min_value=0, max_value=200, value=40, step=5))

        a1, a2, a3 = st.columns(3)
        use_scene = a1.checkbox("Enable Scene-Change Signal", value=True)
        use_recheck = a2.checkbox("Enable Dense Rechecking", value=True)
        use_tracking = a3.checkbox("Enable Face Tracking", value=True)

        gt_raw = st.text_area(
            "Optional Ground-Truth Intervals JSON (for Precision / Recall / F1 evaluation)",
            placeholder='[{"start_timestamp": 4.0, "end_timestamp": 9.5, "label": "participant"}]',
            height=70,
        )

    strategy_map = {
        "Adaptive (Proposed P1)": "adaptive",
        "Fixed 1s (B1)": "fixed_1s",
        "Fixed 2s (B2)": "fixed_2s",
        "Fixed 5s (B3)": "fixed_5s",
    }
    selected_strategy = strategy_map[strategy_label]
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

    can_run = bool(consent_ok and ref_files and video_file)
    b_run, b_bench, b_ablation = st.columns([1, 1, 1])
    run_single = b_run.button("▶️ Run Selected Strategy", type="primary", disabled=not can_run)
    run_bench = b_bench.button("📊 Run B1/B2/B3 vs P1 Benchmark", disabled=not can_run)
    include_ablation = b_ablation.checkbox("Include A2–A4 Ablation Studies", value=False)

    if (run_single or run_bench) and can_run:
        matcher = get_matcher()
        ref_images = [Image.open(f).convert("RGB") for f in ref_files[:10]]
        ref_embs, valid_cnt, reports = matcher.build_reference_embeddings_with_report(ref_images)

        with st.expander(f"Reference Photo Validation ({valid_cnt}/{len(ref_images)} accepted)", expanded=valid_cnt == 0):
            for rep in reports:
                badge = "✅" if rep.accepted else "❌"
                st.write(
                    f"{badge} Photo #{rep.index + 1}: {rep.reason} "
                    f"(prob={rep.detection_prob:.2f}, area={rep.face_area}px², sharpness={rep.sharpness:.1f})"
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
                st.warning(f"Could not parse ground-truth JSON: {exc}")

        if run_single:
            prog = st.progress(0.0)
            status_lbl = st.empty()

            def on_prog(curr: float, total_dur: float, msg: str) -> None:
                prog.progress(min(1.0, curr / max(total_dur, 0.01)))
                status_lbl.text(f"Processing {msg} / {total_dur:.1f}s")

            run_res = run_sampling_engine(
                tmp_video_path, matcher, ref_embs, config, progress_callback=on_prog
            )
            st.session_state["lab_last_run"] = (run_res, ground_truth)

        if run_bench:
            with st.spinner("Running B1 (1s), B2 (2s), B3 (5s), and P1 (Adaptive) benchmark suite..."):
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

    if "lab_last_run" in st.session_state:
        run_res: SamplingRunResult
        run_res, gt_intervals = st.session_state["lab_last_run"]
        stats = run_res.stats
        meta = run_res.metadata

        st.markdown("### 📈 Processing Dashboard")
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Duration", f"{meta.duration_seconds:.1f}s")
        m2.metric("Frames Analysed", stats.frames_analysed)
        m3.metric("Frames Skipped", stats.frames_skipped)
        m4.metric("Processing Time", f"{stats.processing_duration_sec:.2f}s")
        m5.metric("Peak Memory", f"{stats.peak_memory_mb:.1f} MB")

        st.caption(
            f"Video ID: `{meta.video_id}` | Resolution: {meta.width}x{meta.height} | "
            f"FPS: {meta.fps:.2f} | Avg/frame: {stats.avg_ms_per_frame:.1f} ms | "
            f"Verified appearances: {stats.verified_appearances}"
        )

        metrics = evaluate_run(run_res, ground_truth=gt_intervals) if gt_intervals else None
        exp_c1, exp_c2, exp_c3 = st.columns(3)
        exp_c1.download_button(
            "📥 Export Appearances CSV",
            data=export_appearances_csv(run_res),
            file_name="appearances.csv",
            mime="text/csv",
        )
        exp_c2.download_button(
            "📥 Export Decision Logs CSV",
            data=export_decision_logs_csv(run_res),
            file_name="sampling_decisions.csv",
            mime="text/csv",
        )
        exp_c3.download_button(
            "📥 Export Experiment JSON",
            data=export_experiment_json(run_res, metrics=metrics),
            file_name="experiment_report.json",
            mime="application/json",
        )

        st.markdown(f"### 🎯 Grouped Appearances ({len(run_res.appearances)})")
        if run_res.appearances:
            for app in run_res.appearances:
                with st.container(border=True):
                    ac1, ac2 = st.columns([2, 1])
                    with ac1:
                        st.markdown(
                            f"**{app.appearance_id}** — `{app.start_timestamp:.2f}s` to `{app.end_timestamp:.2f}s` "
                            f"(best at `{app.best_timestamp:.2f}s`)"
                        )
                        st.write(
                            f"Status: **{app.verification_status}** | Similarity: `{app.similarity_score:.3f}` | "
                            f"Quality: `{app.detection_quality:.2f}` | Supporting frames: `{app.supporting_frames}`"
                        )
                    with ac2:
                        st.image(app.best_frame_image, caption=f"{app.appearance_id} @ {app.best_timestamp:.2f}s", use_container_width=True)
        else:
            st.info("No candidate or verified appearances detected.")

        with st.expander("🧭 Adaptive Frame-Selection Timeline & Decision Log"):
            log_df = pd.DataFrame([
                {
                    "timestamp_sec": d.timestamp_sec,
                    "state": d.state,
                    "interval_chosen_sec": d.interval_chosen_sec,
                    "scene_change": d.scene_change_score,
                    "faces": d.faces_detected,
                    "best_similarity": d.best_similarity,
                    "status": d.best_status,
                    "ms": d.processing_ms,
                }
                for d in run_res.decision_logs
            ])
            if not log_df.empty:
                st.line_chart(log_df.set_index("timestamp_sec")[["interval_chosen_sec", "best_similarity"]])
                st.dataframe(log_df, use_container_width=True)

    if "lab_benchmark_suite" in st.session_state:
        st.markdown("### 📊 Baseline & Ablation Comparison (Section 8.5)")
        suite = st.session_state["lab_benchmark_suite"]
        rows = []
        for label, (r_res, ev) in suite.items():
            rows.append({
                "Experiment": label,
                "Frames Analysed": ev.frames_analysed,
                "Frames/Min": ev.frames_per_minute,
                "Frame Reduction (%)": ev.frame_reduction_pct if ev.frame_reduction_pct is not None else 0.0,
                "Time (s)": ev.processing_duration_sec,
                "Time Reduction (%)": ev.time_reduction_pct if ev.time_reduction_pct is not None else 0.0,
                "Appearances": len(r_res.appearances),
                "Precision": ev.precision,
                "Recall": ev.recall,
                "F1": ev.f1_score,
                "Timestamp MAE (s)": ev.mean_timestamp_error_sec,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True)


def render_youtube_scanner() -> None:
    """Render the YouTube Search / Channel / Shorts / Community Posts scanner."""
    st.subheader("📺 YouTube Scanner (Videos, Shorts & Community Posts)")
    st.write(
        "Upload reference photos, choose how many items and max duration to search, "
        "and scan YouTube videos, Shorts, and Community Posts."
    )

    with st.sidebar:
        st.header("YouTube Scanner Settings")
        source_label = st.selectbox(
            "Source Type",
            ["Search Query", "Channel / Playlist URL", "Direct Video URLs"],
        )
        source_map = {
            "Search Query": "search",
            "Channel / Playlist URL": "channel",
            "Direct Video URLs": "urls",
        }
        source_type = source_map[source_label]

        if source_type == "urls":
            query_or_url = st.text_area(
                "YouTube Video URLs (one per line or comma-separated)",
                placeholder="https://www.youtube.com/watch?v=...\nhttps://youtu.be/...",
            )
        elif source_type == "channel":
            query_or_url = st.text_input(
                "Channel or Playlist URL",
                placeholder="https://www.youtube.com/@channelname",
            )
        else:
            query_or_url = st.text_input(
                "Search Query",
                placeholder="e.g. Tech conference keynote 2025",
            )

        max_videos = int(
            st.number_input(
                "Number of items to scan",
                min_value=1,
                max_value=500,
                value=10,
                step=1,
            )
        )
        max_duration_minutes = int(
            st.number_input(
                "Max video duration to search (minutes, 0 = no limit)",
                min_value=0,
                max_value=600,
                value=40,
                step=5,
            )
        )
        include_shorts = st.checkbox("Include YouTube Shorts", value=True)
        include_posts = st.checkbox("Include Community Posts (channel URLs)", value=True)

        threshold = st.slider(
            "Face match threshold (ensemble cosine similarity)",
            min_value=0.45,
            max_value=0.85,
            value=0.62,
            step=0.01,
        )
        scan_video_frames = st.checkbox(
            "Scan video frames (uncheck for fast thumbnail-only check)",
            value=True,
        )
        sample_interval = st.slider(
            "Frame sample interval (seconds)",
            min_value=1.0,
            max_value=10.0,
            value=2.0,
            step=0.5,
            disabled=not scan_video_frames,
        )
        api_key = st.text_input(
            "YouTube Data API v3 Key (optional)",
            value=os.getenv("YOUTUBE_API_KEY", ""),
            type="password",
        )
        wait_game = st.selectbox(
            "Wait-Time Mini-Game",
            ["Dino Runner (Mobile)", "Snake"],
            index=0,
        )

    uploaded_files = st.file_uploader(
        "Upload 1 to 5 clear photos of the person's face",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=True,
        key="yt_ref_files",
    )

    ref_images: List[Image.Image] = []
    if uploaded_files:
        preview_cols = st.columns(min(5, len(uploaded_files)))
        for idx, file in enumerate(uploaded_files[:5]):
            img = Image.open(file).convert("RGB")
            ref_images.append(img)
            with preview_cols[idx]:
                st.image(img, caption=file.name, use_container_width=True)

    run_clicked = st.button(
        "🚀 Scan YouTube",
        type="primary",
        disabled=not (ref_images and query_or_url.strip()),
    )

    if run_clicked:
        matcher = get_matcher()
        with st.spinner("Extracting reference face embeddings..."):
            ref_embeddings, valid_count = matcher.build_reference_embeddings(ref_images)

        if valid_count == 0:
            st.error("No clear face was detected in the uploaded photos.")
            return

        st.info(f"Extracted reference embeddings from {valid_count}/{len(ref_images)} photo(s).")

        max_duration_seconds: Optional[int] = (
            max_duration_minutes * 60 if max_duration_minutes > 0 else None
        )

        progress_bar = st.progress(0.0)
        status_text = st.empty()
        status_text.text(f"Discovering up to {max_videos} item(s)...")
        snake_slot = st.empty()
        with snake_slot.container():
            if wait_game == "Dino Runner (Mobile)":
                components.html(DINO_GAME_HTML, height=380)
            else:
                components.html(SNAKE_GAME_HTML, height=495)

        try:
            candidates = discover_videos(
                source_type=source_type,
                query_or_url=query_or_url,
                max_results=max_videos,
                api_key=api_key.strip() or None,
                max_duration_seconds=max_duration_seconds,
                include_shorts=include_shorts,
                include_posts=include_posts,
            )
        except Exception as exc:
            snake_slot.empty()
            st.error(f"Failed to discover YouTube content: {exc}")
            return

        if not candidates:
            snake_slot.empty()
            st.warning("No matching YouTube videos, Shorts, or posts found.")
            return

        status_text.text(f"Found {len(candidates)} item(s). Starting scan...")

        def on_progress(done: int, total: int, message: str) -> None:
            ratio = done / total if total else 1.0
            progress_bar.progress(min(1.0, ratio))
            status_text.text(f"[{done}/{total}] {message}")

        results = scan_candidates(
            candidates=candidates,
            matcher=matcher,
            reference_embeddings=ref_embeddings,
            sample_interval_sec=sample_interval,
            threshold=threshold,
            max_video_seconds=max_duration_seconds,
            scan_video_frames=scan_video_frames,
            progress_callback=on_progress,
        )
        snake_slot.empty()

        matched_results = [r for r in results if r.matched]
        other_results = [r for r in results if not r.matched]
        restricted_count = sum(1 for r in results if r.restriction_reason)
        total_appearances = sum(len(r.appearances) for r in matched_results)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Items Scanned", len(results))
        m2.metric("Matches Found", len(matched_results))
        m3.metric("Timestamp / Post Hits", total_appearances)
        m4.metric("Restricted (Private/18+/Members)", restricted_count)

        st.download_button(
            "📥 Download Forensic JSON Report",
            data=export_results_json(results),
            file_name="social_face_finder_report.json",
            mime="application/json",
        )

        if matched_results:
            st.subheader("✅ Matches Found")
            for res in matched_results:
                render_yt_result_card(res)
        else:
            st.warning("No matches found above the current threshold.")

        if other_results:
            with st.expander(f"Other Scanned Items ({len(other_results)})"):
                for res in other_results:
                    render_yt_result_card(res)


def main() -> None:
    _inject_custom_theme()
    st.title("Social Face Finder")
    tab_lab, tab_yt = st.tabs(["Adaptive Sampling Research Lab", "YouTube Scanner"])
    with tab_lab:
        render_research_lab()
    with tab_yt:
        render_youtube_scanner()


if __name__ == "__main__":
    main()
