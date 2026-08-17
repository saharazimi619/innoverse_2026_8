"""
Meeting AI Analyzer — Gradio Blocks Application

Upload audio for transcription, paste/edit transcripts, and run the full
hybrid NLP pipeline to extract summaries, people, decisions, action items,
deadlines, and more.

Designed to run fully offline (models from models_cache/, no internet).
"""
from __future__ import annotations

import json
import os
import time
import traceback
from datetime import date
from pathlib import Path

# Hard-offline env vars must be set BEFORE gradio imports huggingface_hub
import offline_env  # noqa: F401

# Disable Gradio telemetry before importing gradio
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr

from pipeline import (
    load_all_models,
    transcribe_audio,
    analyze_meeting,
)

_HERE = Path(__file__).resolve().parent

# ═══════════════════════════════════════════════════════════════════
# CSS for a modern, clean look
# ═══════════════════════════════════════════════════════════════════
CSS = """
:root {
    --accent: #6366f1;
    --accent-strong: #4f46e5;
    --card-shadow: 0 1px 3px rgba(16, 24, 40, 0.08), 0 1px 2px rgba(16, 24, 40, 0.04);
    --block-shadow: 0 1px 3px rgba(0, 0, 0, 0.45);
}

/* Light theme (default — body has no .dark class). body:not(.dark) is used so
   these overrides beat Gradio's theme.css :root rules. */
body:not(.dark) {
    --body-background-fill: #f5f6fa;
    --block-background-fill: #ffffff;
    --block-border-color: #e4e7ee;
    --body-text-color: #1f2430;
    --block-title-text-color: #1f2430;
    --body-text-color-subdued: #5b6270;
    --border-color-primary: #d5d9e2;
    --input-background-fill: #ffffff;
    --button-primary-background-fill: var(--accent);
    --button-primary-background-fill-hover: var(--accent-strong);
    --button-primary-text-color: #ffffff;
}

/* Dark theme: Gradio 6.12 natively supports a .dark class on <body>
   (its theme.css ships a full dark palette). We refine it with our own
   near-black values; !important wins over theme.css' :root .dark block. */
body.dark {
    --body-background-fill: #0d0f14 !important;
    --block-background-fill: #161a22 !important;
    --block-border-color: #262c38 !important;
    --body-text-color: #e6e8ee !important;
    --block-title-text-color: #e6e8ee !important;
    --body-text-color-subdued: #9aa3b2 !important;
    --border-color-primary: #2c3340 !important;
    --input-background-fill: #1a1f29 !important;
    --input-border-color: #2c3340 !important;
    --button-primary-background-fill: var(--accent) !important;
    --button-primary-background-fill-hover: #5250e0 !important;
    --button-primary-text-color: #ffffff !important;
    --background-fill-primary: #0d0f14 !important;
    --background-fill-secondary: #161a22 !important;
}

body { background: var(--body-background-fill) !important; }

.gradio-container {
    max-width: 1100px !important;
    margin: 0 auto !important;
    font-size: 15px;
}

h1, h2, h3 { font-weight: 600 !important; letter-spacing: -0.01em; }

.app-header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 14px; padding: 6px 0 10px;
}
.app-title h1 { margin: 0; font-size: 1.45rem; color: var(--body-text-color); }
.app-title p { margin: 3px 0 0; color: var(--body-text-color-subdued); font-size: 0.9rem; }

/* Buttons: one consistent accent, no gradients */
.transcribe-btn, .analyze-btn {
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 10px 22px !important;
    border: none !important;
    box-shadow: none !important;
    background: var(--accent) !important;
    color: #fff !important;
}
.transcribe-btn:hover, .analyze-btn:hover {
    background: var(--accent-strong) !important;
    color: #fff !important;
}
.download-btn {
    font-weight: 600 !important;
    border-radius: 8px !important;
    background: var(--block-background-fill) !important;
    border: 1px solid var(--border-color-primary) !important;
    color: var(--body-text-color) !important;
}
.download-btn:hover {
    border-color: var(--accent) !important;
    color: var(--accent) !important;
}
.theme-btn {
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 8px 14px !important;
    background: var(--block-background-fill) !important;
    border: 1px solid var(--border-color-primary) !important;
    color: var(--body-text-color) !important;
    cursor: pointer !important;
    font-family: inherit !important;
    font-size: 14px !important;
}
.theme-btn:hover { border-color: var(--accent) !important; color: var(--accent) !important; }
#theme-toggle-wrap { display: flex; align-items: center; }

/* Cards */
.block {
    border-radius: 10px !important;
    box-shadow: var(--card-shadow) !important;
}
html.dark .block, body.dark .block { box-shadow: var(--block-shadow) !important; }

/* Badges */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 6px;
    vertical-align: middle;
}
.badge-green { background: #d1fae5; color: #065f46; }
.badge-blue  { background: #dbeafe; color: #1e40af; }
.badge-amber { background: #fef3c7; color: #92400e; }
.badge-purple{ background: #ede9fe; color: #5b21e5; }
.badge-gray  { background: #eef0f4; color: #475069; }
body.dark .badge-green { background: #0e2f24; color: #6ee7b7; }
body.dark .badge-blue  { background: #12294a; color: #93c5fd; }
body.dark .badge-amber { background: #33270d; color: #fcd34d; }
body.dark .badge-purple{ background: #251a45; color: #c4b5fd; }
body.dark .badge-gray  { background: #232936; color: #b6becb; }

/* Status line + spinner while working */
.status-line { min-height: 24px; }
.spinner::before {
    content: "";
    display: inline-block;
    width: 14px; height: 14px;
    margin-right: 8px;
    border: 2px solid var(--border-color-primary);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin .8s linear infinite;
    vertical-align: -2px;
}
@keyframes spin { to { transform: rotate(360deg); } }

.entity-list { font-family: 'Consolas', 'Courier New', monospace; font-size: 0.9em; }
details summary { cursor: pointer; color: var(--body-text-color-subdued); }
footer { visibility: hidden; }
"""

# ═══════════════════════════════════════════════════════════════════
# Theme switch scripts (plain JS — no Gradio custom-JS evaluation)
# ═══════════════════════════════════════════════════════════════════
# Gradio 6.12 natively toggles dark mode with a `.dark` class on <body>
# (its theme.css ships a full dark palette for `:root .dark`). We use that
# native mechanism directly:
#   * THEME_HEAD_SCRIPT defines window.__maaToggleTheme and delegates clicks on
#     #maa-theme-toggle to it (a plain document-level listener, so it works
#     regardless of Gradio's custom-JS evaluation).
#   * THEME_RESTORE_SCRIPT restores the saved theme after the app mounts.
THEME_HEAD_SCRIPT = """<script>
(function () {
    "use strict";
    window.__maaToggleTheme = function () {
        var isDark = document.body.classList.contains('dark');
        document.body.classList.toggle('dark', !isDark);
        try { localStorage.setItem('maa-theme', isDark ? 'light' : 'dark'); } catch (err) {}
    };
    document.addEventListener('click', function (ev) {
        var el = ev.target && ev.target.closest ? ev.target.closest('#maa-theme-toggle') : null;
        if (el && window.__maaToggleTheme) { window.__maaToggleTheme(); }
    });
})();
</script>"""

THEME_RESTORE_SCRIPT = """(() => {
    try {
        var saved = localStorage.getItem('maa-theme');
        if (saved === 'dark') { document.body.classList.add('dark'); }
        else { document.body.classList.remove('dark'); }
    } catch (err) {}
})();"""


# ═══════════════════════════════════════════════════════════════════
# Callback functions
# ═══════════════════════════════════════════════════════════════════
def on_transcribe(audio_path: str | None) -> tuple[str, str]:
    """Transcribe uploaded audio with Whisper and return the text."""
    if not audio_path:
        return "", "⚠️ Please upload an audio file first."

    try:
        start = time.time()
        result = transcribe_audio(audio_path)
        elapsed = time.time() - start
        msg = f"✅ Transcription complete in {elapsed:.1f}s"
        return result["text"], msg
    except Exception as e:
        return "", f"❌ Transcription failed: {e}"


def on_analyze(transcript: str) -> tuple:
    """Run the full hybrid pipeline on the transcript text."""
    if not transcript or not transcript.strip():
        empty = "No results yet."
        return empty, empty, empty, empty, empty, empty, empty, "", "# No transcript provided."

    if len(transcript.strip().split()) < 10:
        msg = "⚠️ Please provide a longer transcript (at least 10 words)."
        empty = "No results yet."
        return empty, empty, empty, empty, empty, empty, empty, msg, "# Meeting Analysis\n\nTranscript too short."

    try:
        start = time.time()
        result = analyze_meeting(transcript, base_date=date.today())
        elapsed = time.time() - start

        # Build display cards
        summary_md = _build_summary_card(result)
        people_md = _build_people_card(result)
        decisions_md = _build_decisions_card(result)
        proposals_md = _build_proposals_card(result)
        actions_md = _build_actions_card(result)
        deadlines_md = _build_deadlines_card(result)
        issues_md = _build_issues_card(result)

        # Full JSON output
        json_str = json.dumps(result, ensure_ascii=False, indent=2)

        overview = _build_overview(result, elapsed)

        return summary_md, people_md, decisions_md, proposals_md, actions_md, deadlines_md, issues_md, json_str, f"✅ Analysis complete in {elapsed:.1f}s", overview

    except Exception as e:
        tb = traceback.format_exc()
        error_msg = f"**❌ Analysis failed:**\n```\n{e}\n\n{tb[-800:]}\n```"
        empty = "No results yet."
        return empty, empty, empty, empty, empty, empty, empty, "", error_msg, error_msg


def _build_overview(result: dict, elapsed: float) -> str:
    lines = [
        "# Meeting Analysis Results",
        "",
        f"**Processing time:** {elapsed:.1f}s  |  "
        f"**Summarizer:** {result.get('summarizer', 'Unknown')}  |  "
        f"**NER:** {result.get('ner_model', 'Unknown')}",
        f"**Base date:** {result.get('base_date', 'N/A')}",
    ]
    return "\n".join(lines)


def _build_summary_card(result: dict) -> str:
    summary = result.get("summary", "")
    if not summary:
        return "No summary generated."
    return summary


def _build_people_card(result: dict) -> str:
    people = result.get("people", [])
    entities = result.get("entities", [])
    if not people and not entities:
        return "*No people or entities detected.*"

    lines = []
    if people:
        lines.append("### People")
        for p in people:
            lines.append(f"- **{p}**")
        lines.append("")

    if entities:
        lines.append("### Named Entities")
        by_type = {}
        for ent in entities:
            by_type.setdefault(ent["type"], []).append(ent["text"])
        type_order = ["PER", "ORG", "LOC", "DATE", "TIME"]
        for t in type_order:
            if t in by_type:
                badge_class = {
                    "PER": "badge-blue", "ORG": "badge-green",
                    "LOC": "badge-amber", "DATE": "badge-purple",
                    "TIME": "badge-gray",
                }.get(t, "badge-gray")
                lines.append(f'<span class="badge {badge_class}">{t}</span> {", ".join(by_type[t])}')
                lines.append("")
    return "\n".join(lines).strip()


def _build_decisions_card(result: dict) -> str:
    decisions = result.get("decisions", [])
    if not decisions:
        return "*No decisions detected.*"

    lines = []
    for i, d in enumerate(decisions, 1):
        status = d.get("status", "unknown")
        badge = {
            "approved": '<span class="badge badge-green">Approved</span>',
            "carried": '<span class="badge badge-green">Carried</span>',
            "authorized": '<span class="badge badge-blue">Authorized</span>',
            "not_approved": '<span class="badge badge-amber">Not Approved</span>',
            "deferred": '<span class="badge badge-purple">Deferred</span>',
        }.get(status, f'<span class="badge badge-gray">{status.capitalize()}</span>')

        date_str = ""
        if d.get("date"):
            date_str = f" • {d['date'].get('date', '')}"

        lines.append(f"**{i}.** {badge}{date_str}")
        lines.append(d.get("decision", d.get("evidence", "")))
        lines.append("")

    return "\n".join(lines).strip()


def _build_proposals_card(result: dict) -> str:
    proposals = result.get("proposals", [])
    if not proposals:
        return "*No proposals detected.*"

    lines = []
    for i, p in enumerate(proposals, 1):
        status = p.get("status", "unknown")
        badge = {
            "proposed": '<span class="badge badge-blue">Proposed</span>',
            "unknown": '<span class="badge badge-gray">Unknown</span>',
        }.get(status, f'<span class="badge badge-gray">{status.capitalize()}</span>')

        lines.append(f"**{i}.** {badge}")
        lines.append(p.get("decision", p.get("evidence", "")))
        lines.append("")

    return "\n".join(lines).strip()


def _build_actions_card(result: dict) -> str:
    actions = result.get("action_items", [])
    if not actions:
        return "*No action items detected.*"

    lines = []
    for i, a in enumerate(actions, 1):
        status = a.get("status", "pending")
        badge = {
            "pending": '<span class="badge badge-amber">Pending</span>',
            "accepted": '<span class="badge badge-green">Accepted</span>',
            "completed": '<span class="badge badge-green">Completed</span>',
            "requested": '<span class="badge badge-blue">Requested</span>',
        }.get(status, f'<span class="badge badge-gray">{status.capitalize()}</span>')

        lines.append(f"**{i}.** {badge}  <small>score: {a.get('confidence_score', '?')}</small>")
        lines.append(f"**Task:** {a.get('canonical_task', a.get('task', ''))}")

        if a.get("responsible"):
            lines.append(f"→ Assigned to: **{a['responsible']}**")
        if a.get("requested_by"):
            lines.append(f"→ Requested by: *{a['requested_by']}*")
        if a.get("deadline"):
            dl = a["deadline"]
            op = dl.get("operator", "")
            op_str = f" ({op})" if op else ""
            time_str = f" at {dl['time']}" if dl.get("time") else ""
            lines.append(f"→ Deadline: **{dl.get('date', dl.get('text', ''))}**{time_str}{op_str}")
        lines.append(f'<details><summary>Source</summary>{a.get("task", "")}</details>')
        lines.append("")

    return "\n".join(lines).strip()


def _build_issues_card(result: dict) -> str:
    issues = result.get("issues_or_requirements", [])
    if not issues:
        return "*No issues or requirements detected.*"
    lines = []
    for j, iss in enumerate(issues, 1):
        score = iss.get("score", "?")
        lines.append(f"**{j}.** {iss.get('issue', '')}  <small>· confidence: {score}</small>")
        lines.append("")
    return "\n".join(lines).strip()


def _build_deadlines_card(result: dict) -> str:
    deadlines = result.get("deadlines", [])
    decision_dates = result.get("decision_dates", [])
    effective_periods = result.get("effective_periods", [])

    lines = []

    if deadlines:
        lines.append("### Action Deadlines")
        for d in deadlines:
            dl = d.get("deadline", {})
            lines.append(
                f"- **{dl.get('date', dl.get('text', ''))}** — "
                f"{d.get('context', '')[:100]}  "
                f'<small>({d.get("kind", "action")})</small>'
            )
        lines.append("")

    if decision_dates:
        lines.append("### Decision Dates")
        for dd in decision_dates:
            lines.append(f"- **{dd.get('date', '')}** ({dd.get('category', 'decision_date')})")
            if dd.get("text"):
                lines.append(f"  *{dd['text']}*")
        lines.append("")

    event_dates = result.get("event_dates", [])
    if event_dates:
        lines.append("### Event Dates")
        for ed in event_dates:
            lines.append(f"- **{ed.get('date', '')}** ({ed.get('category', 'event_date')})")
            if ed.get("text"):
                lines.append(f"  *{ed['text']}*")
        lines.append("")

    if effective_periods:
        lines.append("### Effective Periods")
        for ep in effective_periods:
            lines.append(
                f"- {ep.get('start', '?')} → {ep.get('end', '?')}  "
                f'<small>({ep.get("type", "")})</small>'
            )
        lines.append("")

    if not lines:
        return "*No deadlines, decision dates, or effective periods detected.*"

    return "\n".join(lines).strip()


# ═══════════════════════════════════════════════════════════════════
# Build the Gradio UI
# ═══════════════════════════════════════════════════════════════════
HEADER = """
<div class="app-header">
  <div class="app-title">
    <h1>🎙️ Meeting AI Analyzer</h1>
    <p>Upload audio to transcribe, or paste a transcript — then analyze decisions, action items, deadlines and more.</p>
  </div>
</div>
"""


def create_app():
    with gr.Blocks(title="Meeting AI Analyzer", analytics_enabled=False) as app:
        # ── Header row with theme switch ──
        # The theme button is raw HTML: a plain click listener (injected via
        # launch(head=...)) toggles the native Gradio 6.12 `dark` class on
        # <body>, so no Gradio event wiring / custom-JS evaluation is involved.
        with gr.Row():
            gr.Markdown(HEADER)
            theme_btn = gr.HTML(
                """
                <button id="maa-theme-toggle" class="theme-btn" type="button"
                        aria-label="Toggle light/dark theme">🌗 Theme</button>
                """,
                elem_id="theme-toggle-wrap",
                js_on_load=None,
            )

        # ── Input Section ──
        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                audio_input = gr.Audio(
                    label="Upload Audio",
                    type="filepath",
                    sources=["upload"],
                )
                transcribe_btn = gr.Button(
                    "🎤 Transcribe Audio",
                    variant="primary",
                    elem_classes=["transcribe-btn"],
                    interactive=False,
                )

            with gr.Column(scale=2):
                transcript_box = gr.Textbox(
                    label="Transcript",
                    placeholder="Paste a meeting transcript here, or click 'Transcribe Audio' after uploading...",
                    lines=12,
                    max_lines=20,
                )

        transcribe_status = gr.Markdown("", elem_classes=["status-line"])

        # ── Analyze Button ──
        with gr.Row():
            analyze_btn = gr.Button(
                "🔍 Analyze Meeting",
                variant="primary",
                elem_classes=["analyze-btn"],
                size="lg",
                interactive=False,
            )

        analyze_status = gr.Markdown("", elem_classes=["status-line"])

        # ── Results Overview ──
        overview_md = gr.Markdown(
            "# Meeting Analysis Results\n\nUpload audio or paste a transcript, then click **Analyze Meeting**.",
            elem_id="overview",
        )

        # ── Results Tabs ──
        with gr.Tabs():
            with gr.TabItem("📝 Summary"):
                summary_display = gr.Markdown("No results yet.")

            with gr.TabItem("👥 People & Entities"):
                people_display = gr.Markdown(
                    "*No people or entities detected.*"
                )

            with gr.TabItem("✅ Decisions"):
                decisions_display = gr.Markdown("*No decisions detected.*")

            with gr.TabItem("💡 Proposals"):
                proposals_display = gr.Markdown("*No proposals detected.*")

            with gr.TabItem("📋 Action Items"):
                actions_display = gr.Markdown("*No action items detected.*")

            with gr.TabItem("⚠️ Issues & Requirements"):
                issues_display = gr.Markdown("*No issues or requirements detected.*")

            with gr.TabItem("📅 Deadlines & Dates"):
                deadlines_display = gr.Markdown(
                    "*No deadlines or date information detected.*"
                )

            with gr.TabItem("📄 Full JSON"):
                json_display = gr.Code(
                    label="Complete JSON Output",
                    language="json",
                    lines=20,
                )

        # ── Download Button ──
        with gr.Row():
            download_btn = gr.DownloadButton(
                "⬇️ Download JSON Result",
                elem_classes=["download-btn"],
                variant="secondary",
                scale=0,
            )


        # ── Enable/disable buttons based on available input ──
        audio_input.change(
            fn=lambda v: gr.update(interactive=bool(v)),
            inputs=[audio_input],
            outputs=[transcribe_btn],
        )
        transcript_box.change(
            fn=lambda v: gr.update(interactive=bool(v and v.strip())),
            inputs=[transcript_box],
            outputs=[analyze_btn],
        )
        transcript_box.input(
            fn=lambda v: gr.update(interactive=bool(v and v.strip())),
            inputs=[transcript_box],
            outputs=[analyze_btn],
        )

        # ── Wire up events ──
        transcribe_btn.click(
            fn=on_transcribe,
            inputs=[audio_input],
            outputs=[transcript_box, transcribe_status],
        )

        analyze_btn.click(
            fn=on_analyze,
            inputs=[transcript_box],
            outputs=[
                summary_display,
                people_display,
                decisions_display,
                proposals_display,
                actions_display,
                deadlines_display,
                issues_display,
                json_display,
                analyze_status,
                overview_md,
            ],
        )

        # Download button: writes JSON to file and returns path for download
        def _download_json(json_str: str):
            if not json_str or json_str.strip() in ("", "{}"):
                return None
            path = _HERE / "meeting_analysis.json"
            path.write_text(json_str, encoding="utf-8")
            return str(path)

        download_btn.click(
            fn=_download_json,
            inputs=[json_display],
            outputs=[download_btn],
        )

    return app


# ═══════════════════════════════════════════════════════════════════
# Startup
# ═══════════════════════════════════════════════════════════════════
def _pick_port(start: int = 7860, count: int = 10) -> int:
    """Prefer 7860; if a leftover Gradio is still running, use the next free port."""
    import socket

    for port in range(start, start + count):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise OSError(f"No free port in range {start}-{start + count - 1}")


if __name__ == "__main__":
    print("Preloading models (offline, one-time setup)...")
    load_all_models()
    port = _pick_port(7860, 10)
    print(f"Starting Gradio app at http://127.0.0.1:{port} ...")
    app = create_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        inbrowser=True,
        show_error=True,
        css=CSS,
        theme=gr.themes.Soft(primary_hue="indigo"),
        # Plain (non-eval) scripts injected into the page <head>: define the theme
        # toggle and delegate #maa-theme-toggle clicks to it. This never relies on
        # Gradio's custom-JS evaluation, so it works even where event `js=` fails.
        head=THEME_HEAD_SCRIPT,
        # Runs after the app mounts (script-tag context, so an IIFE is required):
        # restore the persisted theme by toggling Gradio's native `dark` class.
        js=THEME_RESTORE_SCRIPT,
        # Local-only UI; no public tunnel / analytics
        quiet=False,
    )
