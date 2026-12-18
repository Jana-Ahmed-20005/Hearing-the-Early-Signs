from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from math import gcd
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

APP = Path("/app")
OUT = Path(os.environ.get("OUT_DIR", "/out"))
ART = APP / "artifacts"
METRICS = OUT / "metrics.json"
SEED = 20261218

FILLERS = {"um", "umm", "ummm", "uh", "uhh", "uhm", "er", "err", "erm",
           "erh", "mm", "mmm", "hmm", "hm", "ah", "ahh", "eh", "oh"}
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?", re.I)


def ensure_evaluation():
    """Run the repository's frozen-model evaluator once; never train here."""
    OUT.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["OUT_DIR"] = str(OUT)
    env["DATA_DIR"] = "/data"
    subprocess.run(
        [sys.executable, str(APP / "src" / "run.py")],
        check=True, env=env, timeout=100,
    )
    with METRICS.open(encoding="utf-8") as f:
        return json.load(f)


def evaluation_table(metrics, task):
    rows = metrics["tasks"][task]["per_branch"]
    df = pd.DataFrame(rows)
    keep = [c for c in ["branch", "cv_macro_f1", "cv_sd", "macro_f1",
                        "accuracy", "auc"] if c in df.columns]
    df = df[keep].rename(columns={
        "branch": "Feature branch", "cv_macro_f1": "Train CV macro-F1",
        "cv_sd": "CV fold SD", "macro_f1": "Held-out macro-F1",
        "accuracy": "Held-out accuracy", "auc": "Held-out AUROC",
    })
    return df.round(3)


def evaluation_summary(metrics):
    b = metrics["tasks"]["binary"]
    t = metrics["tasks"]["three_class"]
    binary_best = b["selected_by_cv"]
    three_best = t["selected_by_cv"]
    binary_score = next(x["macro_f1"] for x in b["per_branch"]
                        if x["branch"] == binary_best)
    three_score = next(x["macro_f1"] for x in t["per_branch"]
                       if x["branch"] == three_best)
    return (
        f"**Evaluation snapshot · PROCESS-2**\n\n"
        f"- Participants: **{metrics['n_participants']}** "
        f"({metrics['n_test']} held-out test participants)\n"
        f"- Random seed: `{metrics['seed']}` · Runtime: "
        f"`{metrics['runtime_s']:.1f}s`\n"
        f"- Binary selection: **{binary_best}** · Held-out macro-F1: "
        f"**{binary_score:.3f}**\n"
        f"- Three-class selection: **{three_best}** · Held-out macro-F1: "
        f"**{three_score:.3f}**\n\n"
        "These are **cohort-level held-out results**, not an individual "
        "participant diagnosis or a calibrated score for an uploaded clip."
    )


def audio_features(audio_path):
    if not audio_path:
        return "Upload a WAV or another audio format supported by the browser."
    try:
        data, sr = sf.read(audio_path, always_2d=True, dtype="float32")
    except Exception as exc:
        raise gr.Error(
            "This build accepts WAV/FLAC audio readable by libsndfile. "
            "Please convert the recording to WAV and upload it again."
        ) from exc
    signal = data.mean(axis=1)
    if len(signal) == 0:
        raise gr.Error("The uploaded audio file is empty.")
    if sr != 16000:
        g = gcd(int(sr), 16000)
        signal = resample_poly(signal, 16000 // g, int(sr) // g)
        sr = 16000

    duration = len(signal) / sr
    frame = int(0.025 * sr)
    hop = int(0.010 * sr)
    if len(signal) < frame:
        signal = np.pad(signal, (0, frame - len(signal)))
    frames = np.lib.stride_tricks.sliding_window_view(signal, frame)[::hop]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    peak = float(np.percentile(rms, 95))
    threshold = max(0.008, peak * 0.08)
    silent = rms < threshold
    runs, run = [], 0
    for is_silent in silent:
        if is_silent:
            run += 1
        elif run:
            runs.append(run * hop / sr)
            run = 0
    if run:
        runs.append(run * hop / sr)
    pauses = [x for x in runs if x >= 0.30]
    voiced_ratio = float(np.mean(~silent)) if len(silent) else 0.0
    return (
        f"### Signal summary\n"
        f"- **{duration:.2f} s** duration · **{sr:,} Hz** · mono\n"
        f"- Estimated pauses (≥ 0.30 s): **{len(pauses)}**\n"
        f"- Total pause time: **{sum(pauses):.2f} s**\n"
        f"- Longest pause: **{max(pauses, default=0):.2f} s**\n"
        f"- Non-silent frame ratio: **{voiced_ratio:.3f}**\n\n"
        "*Energy-based estimates only. Quiet speech may be mistaken for silence; "
        "these are not the trained CTC/Whisper timing features or a clinical measure.*"
    )


def transcript_features(text):
    if not text or not text.strip():
        return "Enter a verbatim transcript to calculate text-derived features."
    words = [w.lower() for w in WORD_RE.findall(text)]
    fillers = [w for w in words if w in FILLERS]
    lexical = [w for w in words if w not in FILLERS]
    repetitions = sum(a == b for a, b in zip(lexical, lexical[1:]))
    mattr = len(set(lexical)) / len(lexical) if lexical else 0.0
    denominator = max(len(lexical), 1)
    return (
        f"### Linguistic summary\n"
        f"- Word tokens: **{len(words)}**\n"
        f"- Fillers: **{len(fillers)}** "
        f"({', '.join(fillers) if fillers else 'none detected'})\n"
        f"- Filler rate: **{len(fillers) / denominator * 100:.2f}%**\n"
        f"- Adjacent repeated words: **{repetitions}**\n"
        f"- Type-token ratio: **{mattr:.3f}**\n\n"
        "*Descriptive text calculations only; not a replacement for the evaluated ASR pipeline.*"
    )


def report_text(metrics, task):
    return metrics["tasks"][task]["report"]


def error_table(task):
    path = OUT / f"errors_{task}.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df.loc[~df["correct"]].head(30)


def get_training_curve():
    path = OUT / "figures" / "training_curve.png"
    return str(path) if path.exists() else None


def build_app():
    metrics = ensure_evaluation()
    binary_table = evaluation_table(metrics, "binary")
    three_table = evaluation_table(metrics, "three_class")
    binary_errors = error_table("binary")
    three_errors = error_table("three_class")

    b = metrics["tasks"]["binary"]
    t = metrics["tasks"]["three_class"]
    binary_best = b["selected_by_cv"]
    three_best = t["selected_by_cv"]
    binary_score = next(x["macro_f1"] for x in b["per_branch"]
                        if x["branch"] == binary_best)
    three_score = next(x["macro_f1"] for x in t["per_branch"]
                       if x["branch"] == three_best)

    css = """
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
      --ink: #172b3a; --muted: #718096; --teal: #087f78;
      --teal-soft: #e8f5f2; --line: #e5ebef; --canvas: #f5f8fa;
      --surface: #ffffff;
    }
    body, .gradio-container {
      background: var(--canvas) !important;
      color: var(--ink) !important;
      font-family: 'DM Sans', sans-serif !important;
    }
    .gradio-container {
      max-width: 1500px !important;
      padding: 24px clamp(14px, 3vw, 42px) 36px !important;
    }
    #app-header {
      position: relative; overflow: hidden;
      background: linear-gradient(116deg, #10283b 0%, #123f50 58%, #087f78 100%);
      border: 1px solid rgba(255,255,255,.10);
      border-radius: 24px; padding: 34px 38px 30px;
      color: #fff; margin: 0 0 22px;
      box-shadow: 0 16px 42px rgba(19,55,72,.13);
    }
    #app-header:after {
      content: ''; position: absolute; width: 330px; height: 330px;
      right: -85px; top: -180px; border-radius: 50%;
      border: 1px solid rgba(255,255,255,.14);
      box-shadow: 0 0 0 34px rgba(255,255,255,.035),
                  0 0 0 72px rgba(255,255,255,.025);
    }
    .header-kicker {
      color: #8fe0d3; text-transform: uppercase; letter-spacing: 2.4px;
      font-size: 10px; font-weight: 700; margin-bottom: 13px;
    }
    #app-header h1 {
      color: #fff !important; font-family: Manrope, sans-serif !important;
      font-size: clamp(29px, 4vw, 43px) !important; line-height: 1.12 !important;
      font-weight: 800 !important; letter-spacing: -1.5px; margin: 0 0 12px !important;
    }
    #app-header p { color: #d4e5e9 !important; max-width: 720px; font-size: 14px; line-height: 1.7; }
    .header-meta { margin-top: 20px; display:flex; gap:9px; flex-wrap:wrap; }
    .header-pill {
      display:inline-block; padding:7px 11px; border-radius:999px;
      color:#e7f6f3; background:rgba(255,255,255,.10);
      border:1px solid rgba(255,255,255,.14); font-size:11px; font-weight:600;
    }
    .metric-card {
      background: var(--surface); border:1px solid var(--line);
      border-radius:17px; padding:18px 20px; min-height:112px;
      box-shadow:0 5px 18px rgba(25,48,65,.035);
    }
    .metric-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
    .metric-label { color:var(--muted); font-size:10px; font-weight:700; letter-spacing:1.1px; text-transform:uppercase; }
    .metric-icon {
      display:grid; place-items:center; width:30px; height:30px;
      border-radius:10px; color:var(--teal); background:var(--teal-soft); font-size:14px;
    }
    .metric-value {
      color:var(--ink); font-family:Manrope,sans-serif; font-size:29px;
      line-height:1.2; font-weight:800; margin-top:12px; letter-spacing:-.7px;
    }
    .metric-foot { color:#91a0ad; font-size:11px; margin-top:4px; }
    .section-heading {
      font-family:Manrope,sans-serif; color:var(--ink); font-size:23px;
      font-weight:800; letter-spacing:-.6px; margin: 5px 0 3px;
    }
    .section-subtitle { color:var(--muted); font-size:13px; line-height:1.65; margin-bottom:15px; }
    .panel {
      background:#fff; border:1px solid var(--line); border-radius:18px;
      padding:22px 24px; box-shadow:0 5px 18px rgba(25,48,65,.035);
    }
    .panel h3 { color:var(--ink); font-family:Manrope,sans-serif; font-weight:800; }
    .panel p, .panel li { color:#536578; line-height:1.75; font-size:13px; }
    .notice {
      background:#fff9ec; border:1px solid #f0e1bd; color:#745a27;
      border-radius:14px; padding:15px 18px; font-size:12px; line-height:1.7;
    }
    .notice strong { color:#624a1d; }
    .soft-note {
      background:#eef7f6; border:1px solid #d8ebe8; color:#426b68;
      border-radius:14px; padding:14px 17px; font-size:12px; line-height:1.7;
    }
    .tab-nav button {
      border-radius:12px !important; font-weight:600 !important;
      font-size:13px !important; padding:11px 16px !important;
    }
    .tab-nav button.selected {
      background:#e7f4f2 !important; color:#08756f !important;
      border-color:#cde7e2 !important;
    }
    .block, .form { border-color:var(--line) !important; }
    input, textarea {
      border-radius:12px !important; border-color:#dce5e9 !important;
    }
    button.primary {
      background:linear-gradient(110deg,#087f78,#0b9688) !important;
      border:0 !important; border-radius:12px !important;
      box-shadow:0 7px 16px rgba(8,127,120,.16);
      font-weight:700 !important;
    }
    button.secondary { border-radius:12px !important; }
    .footer {
      text-align:center; color:#8998a5; font-size:11px;
      padding:25px 10px 5px; line-height:1.8;
    }
    .footer b { color:#557080; letter-spacing:1px; }


        /* =========================================
       READABILITY FIX — GRADIO MARKDOWN & PANELS
       ========================================= */

    /* Gradio theme text and surface variables */
    .gradio-container {
      --body-text-color: #263746 !important;
      --block-label-text-color: #526477 !important;
      --block-title-text-color: #172b3a !important;
      --background-fill-primary: #f5f8fa !important;
      --block-background-fill: #ffffff !important;
      --panel-background-fill: #ffffff !important;
      --border-color-primary: #e5ebef !important;
    }

    /* Keep all custom content panels white */
    .panel,
    .panel > div,
    .panel .wrap {
      background: #ffffff !important;
      color: #263746 !important;
    }

    /* Main Markdown containers */
    .gradio-container .prose,
    .gradio-container .markdown-body,
    .panel .prose,
    .panel .markdown-body {
      background: transparent !important;
      color: #34495e !important;
    }

    /* Markdown headings */
    .gradio-container .prose h1,
    .gradio-container .prose h2,
    .gradio-container .prose h3,
    .gradio-container .prose h4,
    .panel .prose h1,
    .panel .prose h2,
    .panel .prose h3,
    .panel .prose h4 {
      color: #172b3a !important;
      font-weight: 700 !important;
    }

    /* Markdown paragraphs and lists */
    .gradio-container .prose p,
    .gradio-container .prose li,
    .gradio-container .prose ul,
    .gradio-container .prose ol,
    .gradio-container .prose span,
    .panel .prose p,
    .panel .prose li,
    .panel .prose ul,
    .panel .prose ol,
    .panel .prose span {
      color: #536578 !important;
      line-height: 1.75 !important;
    }

    /* Bold and emphasized text */
    .gradio-container .prose strong,
    .gradio-container .prose b,
    .panel .prose strong,
    .panel .prose b {
      color: #172b3a !important;
      font-weight: 700 !important;
    }

    /* Inline code */
    .gradio-container .prose code,
    .panel .prose code {
      color: #08756f !important;
      background: #e8f5f2 !important;
      border-radius: 5px !important;
      padding: 2px 5px !important;
    }

    /* Tables */
    .gradio-container table {
      background: #ffffff !important;
      color: #34495e !important;
      border-color: #e5ebef !important;
    }

    .gradio-container th {
      background: #edf5f5 !important;
      color: #172b3a !important;
      font-weight: 700 !important;
    }

    .gradio-container td {
      color: #536578 !important;
      background: #ffffff !important;
    }

    /* Labels and descriptions */
    .gradio-container label,
    .gradio-container .secondary,
    .gradio-container .description {
      color: #536578 !important;
    }

    /* Text inputs */
    .gradio-container input,
    .gradio-container textarea {
      color: #263746 !important;
      background: #ffffff !important;
    }

    /* Preserve the dark hero's white typography */
    #app-header,
    #app-header h1,
    #app-header p,
    #app-header .header-kicker,
    #app-header .header-pill {
      color: #ffffff;
    }

    #app-header .header-kicker {
      color: #8fe0d3 !important;
    }

    #app-header p {
      color: #d4e5e9 !important;
    }
    """

    with gr.Blocks(
        title="Hearing the Early Signs",
        theme=gr.themes.Soft(
            primary_hue=gr.themes.Color(
                c50="#effaf8", c100="#d9f2ed", c200="#b8e5dc",
                c300="#8bd2c5", c400="#4eb5a7", c500="#087f78",
                c600="#08736d", c700="#075d59", c800="#084b49",
                c900="#093f3e", c950="#042625",
            ),
            secondary_hue="slate",
            neutral_hue="slate",
            radius_size="lg",
            spacing_size="md",
        ),
        css=css,
    ) as demo:
        gr.HTML(f"""
        <header id="app-header">
          <div class="header-kicker">Speech intelligence · Research platform</div>
          <h1>Hearing the Early Signs</h1>
          <p>
            Exploring speech characteristics associated with cognitive impairment
            through multimodal representations and explainable machine learning.
          </p>
          <div class="header-meta">
            <span class="header-pill">PROCESS-2 cohort</span>
            <span class="header-pill">6 feature branches</span>
            <span class="header-pill">Frozen-model evaluation</span>
            <span class="header-pill">Research prototype</span>
          </div>
        </header>
        """)

        with gr.Row(equal_height=True):
            gr.HTML(f"""
            <div class="metric-card">
              <div class="metric-top"><span class="metric-label">Participants</span><span class="metric-icon">◎</span></div>
              <div class="metric-value">{metrics['n_participants']}</div>
              <div class="metric-foot">Across the evaluated cohort</div>
            </div>""")
            gr.HTML("""
            <div class="metric-card">
              <div class="metric-top"><span class="metric-label">Feature branches</span><span class="metric-icon">⌘</span></div>
              <div class="metric-value">06</div>
              <div class="metric-foot">Representations evaluated</div>
            </div>""")
            gr.HTML(f"""
            <div class="metric-card">
              <div class="metric-top"><span class="metric-label">Binary macro-F1</span><span class="metric-icon">◈</span></div>
              <div class="metric-value">{binary_score:.3f}</div>
              <div class="metric-foot">Selected branch · {binary_best}</div>
            </div>""")
            gr.HTML(f"""
            <div class="metric-card">
              <div class="metric-top"><span class="metric-label">Three-class macro-F1</span><span class="metric-icon">◉</span></div>
              <div class="metric-value">{three_score:.3f}</div>
              <div class="metric-foot">Selected branch · {three_best}</div>
            </div>""")

        with gr.Tabs():
            with gr.Tab("Overview"):
                gr.HTML('<div class="section-heading">Research overview</div><div class="section-subtitle">A snapshot of the evaluation setup, model selection and research scope.</div>')
                with gr.Row():
                    with gr.Column(scale=7):
                        with gr.Group(elem_classes=["panel"]):
                            gr.Markdown(evaluation_summary(metrics))
                    with gr.Column(scale=5):
                        gr.HTML("""
                        <div class="panel">
                          <h3>What we investigate</h3>
                          <p>Speech carries multiple complementary signals. This project studies six representation families:</p>
                          <ul>
                            <li>Acoustic features</li><li>CTC representations</li>
                            <li>WavLM embeddings</li><li>ASR timing features</li>
                            <li>ASR linguistic features</li><li>Text embeddings</li>
                          </ul>
                          <p>Individual branches are compared with a feature-fusion approach. Selection uses training cross-validation.</p>
                        </div>
                        """)
                gr.HTML("""
                <div class="notice">
                  <strong>Important model limitation</strong><br>
                  This container does not include the base Whisper-small checkpoint required by the saved LoRA adapter.
                  Automatic transcription of newly uploaded recordings is therefore unavailable in this build.
                  The recording workspace provides signal-level measurements and transcript-derived statistics,
                  not a trained model prediction.
                </div>
                """)

            with gr.Tab("Recording workspace"):
                gr.HTML('<div class="section-heading">Recording workspace</div><div class="section-subtitle">Explore audio characteristics and descriptive transcript measures.</div>')
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Group(elem_classes=["panel"]):
                            gr.Markdown("### 01 · Audio signal")
                            gr.Markdown("Upload a recording to estimate duration, silence runs and frame-level energy.")
                            audio = gr.Audio(label="Speech recording", type="filepath")
                            analyze = gr.Button("Analyze audio", variant="primary")
                    with gr.Column(scale=7):
                        with gr.Group(elem_classes=["panel"]):
                            gr.Markdown("### Signal measurements")
                            audio_out = gr.Markdown("Your audio summary will appear here after analysis.")
                analyze.click(audio_features, inputs=audio, outputs=audio_out)

                gr.HTML('<div style="height:12px"></div>')
                with gr.Row():
                    with gr.Column(scale=6):
                        with gr.Group(elem_classes=["panel"]):
                            gr.Markdown("### 02 · Transcript exploration")
                            gr.Markdown("Paste a verified verbatim transcript. Preserve fillers, repetitions and disfluencies.")
                            transcript = gr.Textbox(
                                label="Verified transcript", lines=8,
                                placeholder="Paste the transcript here…",
                            )
                            extract = gr.Button("Extract linguistic features", variant="primary")
                    with gr.Column(scale=6):
                        with gr.Group(elem_classes=["panel"]):
                            gr.Markdown("### Linguistic measurements")
                            text_out = gr.Markdown("Your transcript summary will appear here after extraction.")
                extract.click(transcript_features, inputs=transcript, outputs=text_out)
                gr.HTML("""
                <div class="soft-note">
                  These tools calculate descriptive features only. They do not run the project's trained
                  CTC/Whisper feature pipeline and do not produce a diagnosis or individual risk score.
                </div>
                """)

            with gr.Tab("Model performance"):
                gr.HTML('<div class="section-heading">Model performance</div><div class="section-subtitle">Held-out participant results and branch-level comparisons.</div>')
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### Binary classification · HC vs MCI + Dementia")
                    gr.Markdown("The selected branch is chosen using training cross-validation.")
                    gr.Dataframe(binary_table, interactive=False, wrap=True)
                    gr.Markdown("**Held-out classification report**")
                    gr.Textbox(value=report_text(metrics, "binary"), label="Binary report",
                               lines=9, interactive=False)
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### Three-class classification · HC / MCI / Dementia")
                    gr.Dataframe(three_table, interactive=False, wrap=True)
                    gr.Markdown("**Held-out classification report**")
                    gr.Textbox(value=report_text(metrics, "three_class"), label="Three-class report",
                               lines=11, interactive=False)

            with gr.Tab("Error analysis"):
                gr.HTML('<div class="section-heading">Error analysis</div><div class="section-subtitle">Review misclassified held-out participants and the available training curve.</div>')
                gr.HTML('<div class="notice">The records below describe errors on the held-out research cohort. They are not predictions for newly uploaded recordings.</div>')
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### Binary task · Misclassified participants")
                    gr.Dataframe(binary_errors, interactive=False, wrap=True)
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### Three-class task · Misclassified participants")
                    gr.Dataframe(three_errors, interactive=False, wrap=True)
                with gr.Group(elem_classes=["panel"]):
                    gr.Markdown("### Training curve")
                    gr.Image(value=get_training_curve(), label="Training / learning curve",
                             show_label=False)

            with gr.Tab("About"):
                gr.HTML('<div class="section-heading">About the project</div><div class="section-subtitle">Research context, evaluation details and responsible-use boundaries.</div>')
                with gr.Row():
                    with gr.Column():
                        with gr.Group(elem_classes=["panel"]):
                            gr.Markdown(
                                "### Research aim\n"
                                "Hearing the Early Signs explores speech-based representations and "
                                "explainable machine learning for research into early cognitive impairment.\n\n"
                                "### Evaluation setup\n"
                                f"- Participants: **{metrics['n_participants']}**\n"
                                f"- Training participants: **{metrics['n_participants'] - metrics['n_test']}**\n"
                                f"- Held-out participants: **{metrics['n_test']}**\n"
                                f"- Random seed: **{metrics['seed']}**\n"
                                f"- Evaluation runtime: **{metrics['runtime_s']:.1f}s**"
                            )
                    with gr.Column():
                        gr.HTML("""
                        <div class="panel">
                          <h3>Responsible use</h3>
                          <p>This is an experimental research prototype. It is not a medical diagnostic device
                          and must not be used to diagnose Alzheimer's disease, MCI or dementia, or to make
                          treatment decisions.</p>
                          <p>Reported metrics describe a research cohort and do not establish an individual's
                          clinical status. Any future clinical use would require independent validation,
                          appropriate oversight and specialist assessment.</p>
                        </div>
                        """)

        gr.HTML("""
        <div class="footer">
          <b>HEARING THE EARLY SIGNS</b><br>
          Explainable speech research · Research prototype · Not for clinical diagnosis
        </div>
        """)

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        share=False,
        show_error=True,
    )
