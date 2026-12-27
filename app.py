import json
import zipfile
from pathlib import Path
import os

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT
EXPORT_DIR = ROOT / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------------------
# Experimental results recorded during the OPTIGEN notebook runs
# ------------------------------------------------------------
performance = pd.DataFrame([
    {"Configuration": "FP16", "Model footprint (GB)": 2.875392, "Peak GPU memory (GB)": 2.892024, "Latency (sec)": 3.354932, "Throughput (tok/sec)": 29.808085},
    {"Configuration": "INT8 (threshold 6)", "Model footprint (GB)": 1.655178, "Peak GPU memory (GB)": 4.567012, "Latency (sec)": 14.574582, "Throughput (tok/sec)": 6.861479},
    {"Configuration": "INT8 (threshold 0)", "Model footprint (GB)": 1.655178, "Peak GPU memory (GB)": 4.558272, "Latency (sec)": 7.937862, "Throughput (tok/sec)": 12.598120},
    {"Configuration": "NF4", "Model footprint (GB)": 1.045070, "Peak GPU memory (GB)": 3.984910, "Latency (sec)": 4.883498, "Throughput (tok/sec)": 20.477587},
])

quality = pd.DataFrame([
    {"Configuration": "FP16", "Perplexity": 16.092748, "Average NLL": 2.778369, "Peak evaluation memory (GB)": 6.122683},
    {"Configuration": "INT8 (threshold 6)", "Perplexity": 16.233964, "Average NLL": 2.787106, "Peak evaluation memory (GB)": 4.913703},
    {"Configuration": "INT8 (threshold 0)", "Perplexity": 16.792853, "Average NLL": 2.820953, "Peak evaluation memory (GB)": 4.913538},
    {"Configuration": "NF4", "Perplexity": 17.677205, "Average NLL": 2.872276, "Peak evaluation memory (GB)": 4.412627},
])

entropy = pd.DataFrame([
    {"Configuration": "FP16", "Mean entropy": 0.791795, "Normalized entropy": 0.066363, "Mean max-token probability": 0.766276},
    {"Configuration": "INT8 (threshold 6)", "Mean entropy": 0.781423, "Normalized entropy": 0.065494, "Mean max-token probability": 0.765380},
    {"Configuration": "INT8 (threshold 0)", "Mean entropy": 0.934307, "Normalized entropy": 0.078308, "Mean max-token probability": 0.723198},
    {"Configuration": "NF4", "Mean entropy": 0.995255, "Normalized entropy": 0.083416, "Mean max-token probability": 0.690272},
])

calibration = pd.DataFrame([
    {"Configuration": "FP16", "Temperature": 5.820131, "Accuracy (%)": 56.4453, "Raw ECE": 0.361653, "Calibrated ECE": 0.060945, "Raw NLL": 3.043288, "Calibrated NLL": 1.069621, "Raw Brier": 0.764943, "Calibrated Brier": 0.565435},
    {"Configuration": "INT8 (threshold 6)", "Temperature": 5.710571, "Accuracy (%)": 57.4219, "Raw ECE": 0.356853, "Calibrated ECE": 0.054711, "Raw NLL": 3.026030, "Calibrated NLL": 1.062117, "Raw Brier": 0.766996, "Calibrated Brier": 0.560709},
    {"Configuration": "NF4", "Temperature": 5.108756, "Accuracy (%)": 52.3438, "Raw ECE": 0.396603, "Calibrated ECE": 0.065769, "Raw NLL": 2.971815, "Calibrated NLL": 1.152413, "Raw Brier": 0.836605, "Calibrated Brier": 0.610093},
])

statistics_data = pd.DataFrame([
    {"Comparison": "INT8 vs FP16", "Accuracy difference (pp)": 0.976562, "95% CI": "[-0.586, 2.734]", "Holm-adjusted p-value": 0.359283, "Significant at 0.05": "No"},
    {"Comparison": "NF4 vs FP16", "Accuracy difference (pp)": -4.101562, "95% CI": "[-7.227, -0.977]", "Holm-adjusted p-value": 0.025005, "Significant at 0.05": "Yes"},
    {"Comparison": "NF4 vs INT8", "Accuracy difference (pp)": -5.078125, "95% CI": "[-8.398, -1.758]", "Holm-adjusted p-value": 0.011509, "Significant at 0.05": "Yes"},
])

TEMPERATURES = {"FP16": 5.8201307549, "INT8": 5.7105707643, "NF4": 5.1087556529}

CONFIG_DETAILS = {
    "FP16": {"Precision": "FP16", "Model": "Qwen2.5-1.5B-Instruct", "Hardware": "NVIDIA Tesla T4", "Parameter storage (GB)": 2.875392, "Peak generation GPU allocation (GB)": 2.892024, "Latency (sec)": 3.354932, "Throughput (tokens/sec)": 29.808085, "WikiText-2 sampled perplexity": 16.092748, "Mean token entropy": 0.791795, "MMLU test accuracy (%)": 56.4453, "Calibrated ECE": 0.060945, "Temperature": 5.820131},
    "INT8 (threshold 6)": {"Precision": "INT8", "Threshold": 6.0, "Model": "Qwen2.5-1.5B-Instruct", "Hardware": "NVIDIA Tesla T4", "Reported model footprint (GB)": 1.655178, "Peak generation GPU allocation (GB)": 4.567012, "Latency (sec)": 14.574582, "Throughput (tokens/sec)": 6.861479, "WikiText-2 sampled perplexity": 16.233964, "Mean token entropy": 0.781423, "MMLU test accuracy (%)": 57.4219, "Calibrated ECE": 0.054711, "Temperature": 5.710571},
    "INT8 (threshold 0)": {"Precision": "INT8", "Threshold": 0.0, "Model": "Qwen2.5-1.5B-Instruct", "Hardware": "NVIDIA Tesla T4", "Reported model footprint (GB)": 1.655178, "Peak generation GPU allocation (GB)": 4.558272, "Latency (sec)": 7.937862, "Throughput (tokens/sec)": 12.598120, "WikiText-2 sampled perplexity": 16.792853, "Mean token entropy": 0.934307},
    "NF4": {"Precision": "NF4", "Compute dtype": "FP16", "Model": "Qwen2.5-1.5B-Instruct", "Hardware": "NVIDIA Tesla T4", "Reported model footprint (GB)": 1.045070, "Peak generation GPU allocation (GB)": 3.984910, "Latency (sec)": 4.883498, "Throughput (tokens/sec)": 20.477587, "WikiText-2 sampled perplexity": 17.677205, "Mean token entropy": 0.995255, "MMLU test accuracy (%)": 52.3438, "Calibrated ECE": 0.065769, "Temperature": 5.108756},
}

# Export reproducible tables and a machine-readable summary at app startup.
TABLES = {
    "performance": performance,
    "quality": quality,
    "uncertainty": entropy,
    "calibration": calibration,
    "statistical_analysis": statistics_data,
}
for name, frame in TABLES.items():
    frame.to_csv(EXPORT_DIR / f"{name}.csv", index=False)

master = {
    "project": "OPTIGEN",
    "full_name": "Optimized Generative Intelligence",
    "base_model": "Qwen2.5-1.5B-Instruct",
    "hardware": "NVIDIA Tesla T4",
    "datasets": {
        "language_modeling": "WikiText-2 raw test, sampled-window evaluation",
        "confidence_calibration": "MMLU four-choice evaluation",
    },
    "sample_sizes": {
        "WikiText-2_windows": 100,
        "WikiText-2_sequence_length": 256,
        "WikiText-2_evaluated_tokens": 25500,
        "MMLU_calibration": 256,
        "MMLU_test": 512,
        "Entropy_prompts": 5,
        "Entropy_tokens_per_response": 48,
    },
    "performance": performance.to_dict("records"),
    "quality": quality.to_dict("records"),
    "uncertainty": entropy.to_dict("records"),
    "calibration": calibration.to_dict("records"),
    "statistical_analysis": statistics_data.to_dict("records"),
    "measurement_notes": [
        "FP16 parameter storage was calculated from tensor sizes; quantized model footprint used get_memory_footprint(). These are not strictly identical accounting methods.",
        "Peak generation GPU allocation and model footprint are separate metrics.",
        "WikiText-2 perplexity was measured on 100 sampled 256-token windows, not the full official test split.",
        "Entropy was measured on independently generated responses and is exploratory, not a same-prefix controlled comparison.",
        "MMLU calibration used 256 validation questions and evaluated on 512 test questions.",
        "Temperature scaling was fit on the calibration split; reported metrics are on the test split.",
        "The dashboard presents recorded results; it does not run the language model live.",
    ],
}
with open(EXPORT_DIR / "master_results.json", "w", encoding="utf-8") as f:
    json.dump(master, f, indent=2)

# ------------------------------------------------------------
# Chart styling
# ------------------------------------------------------------
PALETTE = ["#C58E6D", "#D4C1A0", "#929E83", "#8D8C80"]
BG = "#323831"
FG = "#E8E5DC"
MUTED = "#A09F94"
GRID = "#494E45"


def style_axes(fig, ax, title, ylabel):
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_title(title, color=FG, fontsize=13, fontweight="semibold", pad=16)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.tick_params(colors=MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#51564C")
        spine.set_linewidth(0.7)
    ax.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.65)
    ax.set_axisbelow(True)
    return fig, ax


def bar_chart(frame, x_key, y_key, title, ylabel):
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    values = frame[y_key].to_numpy()
    labels = frame[x_key].tolist()
    bars = ax.bar(labels, values, color=PALETTE[:len(values)], width=0.56,
                  edgecolor="#D7C7B2", linewidth=0.4, zorder=3)
    style_axes(fig, ax, title, ylabel)
    ax.tick_params(axis="x", labelrotation=12)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 6), textcoords="offset points", ha="center",
                    color=FG, fontsize=8)
    fig.tight_layout(pad=2)
    return fig


def grouped_chart(frame, left_key, right_key, title, ylabel):
    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    x = np.arange(len(frame))
    width = 0.32
    ax.bar(x - width/2, frame[left_key], width, label="Before calibration", color="#929384", zorder=3)
    ax.bar(x + width/2, frame[right_key], width, label="After calibration", color="#BD8565", zorder=3)
    style_axes(fig, ax, title, ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(frame["Configuration"], rotation=10)
    ax.legend(frameon=False, labelcolor=FG, fontsize=8)
    fig.tight_layout(pad=2)
    return fig


def reliability_chart():
    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    colors = {"FP16": "#C58E6D", "INT8": "#D4C1A0", "NF4": "#929E83"}
    labels_path = DATA_DIR / "optigen_mmlu_test.json"
    logits_files = {
        "FP16": DATA_DIR / "optigen_fp16_test_logits.npy",
        "INT8": DATA_DIR / "optigen_int8_test_logits.npy",
        "NF4": DATA_DIR / "optigen_nf4_test_logits.npy",
    }
    if not labels_path.exists() or not all(p.exists() for p in logits_files.values()):
        ax.text(0.5, 0.5,
                "Reliability inputs not bundled.\nAdd the MMLU test JSON and three test-logit .npy files to data/.",
                ha="center", va="center", color=FG, fontsize=10, transform=ax.transAxes)
        ax.set_axis_off()
    else:
        with open(labels_path, encoding="utf-8") as f:
            records = json.load(f)
        y_true = np.asarray([r["answer"] for r in records], dtype=int)
        ax.plot([0, 1], [0, 1], linestyle="--", color="#B8B3A5", linewidth=1.3, label="Perfect calibration")
        for name, path in logits_files.items():
            logits = np.load(path)
            if logits.shape != (len(y_true), 4):
                continue
            z = logits / TEMPERATURES[name]
            z = z - z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p = p / p.sum(axis=1, keepdims=True)
            conf = p.max(axis=1)
            pred = p.argmax(axis=1)
            correct = (pred == y_true).astype(float)
            edges = np.linspace(0, 1, 16)
            bx, by = [], []
            for i in range(15):
                mask = (conf >= edges[i]) & ((conf <= edges[i+1]) if i == 14 else (conf < edges[i+1]))
                if mask.any():
                    bx.append(float(conf[mask].mean()))
                    by.append(float(correct[mask].mean()))
            ax.plot(bx, by, marker="o", markersize=4, linewidth=1.8, color=colors[name], label=name)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Mean predicted confidence", color=MUTED)
        ax.set_ylabel("Observed accuracy", color=MUTED)
        ax.legend(frameon=False, labelcolor=FG, fontsize=8)
        ax.grid(color=GRID, alpha=0.4)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.tick_params(colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#51564C")
    fig.tight_layout(pad=2)
    return fig


def inspect_configuration(name):
    return CONFIG_DETAILS[name]


def export_bundle():
    archive_path = EXPORT_DIR / "OPTIGEN_results_bundle.zip"
    with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in EXPORT_DIR.rglob("*"):
            if path.is_file() and path != archive_path:
                zf.write(path, path.relative_to(EXPORT_DIR))
    return str(archive_path)

BUNDLE_PATH = export_bundle()

# ------------------------------------------------------------
# PBR-inspired interface styling
# ------------------------------------------------------------
CSS = """
:root{--bg:#202420;--panel:#323831;--copper:#BD8565;--copper2:#D5A487;--text:#E8E5DC;--muted:#A09F94;--line:rgba(220,207,185,.16)}
.gradio-container{max-width:1500px!important;margin:auto!important;background:radial-gradient(ellipse at 50% -12%,rgba(189,133,101,.13),transparent 54%),linear-gradient(145deg,#292E29,#202420 62%,#1B201C)!important;color:var(--text)!important;font-family:Inter,'Segoe UI',sans-serif!important}
#optigen-header{position:relative;isolation:isolate;overflow:hidden;padding:42px 46px;border-radius:13px;background:linear-gradient(110deg,rgba(255,255,255,.065),transparent 42%),linear-gradient(145deg,#454B42,#303730 55%,#252A25);border:1px solid rgba(220,190,160,.23);box-shadow:0 24px 48px rgba(0,0,0,.34),0 5px 12px rgba(0,0,0,.18),inset 0 1px 0 rgba(255,255,255,.17),inset 0 -1px 0 rgba(0,0,0,.35);margin-bottom:22px}
#optigen-header:before{content:'';position:absolute;inset:0;background:linear-gradient(105deg,transparent 12%,rgba(255,255,255,.055) 34%,transparent 55%);pointer-events:none;z-index:-1}
#optigen-header:after{content:'';position:absolute;left:0;right:0;bottom:0;height:28%;background:linear-gradient(180deg,transparent,rgba(205,170,139,.055),rgba(255,255,255,.025));border-top:1px solid rgba(255,255,255,.07);pointer-events:none}
#optigen-header h1{color:#F1EDE3!important;font-size:44px!important;font-weight:750!important;letter-spacing:6px!important;margin:0 0 6px!important;text-shadow:0 2px 5px rgba(0,0,0,.35)}
#optigen-header p{color:#C7B8A6!important}
.optigen-card{position:relative;overflow:hidden;min-height:116px;padding:21px;border-radius:10px;background:linear-gradient(145deg,rgba(255,255,255,.07),transparent 45%),linear-gradient(150deg,#3B423A,#303630 60%,#282E28);border:1px solid rgba(220,207,185,.17);box-shadow:0 13px 26px rgba(0,0,0,.25),0 3px 7px rgba(0,0,0,.16),inset 0 1px 0 rgba(255,255,255,.13),inset 0 -1px 0 rgba(0,0,0,.3);transition:all .22s ease}
.optigen-card:before{content:'';position:absolute;left:0;right:0;top:0;height:1px;background:linear-gradient(90deg,transparent,rgba(255,255,255,.36),transparent)}
.optigen-card:after{content:'';position:absolute;left:0;right:0;bottom:0;height:23%;background:linear-gradient(180deg,transparent,rgba(190,140,110,.045));pointer-events:none}
.optigen-card:hover{transform:translateY(-3px);border-color:rgba(213,164,135,.45);box-shadow:0 20px 35px rgba(0,0,0,.32),inset 0 1px 0 rgba(255,255,255,.15)}
.card-label{color:#D5A487;font-size:10px;font-weight:700;letter-spacing:2px}.card-value{color:#E8E5DC;font-size:25px;font-weight:650;margin-top:13px}.card-description{color:#A09F94;font-size:12px;margin-top:7px}
h1,h2,h3{color:#E8E5DC!important}h2{font-size:22px!important;font-weight:650!important}p{color:#C2C0B5}
.tab-nav{border-bottom:1px solid var(--line)!important;gap:6px!important;margin-bottom:20px!important}.tab-nav button{background:transparent!important;color:#A09F94!important;border:none!important;border-bottom:2px solid transparent!important;border-radius:0!important;padding:12px 15px!important}.tab-nav button:hover{color:#D5A487!important}.tab-nav button.selected{color:#D5A487!important;border-bottom:2px solid #BD8565!important;background:linear-gradient(180deg,rgba(190,135,104,.09),transparent)!important}
table{background:#303630!important;border:1px solid var(--line)!important;border-radius:8px!important;overflow:hidden}thead th{background:#41473E!important;color:#D5A487!important;font-size:10px!important;letter-spacing:.7px;text-transform:uppercase;border-bottom:1px solid var(--line)!important}tbody td{color:#E8E5DC!important;border-bottom:1px solid rgba(255,255,255,.05)!important}tbody tr:hover td{background:rgba(190,135,104,.07)!important}
.plot-container,.gradio-plot{background:#323831!important;border:1px solid var(--line)!important;border-radius:10px!important;box-shadow:0 10px 23px rgba(0,0,0,.21),inset 0 1px 0 rgba(255,255,255,.06)}
.gradio-container button.primary{background:linear-gradient(145deg,#D09A77,#A76E50)!important;color:#211F1B!important;border:1px solid rgba(255,255,255,.17)!important;box-shadow:0 5px 12px rgba(0,0,0,.21),inset 0 1px 0 rgba(255,255,255,.24)}
input,textarea,select{background:#292E29!important;color:#E8E5DC!important;border:1px solid var(--line)!important;border-radius:7px!important}
#optigen-footer{border-top:1px solid var(--line);padding:22px 0;margin-top:25px;color:#A09F94;font-size:10px;letter-spacing:1.1px;text-align:center}
"""

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.orange,
    secondary_hue=gr.themes.colors.stone,
    neutral_hue=gr.themes.colors.stone,
)

HEADER = """
<div id="optigen-header">
  <div style="position:relative;z-index:2">
    <div style="color:#D5A487;font-size:10px;letter-spacing:4px;font-weight:700;margin-bottom:15px">RESEARCH SYSTEM / PROJECT 4210</div>
    <h1>OPTIGEN</h1>
    <p style="font-size:12px;letter-spacing:3px;color:#D0B79F">OPTIMIZED GENERATIVE INTELLIGENCE</p>
    <div style="width:74px;height:2px;background:#BD8565;margin:24px 0"></div>
    <p style="font-size:15px;color:#E4DED2;letter-spacing:.4px">Efficient and Uncertainty-Aware Generative AI</p>
    <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:24px">
      <span style="border:1px solid rgba(220,190,160,.3);padding:8px 12px;border-radius:4px;font-size:10px;color:#D8C7B4;letter-spacing:1px">QWEN 2.5 / 1.5B</span>
      <span style="border:1px solid rgba(220,190,160,.3);padding:8px 12px;border-radius:4px;font-size:10px;color:#D8C7B4;letter-spacing:1px">NVIDIA TESLA T4</span>
      <span style="border:1px solid rgba(220,190,160,.3);padding:8px 12px;border-radius:4px;font-size:10px;color:#D8C7B4;letter-spacing:1px">RESEARCH EDITION</span>
    </div>
  </div>
</div>
"""


def kpi(label, value, detail):
    return f'<div class="optigen-card"><div class="card-label">{label}</div><div class="card-value">{value}</div><div class="card-description">{detail}</div></div>'

# ------------------------------------------------------------
# Gradio application
# ------------------------------------------------------------
with gr.Blocks(title="OPTIGEN | Research Intelligence", theme=THEME, css=CSS) as demo:
    gr.HTML(HEADER)
    gr.Markdown("### EXPERIMENTAL RESEARCH ENVIRONMENT")
    gr.Markdown("A comparative study of computational efficiency, language-model quality and probabilistic reliability.")

    with gr.Row():
        gr.HTML(kpi("BASE MODEL", "Qwen 1.5B", "1.544 billion parameters"))
        gr.HTML(kpi("HARDWARE", "Tesla T4", "14.56 GB GPU memory"))
        gr.HTML(kpi("DATASETS", "02", "WikiText-2 / MMLU"))
        gr.HTML(kpi("PRECISION METHODS", "03", "FP16 / INT8 / NF4"))

    with gr.Tabs():
        with gr.Tab("Overview"):
            gr.Markdown("## Research overview")
            gr.Markdown("OPTIGEN studies how quantization affects the computational efficiency, predictive quality and confidence calibration of a generative language model.")
            gr.Dataframe(performance, label="Performance comparison", interactive=False)
            gr.Markdown("### Main findings")
            gr.Markdown("- FP16 had the highest measured generation throughput in this setup.\n- NF4 had the smallest reported model footprint.\n- INT8 threshold 6 had the lowest calibrated ECE.\n- INT8 and FP16 accuracy were not significantly different in the current paired test.")
            gr.Markdown("**Scope:** findings are specific to Qwen2.5-1.5B-Instruct, one NVIDIA Tesla T4 environment and the documented evaluation samples.")

        with gr.Tab("Performance"):
            gr.Markdown("## Computational performance")
            gr.Dataframe(performance, interactive=False)
            with gr.Row():
                gr.Plot(value=bar_chart(performance, "Configuration", "Latency (sec)", "Inference latency", "Seconds"))
                gr.Plot(value=bar_chart(performance, "Configuration", "Throughput (tok/sec)", "Generation throughput", "Tokens per second"))
            with gr.Row():
                gr.Plot(value=bar_chart(performance, "Configuration", "Peak GPU memory (GB)", "Peak GPU allocation", "GB"))
                gr.Plot(value=bar_chart(performance, "Configuration", "Model footprint (GB)", "Reported model footprint", "GB"))
            gr.Markdown("**Note:** FP16 parameter storage was calculated from tensor sizes, while quantized footprints use the model's reported memory footprint. Model footprint and peak GPU allocation are distinct measures.")

        with gr.Tab("Model quality"):
            gr.Markdown("## Language-modeling quality")
            gr.Markdown("WikiText-2 raw test: 100 sampled windows, 256 tokens per window, 25,500 evaluated next-token targets.")
            gr.Dataframe(quality, interactive=False)
            gr.Plot(value=bar_chart(quality, "Configuration", "Perplexity", "Sampled-window perplexity", "Perplexity"))
            gr.Markdown("Lower perplexity is better on the evaluated text. These are sampled-window results, not full WikiText-2 test-set perplexity.")

        with gr.Tab("Uncertainty"):
            gr.Markdown("## Predictive uncertainty")
            gr.Markdown("Exploratory token-level estimates using five fixed prompts and 48 generated tokens per response.")
            gr.Dataframe(entropy, interactive=False)
            with gr.Row():
                gr.Plot(value=bar_chart(entropy, "Configuration", "Mean entropy", "Mean predictive entropy", "Entropy"))
                gr.Plot(value=bar_chart(entropy, "Configuration", "Mean max-token probability", "Mean maximum token probability", "Probability"))
            gr.Markdown("Higher entropy means a more dispersed next-token distribution. Responses were generated independently for each precision; this is not a controlled same-prefix comparison.")

        with gr.Tab("Calibration"):
            gr.Markdown("## Confidence calibration")
            gr.Markdown("MMLU four-choice setup: 256 validation questions for temperature fitting; 512 test questions for evaluation; 15-bin ECE.")
            gr.Dataframe(calibration, interactive=False)
            gr.Plot(value=grouped_chart(calibration, "Raw ECE", "Calibrated ECE", "Expected calibration error", "ECE · lower is better"))
            gr.Plot(value=grouped_chart(calibration, "Raw Brier", "Calibrated Brier", "Brier score", "Brier · lower is better"))
            gr.Markdown("### Reliability diagram")
            gr.Plot(value=reliability_chart())
            gr.Markdown("Temperature scaling was fit on the validation split and applied to the separate test split. It changes confidence probabilities but does not change the predicted class.")

        with gr.Tab("Statistical analysis"):
            gr.Markdown("## Pairwise statistical comparison")
            gr.Markdown("Paired accuracy comparisons on the same 512 MMLU test questions. Bootstrap confidence intervals: 10,000 resamples. P-values: exact paired binomial tests with Holm adjustment across three comparisons.")
            gr.Dataframe(statistics_data, interactive=False)
            gr.Markdown("INT8 versus FP16 was not significant after correction. NF4 had lower observed accuracy than FP16 and INT8 in this sample.")

        with gr.Tab("Model inspector"):
            gr.Markdown("## Configuration explorer")
            selector = gr.Dropdown(choices=list(CONFIG_DETAILS), value="FP16", label="Select configuration")
            inspector = gr.JSON(value=CONFIG_DETAILS["FP16"], label="Recorded experimental measurements")
            selector.change(inspect_configuration, inputs=selector, outputs=inspector)
            gr.Markdown("This inspector presents recorded results. It does not load or run the model live.")

        with gr.Tab("Research files"):
            gr.Markdown("## Download research tables")
            for name, frame in TABLES.items():
                gr.Markdown(f"### {name.replace('_', ' ').title()}")
                gr.Dataframe(frame, interactive=False)
            gr.File(value=BUNDLE_PATH, label="Download OPTIGEN results bundle", interactive=False)

    gr.HTML('<div id="optigen-footer">OPTIGEN · OPTIMIZED GENERATIVE INTELLIGENCE<br><br>RESEARCH PROTOTYPE / QWEN 2.5 / NVIDIA TESLA T4<br><br>EFFICIENT GENERATIVE AI · PROBABILISTIC MACHINE LEARNING</div>')

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
