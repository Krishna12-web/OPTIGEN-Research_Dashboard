import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
EXPORT_DIR = ROOT / "exports"
EXPORT_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="OPTIGEN | Research Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Recorded experimental results from the OPTIGEN research runs.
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

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#202420; --panel:#30372f; --copper:#BD8565; --champ:#D5C1A4; --text:#E8E5DC; --muted:#A09F94; --line:rgba(220,207,185,.16); }
html, body, [class*="css"] { font-family:'Manrope',sans-serif; }
.stApp { background: radial-gradient(ellipse at 50% -12%,rgba(189,133,101,.12),transparent 54%), linear-gradient(145deg,#292E29,#202420 62%,#1B201C); color:var(--text); }
.block-container { max-width:1500px; padding-top:2rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#252B25; border-right:1px solid var(--line); }
[data-testid="stMetric"] { background:linear-gradient(145deg,rgba(255,255,255,.055),transparent 45%),linear-gradient(150deg,#3B423A,#303630 60%,#282E28); border:1px solid var(--line); border-radius:10px; padding:18px 20px; box-shadow:0 13px 26px rgba(0,0,0,.22),inset 0 1px 0 rgba(255,255,255,.09); }
[data-testid="stMetricLabel"] { color:#D5A487 !important; letter-spacing:1.3px; font-size:.68rem; text-transform:uppercase; }
[data-testid="stMetricValue"] { color:#E8E5DC !important; font-weight:750; }
h1,h2,h3 { color:#E8E5DC !important; letter-spacing:-.02em; }
p,li { color:#C2C0B5; }
div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:9px; overflow:hidden; }
.stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { color:#A09F94; padding:12px 16px; }
.stTabs [aria-selected="true"] { color:#D5A487 !important; border-bottom-color:#BD8565 !important; }
.stButton button, .stDownloadButton button { background:linear-gradient(145deg,#D09A77,#A76E50); color:#211F1B; border:1px solid rgba(255,255,255,.17); border-radius:6px; font-weight:700; }
.optigen-hero { padding:38px 42px; border-radius:13px; background:linear-gradient(110deg,rgba(255,255,255,.065),transparent 42%),linear-gradient(145deg,#454B42,#303730 55%,#252A25); border:1px solid rgba(220,190,160,.23); box-shadow:0 24px 48px rgba(0,0,0,.30),inset 0 1px 0 rgba(255,255,255,.14); margin-bottom:22px; }
.kicker { color:#D5A487; font:500 10px 'DM Mono',monospace; letter-spacing:3px; }
.hero-title { color:#F1EDE3; font-size:42px; font-weight:800; letter-spacing:7px; margin:10px 0 2px; }
.hero-sub { color:#D0B79F; font:12px 'DM Mono',monospace; letter-spacing:2px; }
.hero-copy { color:#E4DED2; font-size:15px; margin-top:20px; }
.note { border-left:2px solid #BD8565; padding:10px 15px; background:rgba(189,133,101,.07); color:#C2C0B5; border-radius:0 6px 6px 0; font-size:13px; }
.footer { border-top:1px solid var(--line); padding-top:20px; margin-top:35px; text-align:center; color:#A09F94; font:10px 'DM Mono',monospace; letter-spacing:1.2px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

def styled_chart(frame, x_key, y_key, title, ylabel):
    fig, ax = plt.subplots(figsize=(8.5, 4.1))
    fig.patch.set_facecolor("#323831")
    ax.set_facecolor("#323831")
    palette = ["#C58E6D", "#D4C1A0", "#929E83", "#8D8C80"]
    vals = frame[y_key].to_numpy()
    bars = ax.bar(frame[x_key].tolist(), vals, color=palette[:len(vals)], width=.56,
                  edgecolor="#D7C7B2", linewidth=.4, zorder=3)
    ax.set_title(title, color="#E8E5DC", fontsize=13, fontweight="semibold", pad=16)
    ax.set_ylabel(ylabel, color="#A09F94", fontsize=9)
    ax.tick_params(colors="#A09F94", labelsize=8)
    ax.tick_params(axis="x", labelrotation=12)
    for spine in ax.spines.values():
        spine.set_color("#51564C")
    ax.grid(axis="y", color="#494E45", linewidth=.7, alpha=.65)
    ax.set_axisbelow(True)
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", (bar.get_x()+bar.get_width()/2, h),
                    xytext=(0,6), textcoords="offset points", ha="center",
                    color="#E8E5DC", fontsize=8)
    fig.tight_layout(pad=2)
    return fig

def grouped_chart(frame, left_key, right_key, title, ylabel):
    fig, ax = plt.subplots(figsize=(8.5, 4.1))
    fig.patch.set_facecolor("#323831")
    ax.set_facecolor("#323831")
    x = np.arange(len(frame))
    width = .32
    ax.bar(x-width/2, frame[left_key], width, label="Before calibration", color="#929384", zorder=3)
    ax.bar(x+width/2, frame[right_key], width, label="After calibration", color="#BD8565", zorder=3)
    ax.set_title(title, color="#E8E5DC", fontsize=13, fontweight="semibold", pad=16)
    ax.set_ylabel(ylabel, color="#A09F94", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(frame["Configuration"], rotation=10, color="#A09F94", fontsize=8)
    ax.tick_params(axis="y", colors="#A09F94")
    for spine in ax.spines.values():
        spine.set_color("#51564C")
    ax.grid(axis="y", color="#494E45", linewidth=.7, alpha=.65)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, labelcolor="#E8E5DC", fontsize=8)
    fig.tight_layout(pad=2)
    return fig

def reliability_chart():
    fig, ax = plt.subplots(figsize=(8.5, 5))
    labels_path = ROOT / "optigen_mmlu_test.json"
    logits_files = {
        "FP16": ROOT / "optigen_fp16_test_logits.npy",
        "INT8": ROOT / "optigen_int8_test_logits.npy",
        "NF4": ROOT / "optigen_nf4_test_logits.npy",
    }
    colors = {"FP16":"#C58E6D", "INT8":"#D4C1A0", "NF4":"#929E83"}
    fig.patch.set_facecolor("#323831")
    ax.set_facecolor("#323831")
    if not labels_path.exists() or not all(p.exists() for p in logits_files.values()):
        ax.text(.5,.5,"Reliability inputs not found.\nCheck that the JSON and three NPY files are in the repository root.",
                ha="center",va="center",color="#E8E5DC",transform=ax.transAxes)
        ax.set_axis_off()
    else:
        with open(labels_path, encoding="utf-8") as f:
            records = json.load(f)
        y_true = np.asarray([r["answer"] for r in records], dtype=int)
        ax.plot([0,1],[0,1],linestyle="--",color="#B8B3A5",linewidth=1.3,label="Perfect calibration")
        for name,path in logits_files.items():
            logits = np.load(path)
            if logits.shape != (len(y_true),4):
                continue
            z = logits / TEMPERATURES[name]
            z -= z.max(axis=1,keepdims=True)
            probs = np.exp(z)
            probs /= probs.sum(axis=1,keepdims=True)
            conf = probs.max(axis=1)
            correct = (probs.argmax(axis=1)==y_true).astype(float)
            edges = np.linspace(0,1,16)
            bx,by=[],[]
            for i in range(15):
                mask=(conf>=edges[i]) & ((conf<=edges[i+1]) if i==14 else (conf<edges[i+1]))
                if mask.any():
                    bx.append(float(conf[mask].mean()))
                    by.append(float(correct[mask].mean()))
            ax.plot(bx,by,marker="o",markersize=4,linewidth=1.8,color=colors[name],label=name)
        ax.set_xlim(0,1); ax.set_ylim(0,1)
        ax.set_xlabel("Mean predicted confidence",color="#A09F94")
        ax.set_ylabel("Observed accuracy",color="#A09F94")
        ax.legend(frameon=False,labelcolor="#E8E5DC",fontsize=8)
        ax.grid(color="#494E45",alpha=.4)
    ax.tick_params(colors="#A09F94")
    for spine in ax.spines.values():
        spine.set_color("#51564C")
    fig.tight_layout(pad=2)
    return fig

def build_exports():
    tables = {"performance":performance,"quality":quality,"uncertainty":entropy,"calibration":calibration,"statistical_analysis":statistics_data}
    for name, frame in tables.items():
        frame.to_csv(EXPORT_DIR / f"{name}.csv", index=False)
    master = {
        "project":"OPTIGEN",
        "full_name":"Optimized Generative Intelligence",
        "base_model":"Qwen2.5-1.5B-Instruct",
        "hardware":"NVIDIA Tesla T4",
        "datasets":{"language_modeling":"WikiText-2 raw test, sampled-window evaluation","confidence_calibration":"MMLU four-choice evaluation"},
        "sample_sizes":{"WikiText-2_windows":100,"WikiText-2_sequence_length":256,"WikiText-2_evaluated_tokens":25500,"MMLU_calibration":256,"MMLU_test":512,"Entropy_prompts":5,"Entropy_tokens_per_response":48},
        "performance":performance.to_dict("records"),
        "quality":quality.to_dict("records"),
        "uncertainty":entropy.to_dict("records"),
        "calibration":calibration.to_dict("records"),
        "statistical_analysis":statistics_data.to_dict("records"),
        "measurement_notes":[
            "FP16 parameter storage was calculated from tensor sizes; quantized model footprint used get_memory_footprint(). These are not strictly identical accounting methods.",
            "Peak generation GPU allocation and model footprint are separate metrics.",
            "WikiText-2 perplexity was measured on 100 sampled 256-token windows, not the full official test split.",
            "Entropy was measured on independently generated responses and is exploratory, not a same-prefix controlled comparison.",
            "MMLU calibration used 256 validation questions and evaluated on 512 test questions.",
            "Temperature scaling was fit on the calibration split; reported metrics are on the test split.",
            "The dashboard presents recorded results; it does not run the language model live."
        ]
    }
    (EXPORT_DIR / "master_results.json").write_text(json.dumps(master,indent=2),encoding="utf-8")
    bundle = EXPORT_DIR / "OPTIGEN_results_bundle.zip"
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as zf:
        for p in EXPORT_DIR.iterdir():
            if p.is_file() and p != bundle:
                zf.write(p,p.name)
    return bundle

bundle_path = build_exports()

st.markdown("""
<div class="optigen-hero">
  <div class="kicker">RESEARCH SYSTEM / PROJECT 4210</div>
  <div class="hero-title">OPTIGEN</div>
  <div class="hero-sub">OPTIMIZED GENERATIVE INTELLIGENCE</div>
  <div style="width:74px;height:2px;background:#BD8565;margin:22px 0"></div>
  <div class="hero-copy">Efficient and Uncertainty-Aware Generative AI</div>
  <div class="kicker" style="margin-top:22px;letter-spacing:1.5px">QWEN 2.5 / 1.5B &nbsp; · &nbsp; NVIDIA TESLA T4 &nbsp; · &nbsp; RESEARCH EDITION</div>
</div>
""", unsafe_allow_html=True)

st.caption("A comparative study of computational efficiency, language-model quality and probabilistic reliability.")
m1,m2,m3,m4 = st.columns(4)
m1.metric("BASE MODEL","Qwen 1.5B","1.544 billion parameters")
m2.metric("HARDWARE","Tesla T4","14.56 GB GPU memory")
m3.metric("DATASETS","02","WikiText-2 / MMLU")
m4.metric("PRECISION METHODS","03","FP16 / INT8 / NF4")

tabs = st.tabs(["Overview","Performance","Model quality","Uncertainty","Calibration","Statistical analysis","Model inspector","Research files"])

with tabs[0]:
    st.subheader("Research overview")
    st.write("OPTIGEN studies how quantization affects the computational efficiency, predictive quality and confidence calibration of a generative language model.")
    st.dataframe(performance, use_container_width=True, hide_index=True)
    st.markdown("#### Main findings")
    st.markdown("""
    - FP16 had the highest measured generation throughput in this setup.
    - NF4 had the smallest reported model footprint.
    - INT8 threshold 6 had the lowest calibrated ECE.
    - INT8 and FP16 accuracy were not significantly different in the current paired test.
    """)
    st.markdown('<div class="note"><b>Scope:</b> Findings are specific to Qwen2.5-1.5B-Instruct, one NVIDIA Tesla T4 environment and the documented evaluation samples.</div>',unsafe_allow_html=True)

with tabs[1]:
    st.subheader("Computational performance")
    st.dataframe(performance,use_container_width=True,hide_index=True)
    c1,c2=st.columns(2)
    with c1: st.pyplot(styled_chart(performance,"Configuration","Latency (sec)","Inference latency","Seconds"),use_container_width=True)
    with c2: st.pyplot(styled_chart(performance,"Configuration","Throughput (tok/sec)","Generation throughput","Tokens per second"),use_container_width=True)
    c3,c4=st.columns(2)
    with c3: st.pyplot(styled_chart(performance,"Configuration","Peak GPU memory (GB)","Peak GPU allocation","GB"),use_container_width=True)
    with c4: st.pyplot(styled_chart(performance,"Configuration","Model footprint (GB)","Reported model footprint","GB"),use_container_width=True)
    st.info("FP16 parameter storage was calculated from tensor sizes, while quantized footprints use the model's reported memory footprint. Model footprint and peak GPU allocation are distinct measures.")

with tabs[2]:
    st.subheader("Language-modeling quality")
    st.write("WikiText-2 raw test: 100 sampled windows, 256 tokens per window, 25,500 evaluated next-token targets.")
    st.dataframe(quality,use_container_width=True,hide_index=True)
    st.pyplot(styled_chart(quality,"Configuration","Perplexity","Sampled-window perplexity","Perplexity"),use_container_width=True)
    st.caption("Lower perplexity is better on the evaluated text. These are sampled-window results, not full WikiText-2 test-set perplexity.")

with tabs[3]:
    st.subheader("Predictive uncertainty")
    st.write("Exploratory token-level estimates using five fixed prompts and 48 generated tokens per response.")
    st.dataframe(entropy,use_container_width=True,hide_index=True)
    c1,c2=st.columns(2)
    with c1: st.pyplot(styled_chart(entropy,"Configuration","Mean entropy","Mean predictive entropy","Entropy"),use_container_width=True)
    with c2: st.pyplot(styled_chart(entropy,"Configuration","Mean max-token probability","Mean maximum token probability","Probability"),use_container_width=True)
    st.info("Higher entropy means a more dispersed next-token distribution. Responses were generated independently for each precision; this is not a controlled same-prefix comparison.")

with tabs[4]:
    st.subheader("Confidence calibration")
    st.write("MMLU four-choice setup: 256 validation questions for temperature fitting; 512 test questions for evaluation; 15-bin ECE.")
    st.dataframe(calibration,use_container_width=True,hide_index=True)
    c1,c2=st.columns(2)
    with c1: st.pyplot(grouped_chart(calibration,"Raw ECE","Calibrated ECE","Expected calibration error","ECE · lower is better"),use_container_width=True)
    with c2: st.pyplot(grouped_chart(calibration,"Raw Brier","Calibrated Brier","Brier score","Brier · lower is better"),use_container_width=True)
    st.markdown("#### Reliability diagram")
    st.pyplot(reliability_chart(),use_container_width=True)
    st.caption("Temperature scaling was fit on the validation split and applied to the separate test split. It changes confidence probabilities but does not change the predicted class.")

with tabs[5]:
    st.subheader("Pairwise statistical comparison")
    st.write("Paired accuracy comparisons on the same 512 MMLU test questions. Bootstrap confidence intervals: 10,000 resamples. P-values: exact paired binomial tests with Holm adjustment across three comparisons.")
    st.dataframe(statistics_data,use_container_width=True,hide_index=True)
    st.info("INT8 versus FP16 was not significant after correction. NF4 had lower observed accuracy than FP16 and INT8 in this sample.")

with tabs[6]:
    st.subheader("Configuration explorer")
    selected = st.selectbox("Select configuration",list(CONFIG_DETAILS))
    st.json(CONFIG_DETAILS[selected])
    st.caption("This inspector presents recorded results. It does not load or run the model live.")

with tabs[7]:
    st.subheader("Research files")
    st.write("Download reproducible result tables and the machine-readable summary.")
    for name,frame in {
        "Performance":performance,"Quality":quality,"Uncertainty":entropy,
        "Calibration":calibration,"Statistical analysis":statistics_data
    }.items():
        with st.expander(name):
            st.dataframe(frame,use_container_width=True,hide_index=True)
            st.download_button(f"Download {name} CSV",frame.to_csv(index=False).encode("utf-8"),
                               file_name=f"{name.lower().replace(' ','_')}.csv",mime="text/csv")
    st.download_button("Download OPTIGEN results bundle",bundle_path.read_bytes(),
                       file_name="OPTIGEN_results_bundle.zip",mime="application/zip")

st.markdown('<div class="footer">OPTIGEN · OPTIMIZED GENERATIVE INTELLIGENCE<br><br>RESEARCH PROTOTYPE / QWEN 2.5 / NVIDIA TESLA T4<br><br>EFFICIENT GENERATIVE AI · PROBABILISTIC MACHINE LEARNING</div>',unsafe_allow_html=True)
