---
title: OPTIGEN Research Dashboard
description: Efficient and uncertainty-aware generative AI research dashboard.
sdk: gradio
sdk_version: 6.30.0
python_version: 3.11
app_file: app.py
license: mit
---

# OPTIGEN

**Optimized Generative Intelligence**

OPTIGEN is a research dashboard comparing FP16, INT8 and NF4 configurations of Qwen2.5-1.5B-Instruct across computational performance, sampled-window WikiText-2 perplexity, token-level predictive entropy and MMLU confidence calibration.

## Evaluation setup

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- Experimental GPU: NVIDIA Tesla T4
- Language-modeling evaluation: 100 sampled WikiText-2 windows of 256 tokens each
- Calibration: 256 MMLU validation questions
- Test evaluation: 512 MMLU test questions
- Calibration method: scalar temperature scaling
- ECE: 15 bins

## Important limitations

- WikiText-2 values are from sampled windows, not the full official test split.
- FP16 parameter storage and quantized model footprint use different accounting methods, so they should not be interpreted as perfectly equivalent storage measures.
- Generation-time entropy was measured on independently generated sequences, not identical token prefixes.
- The dashboard displays stored experimental results. It does not load or serve the language model for live inference.
- Findings are specific to this model, hardware and sample setup.

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

## Optional reliability diagram data

The recorded MMLU test logits are stored in the repository root and are used to render the reliability diagram:

- `optigen_mmlu_test.json`
- `optigen_fp16_test_logits.npy`
- `optigen_int8_test_logits.npy`
- `optigen_nf4_test_logits.npy`

If they are absent, the rest of the dashboard remains available and the reliability panel explains which files are missing.
