# LFM3 — public submission companion

**[Open the notebook](Helpy_LFM3_MD_NAJMUL_HOSSAIN.ipynb)** · [Download the notebook](https://raw.githubusercontent.com/hossain0707/elice-helpy-learning-assistant-mini-project/main/submission/Helpy_LFM3_MD_NAJMUL_HOSSAIN.ipynb) · [Model adapter](https://huggingface.co/hossain0909/Elice-Helpy-LFM3-1.7B-LoRA)

This is the public research companion for the first LFM3 experiment. It includes the complete implementation, recorded charts and traces, all five author analyses, and known failures. The issued worksheet, grading prompts and candidate contact fields are omitted; the private submission remains separate.

## Read first

Open the notebook on GitHub or in Jupyter to read the saved results without execution. Loss and formatting improved while sampled mathematical correctness declined. The separate tool-agent evaluation is not a raw-model benchmark. All figures and semantic scores describe actual recorded runs with AI-assisted review.

## Run CPU-only evidence reporting

From a checkout, prepare an isolated Python 3.12 environment with `requirements-report.txt`. After restarting the kernel, run this temporary cell before the notebook's first configuration cell:

```python
import os
os.environ["HELPY_EXECUTION_MODE"] = "REPORT"
```

Then run the notebook cells in order. No model is loaded or trained. Its embedded, hash-verified data capsule supplies the recorded evidence. Variables set only in a previous kernel do not survive restart; configure them afterward or in the parent Jupyter environment.

## Model inference and reproduction

Default INFERENCE requires `requirements.txt`, the six exact files in the repository's `selected_adapter/`, and compatible CUDA/BF16 hardware. The selected public base revision is pinned. Opening this notebook from `submission/` now resolves the repository root correctly. A standalone download still requires the verified adapter directory or an explicit `ADAPTER_DIRECTORY`.

Full retraining requires REPRODUCE plus intentional training consent and new output review. It is not needed to inspect this work. [Detailed setup and limitations](../docs/REPRODUCIBILITY.md).

## Release boundaries

Model weights, generated answers, review judgments and training implementation are unchanged. Saved execution counts belong to the recorded run; the folder-path and presentation fixes are separate. Earlier Git history may contain older publication layouts; this current public package omits the private worksheet. The custom LFM model-license assessment eligibility remains unresolved.

[Repository overview](../README.md) · [Companion-file verification](../docs/PUBLIC_SUBMISSION_UPDATE_20261208.md)
