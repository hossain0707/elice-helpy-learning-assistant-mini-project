# Helpy LFM3 — Educational Agent Research

Reproducible parameter-efficient adaptation, bounded tool execution and evidence-bound evaluation of a 1.7B language model.

This project demonstrates an end-to-end AI engineering workflow: pinned educational data, assistant-token supervised fine-tuning, checkpoint integrity verification, a model-driven ReAct agent, adversarial evaluation, and an evidence-ledger revision experiment. The assessed architecture is preserved rather than replaced by unsuccessful enhancements.

## Recorded findings

| Measure | Base | Selected epoch 2 |
|---|---:|---:|
| Full mathematical validation perplexity | 5.3471 | 1.8172 |
| Raw Helpy format compliance | 30/40 | 40/40 |
| Mathematical correctness, reviewed validation sample | 37/40 | 22/40 |
| Explanation correctness | 36/40 | 20/40 |
| ROUGE-L mean ± sample SD | .352856 ± .099526 | .453913 ± .138676 |

Improved loss and formatting did not establish improved mathematics. The agent's 15-case evaluation achieved a .872 composite, with 13/15 essential answers correct and 12/15 strictly complete answers. These AI-assisted judgments are hash-bound, not independent human certification. Reused scenario families limit generalization claims.

## Architecture

```mermaid
flowchart LR
    Q[Educational query] --> A[LFM3 + selected LoRA]
    A --> T{Model-selected action}
    T --> C[Restricted calculator]
    T --> U[Dimensional unit converter]
    T --> K[Teaching-note search]
    C --> O[Actual observation]
    U --> O
    K --> O
    O --> A
    T --> F[Answer or clarification]
    F --> E[Answer + complete execution trace]
```

The full workflow is bounded to six model calls. An optional evidence-ledger revision shares that same total budget. No external LLM, simulated tool answers or benchmark-specific routing is used.

## Review and reproduce

- [Technical companion notebook](Helpy_LFM3_Technical_Companion.ipynb): visible recorded results and explicit execution controls.
- [Reproducibility](docs/REPRODUCIBILITY.md), [architecture](docs/ARCHITECTURE.md), [research findings](docs/RESEARCH_FINDINGS.md), [verification](docs/VERIFICATION.md).
- `selected_adapter/`: the exact six selected files; `checkpoint_manifest.json` verifies their hashes.
- `evidence/`: raw generated answers, traces, judgments and measured results, kept separately from fresh execution.
- [Model destination](https://huggingface.co/hossain0909/Elice-Helpy-LFM3-1.7B-LoRA).

This repository publishes the technical companion, verified adapter and supporting engineering evidence. The issued assessment and private submission notebook are intentionally excluded. The exact adapter is also available on Hugging Face.

## Environment

Python 3.12; recorded GPU: A100 MIG 3g.40gb (39.5 GiB), eight accessible CPUs and 96 GiB RAM. The preserved model path requires CUDA/BF16; CPU evidence review is supported separately. New CPU model inference, alternative GPU precision and this release's checkpoint loader have not been runtime-certified.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Do not launch training to inspect results. See the explicit opt-in guards in the notebook.

## Licensing and attribution

The base model and derived adapter are subject to the **LFM Open License v1.0**, a custom license, not an Apache/MIT model. Its compatibility with Elice's open-source-model requirement remains unresolved. GSM8K is MIT licensed. See `licenses/` and `NOTICE.md`.

Original project code and reporting are copyright 2026 MD NAJMUL HOSSAIN, all rights reserved except explicitly identified third-party material. Elice is the assessment provider; no ownership transfer, endorsement or logo license is implied. AI assistance was used for implementation, documentation and semantic review; judgments are not blinded independent human evaluation.
