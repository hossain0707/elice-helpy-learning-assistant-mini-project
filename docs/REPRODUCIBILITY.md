# Reproducibility and artifact access

Start with the [public submission notebook](../submission/Helpy_LFM3_MD_NAJMUL_HOSSAIN.ipynb) and [reader guide](../submission/README.md). Setup discovers the checkout from `submission/`. Saved results can be read without model execution.

## Evidence review without model execution
Use Python 3.12 and `requirements-report.txt`. Set `HELPY_EXECUTION_MODE=REPORT` before starting Jupyter, then Run All. The notebook restores a hash-verified data-only capsule into `Helpy_LFM3_assets/evidence`. It displays recorded results; it does not generate new model answers. All visible outputs in the final release were regenerated through this CPU path in a fresh temporary workspace.

## Exact selected-checkpoint inference
Install the pinned model dependencies and place `selected_adapter/` next to the notebook, or in `Helpy_LFM3_assets/selected_adapter/`. Copy `checkpoint_manifest.json` into `Helpy_LFM3_assets/`. Default INFERENCE loads the exact selected adapter at Step 1.6, with every file hash checked before loading. The public base model is pinned to `LiquidAI/LFM3-1.7B@f382538cba9c99c6706a608e91c567c7b530b751`; its custom code hashes are checked. Network access is needed for the uncached base model. No credentials are required for the public base.

The preserved loader requires a compatible CUDA/BF16 GPU with at least 12 GiB free VRAM. This release loading path has not been executed during packaging. CPU inference is not claimed. Missing or corrupt adapters fail clearly; there is no base-model substitution or training fallback. Fresh demonstrations require `RUN_LIVE_DEMOS=True`; their outputs are written separately and must not inherit recorded semantic scores.

## Intentional training reproduction
Use a clean project directory and set mode REPRODUCE and `ALLOW_TRAINING=True` explicitly in the notebook configuration. This is a substantial GPU workload. The implementation downloads pinned GSM8K data, performs grouped seed-42 cleaning/splitting, serializes and tokenizes to 512 tokens, runs the original zero-step compatibility preflight, trains two epochs, selects minimum full validation loss, then evaluates the new checkpoint and runs downstream experiments. It creates a new reproduction directory and never overwrites the accepted experiment. New semantic judgments require review against the new answer hashes; old scores must not be copied. Training code is syntax-verified and preserved, but was not rerun during packaging.

## Submission versus public companion
The private FINAL notebook retains all issued instructions and reflection questions. The public technical companion omits issued assessment prompts. Sharing permission for assessment material and model-license eligibility must be resolved before public publication or an unconditional submission-readiness claim. The selected checkpoint is published at https://huggingface.co/hossain0909/Elice-Helpy-LFM3-1.7B-LoRA/tree/e577e3f3d12367eb90428951d8c08747ea9045f3 and in selected_adapter/ here. Verify the integrity manifest before loading. Public file-download verification is documented separately.
