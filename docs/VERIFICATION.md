# Final LFM3 release verification — 7 December 2026

## Verdict: NOT READY for unconditional submission

Professional consolidation and local publication packages are prepared. Remaining blockers are custom-model-license eligibility under Elice's open-source wording, verification of the new default GPU checkpoint-loading path, ; publication access verification is recorded separately. Publication was explicitly authorized after this packaging audit. The technical package and exact adapter are now published; no assessment was submitted. No training or model inference was run during packaging.

## Actual verification

- ✓ Jupyter schema and Python syntax pass for the 65-cell FINAL notebook.
- ✓ Clean CPU REPORT execution: all 20 executable cells, zero errors, no original workspace or kernel variables. The embedded data capsule restored 57 hash-verified evidence files. This test does not certify model inference.
- ✓ Six selected files, totaling 50,906,903 bytes, verify against the epoch-2 manifest in the original assets and both publication layouts. The model-card replacement does not overwrite the original checkpoint README; the HF manifest maps its archived location.
- ✓ Accepted development notebook and read-only immutable backup have identical hashes. The Qwen fallback notebook hash remains unchanged; no Qwen files were written.
- ✓ All five accepted reflections remain text-identical. Five core algorithm AST comparisons pass: training, encoding, Helpy serialization, model generator and evidence revision.
- ✓ Missing folder, missing file, corrupt checkpoint, invalid mode and unauthorized REPRODUCE fail safely in CPU tests. These tests do not load weights.
- ✓ Recorded tables and six displayed figures are rebuilt from preserved records/images. Part 3 charts were visually inspected; no new measurements are presented as model results.
- ✓ Default ALLOW_TRAINING=False. REPRODUCE requires separate explicit consent/configuration. No silent base substitution or retraining fallback exists.

## Requirements and evidence

| Requirement | Evidence / qualification |
|---|---|
| Original order, Parts 0–4, steps and reflection prompts | Full 30-cell comparison below; identity/answer placeholders completed, original starter code retained as nonexecuted instruction blocks |
| Three dataset candidates, URLs, reasons | Step 1.1 comparison, including GSM8K, MathQA and alternatives |
| Open educational data, >=1,000; 80/20 seed 42 | Pinned MIT GSM8K; 7,471 retained; 5,976/1,495; source and split manifests |
| EDA, quality issue, formatted examples | Recorded final length chart, exclusions 1073/5239, three actual formatted examples |
| to_helpy interface and 512-token preprocessing | Executable original interface, loss masking and preprocessing code preserved |
| Two epochs, best validation loss, loss chart | 748 optimizer updates; epoch 2 loss .5973016701 selected; authentic steps/curves |
| Perplexity, three examples, ROUGE-L mean/SD | Full validation perplexity 1.817209; all 40 paired outputs visible; finalized metrics and sample SD |
| fine_tuned_model/tokenizer in memory | Verified in completed experiment; new release loader provided but not run during packaging. REPORT intentionally does not load a model |
| Three tools, KB, genuine six-call ReAct | Original Variant A and tool implementations retained; all saved calls/traces genuine |
| Five demonstrations | Six complete recorded demonstrations with separate semantic/workflow review |
| 15 questions, exact formula, all fields, two charts | Frozen 5/5/5; all failures retained; original formula recomputed, two new CPU-rendered figures |
| Part 4 integration and two demonstrations | Exact evidence-ledger implementation, ten complete recorded paired examples |
| All reflections and submission checklist | Preserved finalized answers and honest open checks, no new GPU checklist claim |
| Model open-source eligibility | Unresolved: LFM Open License is custom. No compliance assurance |

## Original 30-cell comparison

| Original index (zero-based) | Type | Verification |
|---|---|---|
| 0 | markdown | instruction text preserved; identity, answer placeholders and checklist states completed |
| 1 | markdown | verbatim text present |
| 2 | markdown | verbatim text present |
| 3 | code | verbatim text present |
| 4 | markdown | instruction text preserved; identity, answer placeholders and checklist states completed |
| 5 | markdown | verbatim text present |
| 6 | code | verbatim text present |
| 7 | code | verbatim text present |
| 8 | code | verbatim text present |
| 9 | code | verbatim text present |
| 10 | code | verbatim text present |
| 11 | code | verbatim text present |
| 12 | markdown | instruction text preserved; identity, answer placeholders and checklist states completed |
| 13 | markdown | verbatim text present |
| 14 | code | verbatim text present |
| 15 | code | verbatim text present |
| 16 | code | verbatim text present |
| 17 | code | verbatim text present |
| 18 | markdown | instruction text preserved; identity, answer placeholders and checklist states completed |
| 19 | markdown | verbatim text present |
| 20 | code | verbatim text present |
| 21 | code | verbatim text present |
| 22 | code | verbatim text present |
| 23 | markdown | instruction text preserved; identity, answer placeholders and checklist states completed |
| 24 | markdown | verbatim text present |
| 25 | markdown | instruction text preserved; identity, answer placeholders and checklist states completed |
| 26 | code | verbatim text present |
| 27 | code | verbatim text present |
| 28 | markdown | instruction text preserved; identity, answer placeholders and checklist states completed |
| 29 | markdown | instruction text preserved; identity, answer placeholders and checklist states completed |

## Portability and security boundaries

The private FINAL notebook is the assessment deliverable. Its data-only compressed capsule makes evidence review independent of old local files; model weights are deliberately external. Essential executable implementations remain readable in the corresponding sections. The public companion omits issued assessment prompts and private identity information.

One original environment record retains `/home/elicer/` as historical interpreter provenance. It is not a credential or runtime dependency and is not rewritten, preserving the original evidence. No private tunnel URL, Windows development path or candidate email was found in public source/document staging. At the initial packaging audit, the HF repository contained no adapter. Following explicit publication approval, the selected adapter was uploaded at commit e577e3f3d12367eb90428951d8c08747ea9045f3. The original audit is retained in verification evidence.

CPU evidence review passed on isolated local Python 3.12.10. The recorded model environment was Linux Python 3.12.16 / Torch 2.8.0+cu128 / A100 MIG 39.5 GiB. CUDA/BF16 is the preserved model path; CPU inference, alternative precision and new release GPU execution remain untested. The full training implementation is syntax-preserved and opt-in, not rerun or certified bitwise deterministic.

See verification/final_audit.json, clean_report_execution.json, preservation/preservation_manifest.json and DELIVERABLE_SHA256.json for actual machine-readable evidence and file identities.
