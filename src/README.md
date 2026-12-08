# Source organization

- `training/`: existing LFM3 Parts 0 and 1 implementation, unchanged by this task.
- `agent/`: Part 2 setup, authored knowledge base, established Variant A ReAct
  agent, protocol and development demonstrations.
- `tools/`: restricted calculator, compatible-unit conversion and lexical
  teaching-note search, reused from the completed implementation.
- `evaluation/`: Part 3 frozen suites, fresh inference runner and hash-bound
  semantic review/metrics/charts.
- `innovation/`: the recorded evidence-ledger revision experiment and preserved implementation.

Part 2/3 files mirror notebook cells and share the notebook's selected model,
tokenizer, helpers and run context. They are not standalone executable programs.
Run the readable corresponding sections in
`submission/Helpy_LFM3_MD_NAJMUL_HOSSAIN.ipynb` after Step 1.6. No imports from the previous
project or private absolute runtime paths are required.

Recorded outcomes and hash-bound reviews are retained in the notebook and
evidence directory. New outputs require new semantic review. Loader compatibility
limits remain documented in `docs/VERIFICATION.md`.
