# Source organization

- `training/`: existing LFM3 Parts 0 and 1 implementation, unchanged by this task.
- `agent/`: Part 2 setup, authored knowledge base, established Variant A ReAct
  agent, protocol and development demonstrations.
- `tools/`: restricted calculator, compatible-unit conversion and lexical
  teaching-note search, reused from the completed implementation.
- `evaluation/`: Part 3 frozen suites, fresh inference runner and hash-bound
  semantic review/metrics/charts.
- `innovation/`: unchanged; Part 4 is outside the current scope.

Part 2/3 files mirror notebook cells and share the notebook's selected model,
tokenizer, helpers and run context. They are not standalone executable programs.
Run the readable corresponding sections in
`Helpy_LFM3_MD_NAJMUL_HOSSAIN.ipynb` after Step 1.6. No imports from the previous
project or private absolute runtime paths are required.

Preparation is not verification of LFM3 inference. Dependencies, grammar
compatibility, actual demonstrations and all new semantic judgments still need
user execution and review. See `docs/parts23_adaptation.md` for details.
