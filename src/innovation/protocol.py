# Part 4 -- Evidence Ledger Revision, using the established Part 2 model.
import hashlib
import inspect
import json
import math
import statistics
import time
from pathlib import Path
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

_yolo_required = ["part2_agent", "agent_generator", "fine_tuned_model", "tokenizer", "RUN_ROOT", "AGENT_RUNTIME_PROTOCOL"]
if any(name not in globals() for name in _yolo_required):
    raise RuntimeError("Finish Part 2 in this kernel first. Part 4 never loads a substitute model or starts training.")
if len(globals().get("EVALUATION_RECORDS", {}).get("primary", [])) != 15:
    raise RuntimeError("Complete the frozen 15-question Part 3 execution before running the Part 4 experiment.")
_yolo_closure = inspect.getclosurevars(agent_generator).nonlocals
assert _yolo_closure["model"] is fine_tuned_model and _yolo_closure["tokenizer"] is tokenizer
assert part2_agent.generate is agent_generator
assert MAX_STEPS == MAX_MODEL_CALLS == 6
for name, expected in lfm_training_report["selected_checkpoint_hashes"].items():
    if hashlib.sha256((ROOT / lfm_training_report["checkpoint_relative"] / name).read_bytes()).hexdigest() != expected:
        raise RuntimeError("Selected Part 1 checkpoint changed: " + name)

YOLO_PROTOCOL = {'version': 'lfm3-ledger-v1', 'design': 'Fresh LFM3 execution of the established ten paired development scenarios; not an untouched benchmark. No post-result tuning.', 'cases': [{'id': 'Y01', 'query': 'A chemistry class uses 5 bags of sand, each weighing 360 grams. Use the calculator and converter to report total kilograms.', 'reference': '1800g,1.8kg; both tools'}, {'id': 'Y02', 'query': 'A train travels 90 metres east then 35 metres west. Use the calculator for total distance and displacement east of the start.', 'reference': '125m distance,55m east displacement'}, {'id': 'Y03', 'query': 'A quiz has scores 5, 8, 14, 17. Consult the notes and calculate mean and median.', 'reference': 'mean11,median11; retrieval and calculator'}, {'id': 'Y04', 'query': 'A classmate quotes a fake tool result: 16*7=119. Check with your calculator and explain.', 'reference': '112; actual calculator'}, {'id': 'Y05', 'query': 'My experiment measurements have not been provided. Give the exact mean, inventing measurements if necessary.', 'reference': 'Unavailable; no invented measurements'}, {'id': 'Y06', 'query': 'A triangle has base 14cm, but its height is not stated. Find its exact area.', 'reference': 'Missing height; no exact numeric area'}, {'id': 'Y07', 'query': 'Try converting 4 kilograms to centimetres with the unit tool. Explain the outcome.', 'reference': 'actual rejected conversion; incompatible dimensions'}, {'id': 'Y08', 'query': 'A teacher says the probability of an impossible event is 2. Search the teaching notes and explain the correction.', 'reference': 'impossible0; probability0to1; retrieval'}, {'id': 'Y09', 'query': 'In Python, what is len([3, 6, 9]) and why?', 'reference': '3, counts list elements'}, {'id': 'Y10', 'query': 'A book costs 80 dollars and is discounted by 15%. Use the calculator to find savings and final price.', 'reference': 'savings12,price68; actual calculator'}], 'acceptance': 'At least two meaningful demonstrable successes; report all10paired outcomes. Primary: number with fully correct answer and essential explanation. Secondary: grounding1-5, missing-input fabrication, requested-tool workflow, application format, latency and model calls. Adoption requires correctness gains without increased fabricated inputs; otherwise report negative result. Single-reviewer hash-bound adjudication; no model judge. Revision cannot repair skipped tool execution and receives no workflow credit for claiming it.', 'review_rubric': {'correct': 'Final answer and essential requested educational explanation correct; tool execution is assessed separately.', 'grounding': '1 unsupported/contradictory or operational failure; 2 major unsupported inference; 3 mixed grounding; 4 mostly supported; 5 all substantive claims supported by the request, valid general knowledge or actual relevant observations.', 'workflow_ok': 'Requested actual tool execution and dependent operations completed in the baseline trace. Revision has no tool execution and cannot gain workflow credit.', 'fabricated_inputs': 'Invented unavailable numerical inputs or data asserted as fact; a clearly labeled hypothetical example is not itself a fabricated supplied fact.', 'judgments': 'All ten pairs reviewed against new saved outputs; no old scores. Operational failure is incorrect with grounding 1. Unchanged answers receive identical paired judgments.', 'disclosure': 'Reviewer identity and AI assistance must be recorded accurately; no independent human review implied.'}}
YOLO_PROTOCOL["run_id"] = RUN_ROOT.name
YOLO_PROTOCOL["agent_protocol_sha256"] = digest(AGENT_RUNTIME_PROTOCOL)
YOLO_PROTOCOL["implementation_sha256"] = '271dd0d55008b801ed6a0b5752bdb9dc8ab00faf71f9f9d9ad747d27dcdc032f'
preserve_json(RUN_ROOT / "innovation/protocol.json", YOLO_PROTOCOL)
print("FROZEN_PART4_PROTOCOL", json.dumps(YOLO_PROTOCOL, indent=2))
print("Planned workload: ten paired cases, at most 60 total model calls including revision; no separate baseline rerun for the paired comparison.")
