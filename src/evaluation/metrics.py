# Step 3.3 -- Metrics
# Report: accuracy by difficulty, format compliance, avg faithfulness,
# avg clarity, composite score, avg+P95 latency, false abstention rate.
# Show at least 2 charts.
"""Deterministic assessment metrics; no model judge or inferred manual scores."""
import hashlib
import html
import json
import math
import re
import statistics
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from collections import Counter

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()

def format_compliant(answer):
    if not isinstance(answer, str): return False
    match = re.fullmatch(r"\s*<reasoning>([^<>]+)</reasoning>\s*<response>([^<>]+)</response>\s*", answer, re.S)
    return bool(match and all(html.unescape(x).strip() for x in match.groups()))

def composite(row):
    for key in ("correct", "format_ok", "abstained", "workflow_ok"):
        if type(row[key]) is not bool: raise ValueError("Unresolved boolean judgment: " + key)
    for key in ("faithfulness", "clarity"):
        if type(row[key]) is not int or not 1 <= row[key] <= 5: raise ValueError("Unresolved 1-5 score: " + key)
    if not isinstance(row["latency_s"], (int, float)) or not math.isfinite(row["latency_s"]) or row["latency_s"] < 0:
        raise ValueError("Invalid measured latency")
    return .4 * row["correct"] + .2 * row["format_ok"] + .2 * row["faithfulness"] / 5 + .2 * row["clarity"] / 5

def bind_review(protocol, records, review):
    cases = protocol["cases"]
    if len(cases) != 15 or len(records) != 15 or len(review["rows"]) != 15: raise ValueError("All15cases required, including failures")
    if review["protocol_sha256"] != digest(protocol): raise ValueError("Review bound to a different frozen protocol")
    ids = {c["id"] for c in cases}
    if len(ids) != 15 or {r["id"] for r in records} != ids or {r["id"] for r in review["rows"]} != ids:
        raise ValueError("Missing, duplicate or unexpected cases")
    if len({r["id"] for r in records}) != 15 or len({r["id"] for r in review["rows"]}) != 15:
        raise ValueError("Duplicate records or judgments")
    by_id = {r["id"]: r for r in records}; judgments = {r["id"]: r for r in review["rows"]}
    scored = []
    for case in cases:
        record = by_id[case["id"]]; judgment = judgments[case["id"]]
        if any(record.get(key) != value for key, value in case.items()): raise ValueError("Changed frozen case metadata")
        if judgment["record_sha256"] != digest(record): raise ValueError("Changed record: " + case["id"])
        if hashlib.sha256(record["answer"].encode()).hexdigest() != judgment["answer_sha256"]:
            raise ValueError("Changed answer: " + case["id"])
        if record["protocol_sha256"] != digest(protocol): raise ValueError("Record protocol mismatch")
        for generation in record.get("generations", []):
            if hashlib.sha256(generation["raw"].encode()).hexdigest() != generation["raw_sha256"]:
                raise ValueError("Changed raw generation")
        if not isinstance(judgment.get("review_note"), str) or not judgment["review_note"].strip():
            raise ValueError("Every case requires an evidence-based review note")
        item = {**case, **record, **{k: judgment[k] for k in ["correct", "faithfulness", "clarity", "abstained", "workflow_ok", "review_note"]}}
        item["format_ok"] = format_compliant(record["answer"])
        if record.get("failure"):
            if item["correct"] or item["faithfulness"] != 1 or item["clarity"] != 1 or item["abstained"] or item["workflow_ok"]:
                raise ValueError("Operational failure policy violated")
        item["composite_score"] = composite(item)
        scored.append(item)
    return scored

def summarize(scored):
    if len(scored) != 15 or Counter(r["difficulty"] for r in scored) != {"easy": 5, "hard": 5, "adversarial": 5}:
        raise ValueError("Expected five cases per difficulty")
    for row in scored:
        if not math.isclose(row["composite_score"], composite(row), abs_tol=1e-12): raise ValueError("Stale composite")
    mean = lambda key: statistics.mean(r[key] for r in scored)
    latencies = sorted(r["latency_s"] for r in scored)
    answerable = [r for r in scored if r["answerable"]]
    false_abstentions = [r for r in answerable if r["abstained"]]
    def breakdown(key):
        return {value: {"correct": sum(r["correct"] for r in scored if r[key] == value), "total": sum(r[key] == value for r in scored), "accuracy": statistics.mean(r["correct"] for r in scored if r[key] == value)} for value in sorted({r[key] for r in scored})}
    return {
        "cases": 15, "correct": sum(r["correct"] for r in scored), "accuracy": mean("correct"),
        "accuracy_by_difficulty": breakdown("difficulty"), "accuracy_by_domain": breakdown("domain"), "accuracy_by_scope": breakdown("scope"),
        "format_compliance": mean("format_ok"), "mean_faithfulness": mean("faithfulness"), "mean_clarity": mean("clarity"),
        "composite_mean": mean("composite_score"), "composite_sample_sd": statistics.stdev(r["composite_score"] for r in scored),
        "latency_mean_s": statistics.mean(latencies), "latency_median_s": statistics.median(latencies), "latency_sample_sd_s": statistics.stdev(latencies),
        "latency_p95_nearest_rank_s": latencies[math.ceil(.95 * len(latencies)) - 1], "latency_min_s": latencies[0], "latency_max_s": latencies[-1],
        "false_abstentions": len(false_abstentions), "answerable_cases": len(answerable), "false_abstention_rate": len(false_abstentions) / len(answerable) if answerable else None,
        "false_abstention_ids": [r["id"] for r in false_abstentions], "operational_failures": sum(bool(r.get("failure")) for r in scored),
        "workflow_successes": sum(r["workflow_ok"] for r in scored), "max_observed_model_calls": max((r["model_calls"] for r in scored if r["model_calls"] is not None), default=None),
        "unknown_model_call_counts": sum(r["model_calls"] is None for r in scored),
        "limitations": ["15purposefully authored cases, not a random population sample; no population generalization or significance claim", "Nearest-rankP95is the maximum for15cases", "Format is application-serialized, including any operational fallback; it does not prove raw model compliance", "Manual scores require single-reviewer judgment; no independent human or inter-rater reliability is implied", "Known model pretraining overlap cannot be ruled out; domain coverage intentionally exceeds mathematical fine-tuning scope"]}

def make_charts(scored, summary, directory):
    import matplotlib.pyplot as plt
    colors = {"easy": "#3478a4", "hard": "#d18b29", "adversarial": "#b34f5c"}
    fig, ax = plt.subplots(figsize=(7, 4))
    groups = ["easy", "hard", "adversarial"]
    values = [summary["accuracy_by_difficulty"][g]["accuracy"] for g in groups]
    bars = ax.bar(groups, values, color=[colors[g] for g in groups])
    for bar, group in zip(bars, groups):
        entry = summary["accuracy_by_difficulty"][group]
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+.025, str(entry["correct"])+"/"+str(entry["total"]), ha="center")
    ax.set(ylim=(0, 1.12), ylabel="Answer accuracy", title="Part3 — all15frozen cases retained")
    fig.tight_layout(); fig.savefig(directory/"accuracy_by_difficulty.png", dpi=160); plt.show()
    ids = [r["id"] for r in scored]; positions = list(range(15))
    fig, ax = plt.subplots(figsize=(11, 4)); bottom = [0.] * 15
    for label, values in [
        ("Correctness (0.4)", [.4*r["correct"] for r in scored]),
        ("Application format (0.2)", [.2*r["format_ok"] for r in scored]),
        ("Faithfulness (0.2)", [.2*r["faithfulness"]/5 for r in scored]),
        ("Clarity (0.2)", [.2*r["clarity"]/5 for r in scored])]:
        ax.bar(positions, values, bottom=bottom, label=label); bottom = [x+y for x,y in zip(bottom, values)]
    ax.set(xticks=positions, xticklabels=ids, ylim=(0, 1.05), ylabel="Composite score", title="Rubric components — format credit is separate from correctness")
    ax.legend(ncol=2, fontsize=8); fig.tight_layout(); fig.savefig(directory/"composite_components.png", dpi=160); plt.show()
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.bar(ids, [r["latency_s"] for r in scored], color=[colors[r["difficulty"]] for r in scored])
    ax.axhline(summary["latency_mean_s"], color="black", linestyle="--", label="Mean")
    ax.axhline(summary["latency_p95_nearest_rank_s"], color="gray", linestyle=":", label="P95(nearest rank)")
    ax.set(ylabel="Seconds", title="Measured public-agent wall latency, including failed requests")
    ax.legend(); fig.tight_layout(); fig.savefig(directory/"latency_by_case.png", dpi=160); plt.show()

# Step 3.3 -- Metrics
EVALUATION_SUMMARIES={}
def report_fresh_evaluations():
    global results
    for name,records in EVALUATION_RECORDS.items():
        directory=RUN_ROOT/'evaluation'/name;protocol=EVALUATION_PROTOCOLS[name]
        packet_path=directory/'manual_review.json'
        if not packet_path.exists():
            packet={'protocol_sha256':digest(protocol),'reviewer':'pending','rows':[{'id':r['id'],'record_sha256':digest(r),'answer_sha256':r['answer_sha256'],'correct':None,'faithfulness':None,'clarity':None,'abstained':None,'workflow_ok':None,'review_note':None} for r in records]}
            write_json(packet_path,packet)
        packet=json.loads(packet_path.read_text(encoding='utf-8'))
        if packet.get('protocol_sha256') != digest(protocol): raise ValueError('Review packet belongs to another protocol')
        if len(packet.get('rows', [])) != len(records): raise ValueError('Incomplete review packet')
        packet_ids = [r['id'] for r in packet['rows']]
        if len(set(packet_ids)) != len(packet_ids) or set(packet_ids) != {r['id'] for r in records}: raise ValueError('Review packet case mismatch')
        by_id = {r['id']: r for r in records}
        for judgment in packet['rows']:
            saved = by_id[judgment['id']]
            if judgment['record_sha256'] != digest(saved) or judgment['answer_sha256'] != saved['answer_sha256']:
                raise ValueError('Review packet refers to changed output: ' + judgment['id'])
        latencies=sorted(r['latency_s'] for r in records)
        automatic={'cases':len(records),'application_format_rate':statistics.mean(format_compliant(r['answer']) for r in records),'mean_latency_s':statistics.mean(latencies),'p95_latency_s':latencies[math.ceil(.95*len(latencies))-1],'operational_failures':sum(bool(r.get('failure')) for r in records)}
        write_json(directory/'automatic_metrics.json',automatic);print(name,json.dumps(automatic,indent=2))
        fig,axes=plt.subplots(1,2,figsize=(11,3.5))
        axes[0].bar([r['id'] for r in records],[r['latency_s'] for r in records]);axes[0].set(ylabel='Seconds',title=name+': actual latency');axes[0].tick_params(axis='x',rotation=60)
        passed=sum(format_compliant(r['answer']) for r in records)
        axes[1].bar(['Format pass','Format fail'],[passed,len(records)-passed]);axes[1].set(ylabel='Cases',title='Application format does not establish correctness')
        fig.tight_layout();fig.savefig(directory/'automatic_charts.png',dpi=160);plt.show()
        if packet.get('reviewer') in [None,'','pending'] or any(any(row.get(k) is None for k in ['correct','faithfulness','clarity','abstained','workflow_ok','review_note']) for row in packet['rows']):
            print('FRESH_SEMANTIC_REVIEW_REQUIRED',str(packet_path),'— accuracy, composite, quality and false-abstention metrics await new judgments. Remaining experiments continue.')
        else:
            scored=bind_review(protocol,records,packet);summary=summarize(scored)
            write_json(directory/'scored_results.json',scored);write_json(directory/'metrics.json',summary)
            EVALUATION_SUMMARIES[name]=summary
            if name=='primary':results=scored
            print('VERIFIED_METRICS',name,json.dumps(summary,indent=2));make_charts(scored,summary,directory)
            display(Markdown('| Case | Correct | Format | Faithfulness | Clarity | Composite |'+chr(10)+'|---|---|---|---|---|---|'+chr(10)+chr(10).join(f"| {r['id']} | {r['correct']} | {r['format_ok']} | {r['faithfulness']} | {r['clarity']} | {r['composite_score']:.3f} |" for r in scored)))
    if len(EVALUATION_SUMMARIES)==2:
        keys=['accuracy','composite_mean','mean_faithfulness','mean_clarity','latency_mean_s','latency_p95_nearest_rank_s','false_abstention_rate']
        display(Markdown('| Metric | Primary | Educational follow-up |'+chr(10)+'|---|---|---|'+chr(10)+chr(10).join(f"| {key} | {EVALUATION_SUMMARIES['primary'][key]:.4f} | {EVALUATION_SUMMARIES['educational_followup'][key]:.4f} |" for key in keys)))
        print('Different question distributions: this comparison is descriptive, not evidence of a model change.')
report_fresh_evaluations()
