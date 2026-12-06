"""CPU-only reports over immutable saved outputs and hash-bound AI judgments.

No model loading, generation, tool execution, optimizer or GPU operation.
"""
from pathlib import Path
from decimal import Decimal
import collections
import hashlib
import html
import json
import math
import statistics
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, HTML


def review_digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def review_tick(value):
    return "✓" if value else "Not met"


def review_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def check_generation_hashes(record):
    for generation in record.get("generations", []):
        if hashlib.sha256(generation["raw"].encode()).hexdigest() != generation["raw_sha256"]:
            raise ValueError("A saved raw generation changed")


def show_review_table(headers, rows):
    display(Markdown("| " + " | ".join(headers) + " |\n|" + "|".join("---" for _ in headers) + "|\n" +
        "\n".join("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in row) + " |" for row in rows)))


def bind_part1_semantics(baseline, candidate, packet, protocol):
    if packet["protocol_sha256"] != review_digest(protocol):
        raise ValueError("Part 1 review protocol changed")
    if len(packet["rows"]) != 80 or len(baseline) != 40 or len(candidate) != 40:
        raise ValueError("Exactly 40 paired examples and 80 judgments are required")
    if [r["source_id"] for r in baseline] != [r["source_id"] for r in candidate]:
        raise ValueError("Part 1 paired example IDs differ")
    judgments = {(r["condition"], r["source_id"]): r for r in packet["rows"]}
    if len(judgments) != 80: raise ValueError("Duplicate Part 1 judgments")
    scored = []
    for condition, records in [("baseline", baseline), ("fine_tuned", candidate)]:
        for actual in records:
            judgment = judgments[(condition, actual["source_id"])]
            if judgment["record_sha256"] != review_digest(actual): raise ValueError("Changed Part 1 record")
            if hashlib.sha256(actual["output"].encode()).hexdigest() != judgment["answer_sha256"]:
                raise ValueError("Changed Part 1 answer")
            for key in ["mathematical_correct", "explanation_correct", "source_answer_agreement", "raw_format_ok"]:
                if type(judgment[key]) is not bool: raise ValueError("Part 1 boolean judgment missing")
            for key in ["faithfulness", "clarity"]:
                if type(judgment[key]) is not int or not 1 <= judgment[key] <= 5: raise ValueError("Part 1 quality score invalid")
            if not judgment["review_note"].strip(): raise ValueError("Part 1 evidence note required")
            if judgment["raw_format_ok"] != actual["format_ok"]: raise ValueError("Raw format score changed")
            number = judgment["reviewed_numeric_answer"]
            agrees = number is not None and Decimal(number.replace(",", "")) == Decimal(actual["reference"].replace(",", ""))
            if agrees != judgment["source_answer_agreement"]: raise ValueError("Source agreement is inconsistent")
            scored.append({"condition": condition, "source_id": actual["source_id"], "instruction": actual["instruction"],
                           "reference": actual["reference"], "output": actual["output"], **judgment})
    return scored


def report_part1_semantics(baseline, candidate, packet, protocol, training_report, run):
    from rouge_score import rouge_scorer
    scored = bind_part1_semantics(baseline, candidate, packet, protocol)
    summary = {"reviewer": packet["reviewer"], "review_sha256": review_digest(packet), "full_sample": {}, "unflagged_sensitivity": {}}
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    for condition, records in [("baseline", baseline), ("fine_tuned", candidate)]:
        values = [r for r in scored if r["condition"] == condition]
        overlap = [rouge.score(r["expected"], r["output"])["rougeL"].fmeasure for r in records]
        for label, rows in [("full_sample", values), ("unflagged_sensitivity", [r for r in values if not r["reference_quality_flag"]])]:
            n = len(rows)
            summary[label][condition] = {"n": n,
                **{key: sum(r[key] for r in rows) for key in ["mathematical_correct", "explanation_correct", "source_answer_agreement", "raw_format_ok"]},
                **{key+"_rate": statistics.mean(r[key] for r in rows) for key in ["mathematical_correct", "explanation_correct", "source_answer_agreement", "raw_format_ok"]},
                "faithfulness_mean": statistics.mean(r["faithfulness"] for r in rows),
                "clarity_mean": statistics.mean(r["clarity"] for r in rows)}
        summary["full_sample"][condition].update(rouge_l_mean=statistics.mean(overlap),
            rouge_l_sample_std=statistics.stdev(overlap), generated_tokens_mean=statistics.mean(r["generated_tokens"] for r in records),
            generated_tokens_median=statistics.median(r["generated_tokens"] for r in records),
            generation_limit_cases=sum(r["termination_reason"] != "eos" for r in records),
            median_latency_s=statistics.median(r["latency_s"] for r in records))
    for label in ["baseline_validation", "selected_validation"]:
        m = training_report[label]
        if not math.isclose(math.exp(m["nll"]), m["perplexity"], rel_tol=1e-12): raise ValueError("Perplexity arithmetic mismatch")
        summary[label] = m
    pairs = {r["source_id"]: r for r in scored if r["condition"] == "baseline"}
    summary["mathematical_gains"] = [r["source_id"] for r in scored if r["condition"] == "fine_tuned" and r["mathematical_correct"] and not pairs[r["source_id"]]["mathematical_correct"]]
    summary["mathematical_regressions"] = [r["source_id"] for r in scored if r["condition"] == "fine_tuned" and not r["mathematical_correct"] and pairs[r["source_id"]]["mathematical_correct"]]
    summary["interpretation"] = "Formatting/ROUGE improve, but mathematical answer and explanation correctness decline on this validation sample. Not an official test score or proof of generalization. Native output lengths differ substantially; attribution to an isolated mechanism is not established."
    summary["reference_quality_note"] = "Keep all 40 cases. IDs 337,2195,3414 have preflagged reference ambiguities. Baseline 2195 explicitly chooses one-way travel; baseline 3414 explicitly concludes 36 under the literal weekly interpretation but ends reconsidering it. The same 37-case subset is shown for both models; no reference is changed."
    review_write(Path(run)/"part1_semantic_scored.json", scored)
    review_write(Path(run)/"part1_semantic_metrics.json", summary)
    print("VERIFIED_PART1_SEMANTIC_METRICS", json.dumps(summary, indent=2))
    display(Markdown("**AI-assisted review, not independent human adjudication.** All original outputs remain unchanged. Mathematical correctness, explanation correctness, source-label agreement and raw format compliance are separate."))
    show_review_table(["Measure", "Baseline", "Fine-tuned"], [
        [key.replace("_", " "), f"{summary['full_sample']['baseline'][key]}/40", f"{summary['full_sample']['fine_tuned'][key]}/40"]
        for key in ["mathematical_correct", "explanation_correct", "source_answer_agreement", "raw_format_ok"]])
    show_review_table(["Condition", "Source ID", "Math", "Explanation", "Source agreement", "Raw format", "Faithfulness / clarity", "Evidence"],
        [[r["condition"],r["source_id"],review_tick(r["mathematical_correct"]),review_tick(r["explanation_correct"]),
          review_tick(r["source_answer_agreement"]),review_tick(r["raw_format_ok"]),f"{r['faithfulness']} / {r['clarity']}",r["review_note"]] for r in scored])
    # Editable notebook output: retain complete saved model text, not screenshots.
    for r in scored:
        display(HTML("<details><summary>" + html.escape(f"{r['condition']} / source {r['source_id']}") +
            "</summary><p>" + html.escape(r["instruction"]) + "</p><p>Frozen reference: " + html.escape(r["reference"]) +
            "</p><pre>" + html.escape(r["output"]) + "</pre><p>" + html.escape(r["review_note"]) + "</p></details>"))
    fig, ax = plt.subplots(figsize=(9,4))
    keys = ["mathematical_correct_rate", "explanation_correct_rate", "source_answer_agreement_rate", "raw_format_ok_rate"]
    for offset, condition in [(-.18,"baseline"),(.18,"fine_tuned")]:
        ax.bar([i+offset for i in range(4)], [summary["full_sample"][condition][key] for key in keys], .36, label=condition)
    ax.set(xticks=range(4),xticklabels=["Math answer","Explanation","Source agreement","Raw format"],ylim=(0,1.05),ylabel="Proportion",title="Part 1: 40 paired validation cases; AI-assisted semantic review")
    ax.legend();fig.tight_layout();fig.savefig(Path(run)/"part1_semantic_comparison.png",dpi=160);plt.show()
    fig,ax=plt.subplots(figsize=(8,3.6))
    for offset,condition in [(-.18,"baseline"),(.18,"fine_tuned")]:
        ax.bar([i+offset for i in range(2)], [summary[label][condition]["mathematical_correct_rate"] for label in ["full_sample","unflagged_sensitivity"]], .36,label=condition)
    ax.set(xticks=[0,1],xticklabels=["All 40","Same 37 unflagged cases"],ylim=(0,1.05),ylabel="Mathematical answer correctness",title="Predeclared reference-quality sensitivity; no cases hidden")
    ax.legend();fig.tight_layout();fig.savefig(Path(run)/"part1_reference_sensitivity.png",dpi=160);plt.show()
    return summary


def report_part2_semantics(wrappers, packet, directory):
    if len(wrappers) != 6 or len(packet["rows"]) != 6: raise ValueError("All six demonstrations required")
    rows = []
    for i,(wrapped,judgment) in enumerate(zip(wrappers,packet["rows"]),1):
        actual=wrapped["record"]
        if judgment["id"] != "D"+str(i).zfill(2) or judgment["wrapper_sha256"] != review_digest(wrapped): raise ValueError("Changed demonstration")
        if judgment["record_sha256"] != review_digest(actual) or wrapped["record_sha256"] != review_digest(actual): raise ValueError("Changed demonstration trace")
        if hashlib.sha256(actual["answer"].encode()).hexdigest() != judgment["answer_sha256"]: raise ValueError("Changed demonstration answer")
        check_generation_hashes(actual)
        if actual["model_calls"]>6: raise ValueError("Demonstration call budget violated")
        rows.append({**judgment,"query":actual["query"],"termination":actual["termination"],"model_calls":actual["model_calls"],"latency_s":actual["latency_s"]})
    required=[r for r in rows if r["requires_tools"]]
    summary={"cases":6,"reviewer":packet["reviewer"],"review_sha256":review_digest(packet),
        **{key:sum(r[key] for r in rows) for key in ["correct","explanation_correct","fully_correct","workflow_ok"]},
        "requested_tool_workflows_correct":sum(r["workflow_ok"] for r in required),"requested_tool_workflows":len(required),
        "termination_counts":dict(collections.Counter(r["termination"] for r in rows)),
        "model_calls":sum(r["model_calls"] for r in rows),"max_model_calls":max(r["model_calls"] for r in rows),
        "operational_failures":sum(bool(w["record"]["failure"]) for w in wrappers),
        "mean_latency_s":statistics.mean(r["latency_s"] for r in rows),
        "actual_tools_executed":sorted({e["action"]["name"] for w in wrappers for e in w["record"]["trace"] if e.get("executed")}),
        "limitation":"Core answer, fully correct explanation, workflow and stopping are separate; correct final quantities do not establish dependent-tool success."}
    review_write(Path(directory)/"semantic_review_metrics.json",summary)
    review_write(Path(directory)/"semantic_scored_demonstrations.json",rows)
    print("VERIFIED_PART2_REVIEW",json.dumps(summary,indent=2))
    show_review_table(["Demo","Core answer","Explanation","Workflow","Calls","Evidence"],
        [[r["id"],review_tick(r["correct"]),review_tick(r["explanation_correct"]),review_tick(r["workflow_ok"]),r["model_calls"],r["review_note"]] for r in rows])
    return summary


def report_part3_semantic_details(records, packet, scored, directory):
    judgments={r["id"]:r for r in packet["rows"]}
    details=[]
    for actual in records:
        judgment=judgments[actual["id"]]
        if judgment["record_sha256"]!=review_digest(actual) or actual["answer_sha256"]!=judgment["answer_sha256"]:raise ValueError("Changed Part 3 output")
        details.append({**next(r for r in scored if r["id"]==actual["id"]),
            **{k:judgment[k] for k in ["explanation_correct","numerical_correct","strict_full_answer_correct"]}})
    required=[r for r in details if r["required_tools"]]
    summary={"explanation_correct":sum(r["explanation_correct"] for r in details),
        "numerical_or_calculation_correct":sum(r["numerical_correct"] for r in details),
        "strict_full_answer_correct":sum(r["strict_full_answer_correct"] for r in details),"cases":15,
        "requested_tool_workflows_correct":sum(r["workflow_ok"] for r in required),"requested_tool_workflows":len(required),
        "termination_counts":dict(collections.Counter(r["termination"] for r in details)),
        "total_model_calls":sum(r["model_calls"] for r in details),
        "note":"The original composite uses frozen essential-answer correctness, not this auxiliary strict full-answer measure. A02 meets its frozen core criteria but contains a wrong optional ratio; its numerical/explanation/faithfulness failures remain visible. No score formula or test case was changed."}
    review_write(Path(directory)/"semantic_details.json",details)
    review_write(Path(directory)/"semantic_supplement_metrics.json",summary)
    print("PART3_SEMANTIC_SUPPLEMENT",json.dumps(summary,indent=2))
    show_review_table(["Case","Core correct","Explanation","Calculations","Faithfulness","Clarity","Workflow","Composite","Evidence"],
        [[r["id"],review_tick(r["correct"]),review_tick(r["explanation_correct"]),review_tick(r["numerical_correct"]),r["faithfulness"],r["clarity"],review_tick(r["workflow_ok"]),f"{r['composite_score']:.3f}",r["review_note"]] for r in details])
    return summary


def report_part4_semantic_details(records,packet,directory):
    judgments={r["id"]:r for r in packet["rows"]}
    for actual in records:
        j=judgments[actual["id"]]
        if j["record_sha256"]!=review_digest(actual):raise ValueError("Changed Part 4 pair")
        if hashlib.sha256(actual["baseline"]["answer"].encode()).hexdigest()!=j["baseline_answer_sha256"]:raise ValueError("Changed Part 4 baseline")
        if hashlib.sha256(actual["innovation"]["answer"].encode()).hexdigest()!=j["innovation_answer_sha256"]:raise ValueError("Changed Part 4 revision")
    rows=packet["rows"]
    required=[r for r in rows if r["requires_tools"]]
    summary={"pairs":10,"reviewer":packet["reviewer"],"review_sha256":review_digest(packet),
        **{key:sum(r[key] for r in rows) for key in ["baseline_final_answer_correct","innovation_final_answer_correct","baseline_explanation_correct","innovation_explanation_correct"]},
        "baseline_clarity_mean":statistics.mean(r["baseline_clarity"] for r in rows),
        "innovation_clarity_mean":statistics.mean(r["innovation_clarity"] for r in rows),
        "requested_tool_workflows_correct":sum(r["workflow_ok"] for r in required),"requested_tool_workflows":len(required),
        "baseline_stops":dict(collections.Counter(r["baseline"]["termination"] for r in records)),
        "numerical_answer_gains":[],
        "interpretation":"Final-answer-only correctness is unchanged. Y01 improves combined explanation adequacy but does not fix converter arguments; Y09 improves clarity; Y07 becomes more verbose. Retain assessed Variant A. No general accuracy superiority or independent generalization is claimed."}
    review_write(Path(directory)/"semantic_supplement_metrics.json",summary)
    print("PART4_SEMANTIC_SUPPLEMENT",json.dumps(summary,indent=2))
    show_review_table(["Pair","Final answer before / after","Explanation before / after","Grounding before / after","Clarity before / after","Actual workflow","Evidence"],
        [[r["id"],f"{review_tick(r['baseline_final_answer_correct'])} / {review_tick(r['innovation_final_answer_correct'])}",
          f"{review_tick(r['baseline_explanation_correct'])} / {review_tick(r['innovation_explanation_correct'])}",
          f"{r['baseline_grounding']} / {r['innovation_grounding']}",f"{r['baseline_clarity']} / {r['innovation_clarity']}",review_tick(r["workflow_ok"]),r["review_note"]] for r in rows])
    return summary
