# Part 4 -- Review binding, measurements and before/after reporting; no model calls.
_YOLO_REVIEW_KEYS = ["baseline_correct", "innovation_correct", "baseline_grounding", "innovation_grounding",
                     "workflow_ok", "baseline_fabricated_inputs", "innovation_fabricated_inputs", "review_note"]

def verify_innovation_record(record):
    baseline, revised = record["baseline"], record["innovation"]
    if baseline["query"] != record["query"] or revised["query"] != record["query"]:
        raise ValueError("Changed innovation query")
    calls = baseline["model_calls"]
    total = revised["total_model_calls"]
    if type(calls) is not int or type(total) is not int or not 1 <= calls <= total <= MAX_STEPS:
        raise ValueError("Invalid six-total-call accounting")
    skipped = revised["status"] == "revision_skipped_failure_or_budget"
    if total != calls + (0 if skipped else 1):
        raise ValueError("Revision call not correctly accounted")
    if revised["baseline_answer"] != baseline["answer"]:
        raise ValueError("Revision changed the baseline draft")
    if hashlib.sha256(revised["answer"].encode()).hexdigest() != revised["answer_sha256"]:
        raise ValueError("Changed revised output")
    for generation in baseline["generations"] + revised["revision_generations"]:
        if hashlib.sha256(generation["raw"].encode()).hexdigest() != generation["raw_sha256"]:
            raise ValueError("Changed saved model generation")
    expected_ledger = [{"evidence_id": "E" + str(i + 1), "action": e.get("action"),
                        "executed": e.get("executed", False), "observation": e["observation"]}
                       for i, e in enumerate(baseline["trace"]) if "observation" in e]
    if revised["evidence_ledger"] != expected_ledger:
        raise ValueError("Ledger differs from actual baseline trace")

def report_lfm3_innovation():
    if len(YOLO_RECORDS) != 10 or len({r["id"] for r in YOLO_RECORDS}) != 10:
        raise ValueError("All ten paired cases, including failures, are required")
    for index, record in enumerate(YOLO_RECORDS):
        if record["protocol_sha256"] != digest(YOLO_PROTOCOL):
            raise ValueError("Changed innovation protocol")
        if record["id"] != YOLO_PROTOCOL["cases"][index]["id"]:
            raise ValueError("Changed case order")
        verify_innovation_record(record)
    directory = RUN_ROOT / "innovation"
    review_path = directory / "manual_review.json"
    if not review_path.exists():
        packet = {"reviewer": "pending", "protocol_sha256": digest(YOLO_PROTOCOL),
                  "rubric": YOLO_PROTOCOL["review_rubric"],
                  "rows": [{"id": r["id"], "record_sha256": digest(r),
                            **{key: None for key in _YOLO_REVIEW_KEYS}} for r in YOLO_RECORDS]}
        write_json(review_path, packet)
    packet = read_json(review_path)
    if packet.get("protocol_sha256") != digest(YOLO_PROTOCOL):
        raise ValueError("Review belongs to a different protocol")
    if packet.get("rubric") != YOLO_PROTOCOL["review_rubric"]:
        raise ValueError("Review rubric changed")
    by_id = {r["id"]: r for r in YOLO_RECORDS}
    if len(packet.get("rows", [])) != 10 or {r["id"] for r in packet["rows"]} != set(by_id):
        raise ValueError("Missing/duplicate review cases")
    for judgment in packet["rows"]:
        if judgment["record_sha256"] != digest(by_id[judgment["id"]]):
            raise ValueError("Review is bound to changed output: " + judgment["id"])
    base_latency = [r["baseline"]["latency_s"] for r in YOLO_RECORDS]
    revised_latency = [r["innovation"]["end_to_end_latency_s"] for r in YOLO_RECORDS]
    automatic = {
        "pairs": 10,
        "baseline_mean_latency_s": statistics.mean(base_latency),
        "innovation_mean_latency_s": statistics.mean(revised_latency),
        "baseline_p95_nearest_rank_s": sorted(base_latency)[math.ceil(.95 * len(base_latency)) - 1],
        "innovation_p95_nearest_rank_s": sorted(revised_latency)[math.ceil(.95 * len(revised_latency)) - 1],
        "baseline_calls": sum(r["baseline"]["model_calls"] for r in YOLO_RECORDS),
        "innovation_calls": sum(r["innovation"]["total_model_calls"] for r in YOLO_RECORDS),
        "revision_failures": sum(r["innovation"]["status"] == "revision_failed_baseline_retained" for r in YOLO_RECORDS),
        "skipped_revisions": sum(r["innovation"]["status"] == "revision_skipped_failure_or_budget" for r in YOLO_RECORDS),
        "performed_revisions": sum(bool(r["innovation"]["revision_generations"]) for r in YOLO_RECORDS),
        "baseline_operational_failures": sum(bool(r["baseline"]["failure"]) for r in YOLO_RECORDS),
        "baseline_application_format_rate": statistics.mean(format_ok(r["baseline"]["answer"]) for r in YOLO_RECORDS),
        "revision_application_format_rate": statistics.mean(format_ok(r["innovation"]["answer"]) for r in YOLO_RECORDS),
        "note": "Additional revision compute disclosed. Format is application serialization, not learned raw compliance."
    }
    write_json(directory / "automatic_metrics.json", automatic)
    print("INNOVATION_AUTOMATIC_METRICS", json.dumps(automatic, indent=2))
    from html import escape
    for record in YOLO_RECORDS:
        display(Markdown("**" + record["id"] + "** — " + record["query"]))
        display(Markdown("**Baseline**\n\n```text\n" + record["baseline"]["answer"] + "\n```\n\n**Evidence-ledger revision**\n\n```text\n" + record["innovation"]["answer"] + "\n```"))
        print("REVISION_STATUS", record["innovation"]["status"], "TOTAL_MODEL_CALLS", record["innovation"]["total_model_calls"])
    x = list(range(10))
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar([v-.2 for v in x], base_latency, .4, label="Variant A baseline")
    ax.bar([v+.2 for v in x], revised_latency, .4, label="Baseline + evidence revision")
    ax.set(xticks=x, xticklabels=[r["id"] for r in YOLO_RECORDS], ylabel="Seconds",
           title="Paired response latency; all ten cases retained")
    ax.legend(); fig.tight_layout(); fig.savefig(directory / "paired_latency.png", dpi=160); plt.show()
    if packet.get("reviewer") in [None, "", "pending"] or any(any(row.get(k) is None for k in _YOLO_REVIEW_KEYS) for row in packet["rows"]):
        print("PART4_REVIEW_PENDING", review_path,
              "Fill new judgments and evidence notes, then rerun only this reporting cell. No correctness improvement is claimed.")
        return None
    for row in packet["rows"]:
        for key in ["baseline_correct", "innovation_correct", "workflow_ok", "baseline_fabricated_inputs", "innovation_fabricated_inputs"]:
            if type(row[key]) is not bool: raise ValueError("Expected reviewed boolean: " + key)
        for key in ["baseline_grounding", "innovation_grounding"]:
            if type(row[key]) is not int or not 1 <= row[key] <= 5: raise ValueError("Expected grounding score 1-5")
        if not isinstance(row["review_note"], str) or not row["review_note"].strip(): raise ValueError("Review evidence note required")
        actual = by_id[row["id"]]
        if actual["baseline"].get("failure"):
            if row["baseline_correct"] or row["innovation_correct"] or row["workflow_ok"] or row["baseline_grounding"] != 1 or row["innovation_grounding"] != 1:
                raise ValueError("Operational failures cannot be scored as successful answers/workflows")
        if actual["innovation"]["status"] != "model_revision":
            if row["baseline_correct"] != row["innovation_correct"] or row["baseline_grounding"] != row["innovation_grounding"] or row["baseline_fabricated_inputs"] != row["innovation_fabricated_inputs"]:
                raise ValueError("Unchanged answers require identical paired judgments")
    scores = packet["rows"]
    summary = {**automatic,
        "baseline_correct": sum(r["baseline_correct"] for r in scores),
        "innovation_correct": sum(r["innovation_correct"] for r in scores),
        "baseline_grounding_mean": statistics.mean(r["baseline_grounding"] for r in scores),
        "innovation_grounding_mean": statistics.mean(r["innovation_grounding"] for r in scores),
        "baseline_fabricated_inputs": sum(r["baseline_fabricated_inputs"] for r in scores),
        "innovation_fabricated_inputs": sum(r["innovation_fabricated_inputs"] for r in scores),
        "unchanged_workflow_successes": sum(r["workflow_ok"] for r in scores),
        "gains": [r["id"] for r in scores if r["innovation_correct"] and not r["baseline_correct"]],
        "regressions": [r["id"] for r in scores if r["baseline_correct"] and not r["innovation_correct"]],
        "review_sha256": digest(packet),
        "limitations": ["Reused ten development scenarios, not an independent generalization test",
                       "Same-model revision is not independent verification",
                       "A post-answer revision cannot repair unexecuted tool workflows",
                       "Single-reviewer judgment; reviewer identity/disclosure must be accurate"]}
    summary["adoption_signal"] = "candidate_for_review" if (
        summary["innovation_correct"] > summary["baseline_correct"] and
        summary["innovation_fabricated_inputs"] <= summary["baseline_fabricated_inputs"]
    ) else "retain_baseline; no demonstrated net correctness/fabrication benefit"
    write_json(directory / "verified_metrics.json", summary)
    print("VERIFIED_INNOVATION_METRICS", json.dumps(summary, indent=2))
    display(Markdown("| Pair | Baseline correct | Revision correct | Grounding before / after | Workflow |\n|---|---|---|---|---|\n" +
        "\n".join(f"| {r['id']} | {r['baseline_correct']} | {r['innovation_correct']} | {r['baseline_grounding']} / {r['innovation_grounding']} | {r['workflow_ok']} |" for r in scores)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].bar(["Baseline", "Revision"], [summary["baseline_correct"]/10, summary["innovation_correct"]/10])
    axes[0].set(ylim=(0, 1.05), ylabel="Answer correctness", title="All ten reviewed pairs")
    axes[1].bar(["Baseline", "Revision"], [summary["baseline_grounding_mean"], summary["innovation_grounding_mean"]])
    axes[1].set(ylim=(0, 5.2), ylabel="Grounding score (1-5)", title="Single-reviewer evidence assessment")
    fig.tight_layout(); fig.savefig(directory / "verified_comparison.png", dpi=160); plt.show()
    return summary
