# Step 2.4 -- Six established development demonstrations; no final-test references.
PART2_DEMOS = ['A laboratory fills 7 bottles with 425 grams each. Convert one bottle to kilograms, then calculate the total kilograms using the tools.', 'Use the calculator to check (97-25)/8.', 'Search the teaching notes and explain why an outlier can affect the mean more than the median.', 'A museum charges 9 dollars per admission. What was its total admission revenue? Explain any missing information.', 'Try the calculator on 21/0 and explain what its actual result means.', 'Try converting 12 centimetres into kilograms using the unit tool and explain the actual outcome.']
demo_protocol = {"queries": PART2_DEMOS, "agent": AGENT_RUNTIME_PROTOCOL,
                 "note": "Reused development questions; successes require fresh semantic/workflow review."}
preserve_json(RUN_ROOT / "agent/demo_protocol.json", demo_protocol)
demo_path = RUN_ROOT / "agent/demonstrations.jsonl"
demo_records = read_jsonl(demo_path) if demo_path.exists() else []
if len(demo_records) > len(PART2_DEMOS):
    raise RuntimeError("Unexpected saved demonstrations; do not overwrite evidence.")
for i, row in enumerate(demo_records):
    if row["query"] != PART2_DEMOS[i] or row["agent_protocol_sha256"] != digest(AGENT_RUNTIME_PROTOCOL):
        raise RuntimeError("Saved demonstration protocol mismatch.")
    if digest(row["record"]) != row["record_sha256"]:
        raise RuntimeError("Changed demonstration record.")
    print("SAVED_LFM3_DEMONSTRATION", json.dumps(row, ensure_ascii=False, indent=2))
for query in PART2_DEMOS[len(demo_records):]:
    print("PART2_DEMO_QUERY", query)
    helpy_agent(query)
    actual = PART2_RUN_RECORDS[-1]
    assert actual["model_calls"] <= MAX_STEPS
    demo_records.append({"query": query, "record": actual, "record_sha256": digest(actual),
                         "agent_protocol_sha256": digest(AGENT_RUNTIME_PROTOCOL)})
    write_jsonl(demo_path, demo_records)
PART2_DEMONSTRATION_RECORDS = [r["record"] for r in demo_records]
print("All demonstration records preserved. Runner success is not semantic success; review tools, answers and traces separately.")
