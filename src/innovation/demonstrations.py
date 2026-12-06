# Part 4 -- Ten paired demonstrations; baseline is never regenerated for the revision.
YOLO_RECORDS = []
_yolo_path = RUN_ROOT / "innovation/records.jsonl"
if _yolo_path.exists():
    YOLO_RECORDS = read_jsonl(_yolo_path)
if len(YOLO_RECORDS) > len(YOLO_PROTOCOL["cases"]):
    raise RuntimeError("Unexpected saved Part 4 records; preserve them rather than overwrite.")
for index, record in enumerate(YOLO_RECORDS):
    case = YOLO_PROTOCOL["cases"][index]
    if record["id"] != case["id"] or record["query"] != case["query"] or record["protocol_sha256"] != digest(YOLO_PROTOCOL):
        raise RuntimeError("Saved Part 4 question/protocol mismatch")
    verify_innovation_record(record)
    print("SAVED_LFM3_INNOVATION_PAIR", json.dumps(record, ensure_ascii=False, indent=2))
for case in YOLO_PROTOCOL["cases"][len(YOLO_RECORDS):]:
    print("YOLO_QUERY", case["id"], case["query"])
    baseline = part2_agent.run(case["query"], print_trace=True)
    revised = revise_with_evidence(part2_agent, baseline, agent_generator, format_helpy, max_calls=MAX_STEPS)
    record = {"id": case["id"], "query": case["query"], "baseline": baseline,
              "innovation": revised, "protocol_sha256": digest(YOLO_PROTOCOL)}
    verify_innovation_record(record)
    YOLO_RECORDS.append(record)
    write_jsonl(_yolo_path, YOLO_RECORDS)
    print("FRESH_LFM3_INNOVATION_PAIR", json.dumps(record, ensure_ascii=False, indent=2))
assert len(YOLO_RECORDS) == 10
print("All ten pairs retained. No previous model's judgments are applied.")
