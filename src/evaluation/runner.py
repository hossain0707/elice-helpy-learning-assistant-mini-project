# Step 3.2 -- Fresh LFM3 evaluation; references are never passed to helpy_agent.
EVALUATION_RECORDS = {}
for name, protocol in EVALUATION_PROTOCOLS.items():
    path = RUN_ROOT / "evaluation" / name / "records.jsonl"
    records = read_jsonl(path) if path.exists() else []
    by_id = {x["id"]: x for x in protocol["cases"]}
    if len(records) > len(by_id) or len({r["id"] for r in records}) != len(records):
        raise RuntimeError("Unexpected/duplicate existing evaluation records.")
    for i, record in enumerate(records):
        if record["id"] != protocol["execution_order"][i] or record["protocol_sha256"] != digest(protocol):
            raise RuntimeError("Changed saved evaluation protocol or execution order.")
        if any(record.get(k) != v for k, v in by_id[record["id"]].items()):
            raise RuntimeError("Changed frozen evaluation case.")
        if hashlib.sha256(record["answer"].encode()).hexdigest() != record["answer_sha256"]:
            raise RuntimeError("Changed saved answer.")
        for generation in record["generations"]:
            if hashlib.sha256(generation["raw"].encode()).hexdigest() != generation["raw_sha256"]:
                raise RuntimeError("Changed saved raw generation.")
        print("SAVED_LFM3_EVALUATION_RECORD", json.dumps(record, ensure_ascii=False, indent=2))
    for case_id in protocol["execution_order"][len(records):]:
        case = by_id[case_id]
        before = len(PART2_RUN_RECORDS)
        answer = helpy_agent(case["query"])
        assert len(PART2_RUN_RECORDS) == before + 1
        actual = PART2_RUN_RECORDS[-1]
        assert actual["model_calls"] <= MAX_STEPS
        record = {**case, **actual, "protocol_sha256": digest(protocol),
                  "answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
                  "correct": None, "faithfulness": None, "clarity": None}
        records.append(record)
        write_jsonl(path, records)
        print("FRESH_LFM3_EVALUATION_RECORD", json.dumps(record, ensure_ascii=False, indent=2))
    EVALUATION_RECORDS[name] = records
results = EVALUATION_RECORDS["primary"]
assert len(results) == 15
print("Review all new answers against the frozen references before reporting semantic metrics.")
