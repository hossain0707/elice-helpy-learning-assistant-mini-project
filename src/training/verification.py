"""CPU-only checks of an actual completed LFM3 run; no model execution."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(value, description):
    if not value:
        raise ValueError(description)


def verify_run(root, evaluation=False):
    root = Path(root).resolve()
    pointer = read(root / "outputs/training/lfm3_active_run.json")
    run = root / pointer["run_relative"]
    checkpoint = root / pointer["checkpoint_relative"]
    check(run.resolve().is_relative_to(root) and checkpoint.resolve().is_relative_to(root), "Run path escapes LFM3")
    config = read(run / "config.json")
    report = read(run / "training_report.json")
    snapshot = read(run / "dataset_manifest.json")
    check(snapshot == read(root / "data/processed/gsm8k/lfm3_snapshot.json"), "Prepared snapshot changed")
    for split in ("train", "validation"):
        data = (root / "data" / split / "gsm8k/records.jsonl").read_bytes()
        check(hashlib.sha256(data).hexdigest() == snapshot["artifacts"][split]["sha256"], "Frozen dataset mismatch: " + split)
    expected_updates = math.ceil(snapshot["artifacts"]["train"]["records"] /
                                 (config["microbatch"] * config["gradient_accumulation"])) * config["epochs"]
    check(report["completed_epochs"] == config["epochs"] >= 2, "Incomplete epoch count")
    check(report["optimizer_updates"] == expected_updates, "Optimizer update count mismatch")
    check(report["unique_examples"] == snapshot["artifacts"]["train"]["records"], "Training example coverage mismatch")
    check(report["exposures_per_example"] == config["epochs"], "Example exposure mismatch")
    check(len(report["epochs"]) == config["epochs"], "Missing epoch results")
    best = min(report["epochs"], key=lambda item: item["nll"])
    check(checkpoint.name == "epoch_" + str(best["epoch"]), "Checkpoint is not best by full validation loss")
    check(math.isclose(best["nll"], report["selected_validation"]["nll"], abs_tol=1e-5, rel_tol=1e-5), "Selected model reload validation mismatch")
    check(math.isclose(math.exp(report["selected_validation"]["nll"]), report["selected_validation"]["perplexity"], rel_tol=1e-12), "Perplexity calculation mismatch")
    for name, expected in report["selected_checkpoint_hashes"].items():
        check(hashlib.sha256((checkpoint/name).read_bytes()).hexdigest() == expected, "Adapter integrity failure: " + name)
    for name in ("adapter_config.json", "tokenizer.json", "tokenizer_config.json"):
        check((checkpoint/name).is_file(), "Missing checkpoint component: " + name)
    adapter = read(checkpoint/"adapter_config.json")
    check(adapter["peft_type"] == "LORA" and adapter["r"] == config["lora_rank"] and adapter["lora_alpha"] == config["lora_alpha"], "Saved LoRA configuration mismatch")
    files = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in sorted(checkpoint.iterdir()) if file.is_file()}
    full_manifest = {"checkpoint_relative": pointer["checkpoint_relative"], "model_revision": config["model_revision"], "member_sha256": files}
    manifest_path = run / "selected_checkpoint_full_manifest.json"
    if manifest_path.exists():
        check(read(manifest_path) == full_manifest, "Full checkpoint manifest changed")
    else:
        manifest_path.write_text(json.dumps(full_manifest, indent=2), encoding="utf-8")
    result = {"completed_epochs": report["completed_epochs"], "optimizer_updates": expected_updates,
              "selected_epoch": best["epoch"], "selected_checkpoint": pointer["checkpoint_relative"],
              "checkpoint_files_verified": len(files), "dataset_fingerprints_verified": True,
              "gpu_inference_performed_by_verifier": False, "semantic_review": "Not inferred by this verifier"}
    if evaluation:
        baseline = read(run/"baseline_generations.json")
        candidate = read(run/"candidate_generations.json")
        check(len(baseline) == len(candidate) == config["evaluation_n"], "Paired generation count mismatch")
        check([r["source_id"] for r in baseline] == [r["source_id"] for r in candidate], "Evaluation pairing mismatch")
        for record in baseline + candidate:
            check(hashlib.sha256(record["output"].encode()).hexdigest() == record["output_sha256"], "Generation hash mismatch")
        from .evaluation import score_generations
        measured = score_generations(baseline, candidate)
        saved = read(run/"evaluation.json")["generated_metrics"]
        check(measured == saved, "Saved ROUGE/format/latency metric mismatch")
        result.update(paired_generations_verified=len(baseline)+len(candidate), numeric_metrics_recomputed=True)
    (run/"artifact_verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("LFM3_ARTIFACT_VERIFICATION", json.dumps(result, indent=2))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--evaluation", action="store_true")
    arguments = parser.parse_args()
    verify_run(arguments.root, arguments.evaluation)


if __name__ == "__main__":
    main()
