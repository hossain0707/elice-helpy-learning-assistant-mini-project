# Part 2 preparation: selected LFM3 model only; no training or model reload.
import importlib.metadata
import importlib.util
import subprocess
import sys
import hashlib
import json
import random
import time
from pathlib import Path
from collections import Counter
from IPython.display import display, Markdown

# These are the same structured-decoding dependencies as the completed agent.
# This cell is to be run by the user AFTER Part 1 finishes, not during training.
AGENT_PACKAGE_PINS = {"xgrammar": "0.2.9", "jsonschema": "4.26.0"}

def prepare_agent_dependencies(root):
    missing = []
    for name, expected in AGENT_PACKAGE_PINS.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            missing.append(name + "==" + expected)
            continue
        if actual != expected:
            raise RuntimeError(f"Agent dependency {name}=={expected} required; found {actual}. Prepare it in the LFM3 environment after training.")
    if missing:
        # Constrain the established training stack; never silently upgrade it.
        constraints = root / "configs/agent_install_constraints.txt"
        core = ["torch", "numpy", "transformers", "peft", "accelerate"]
        constraints.write_text("\n".join(p + "==" + importlib.metadata.version(p) for p in core) + "\n", encoding="utf-8")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-c", str(constraints), *missing])
    subprocess.check_call([sys.executable, "-m", "pip", "check"])
    import xgrammar
    import jsonschema
    versions = {p: importlib.metadata.version(p) for p in AGENT_PACKAGE_PINS}
    write_json(root / "outputs/agent_dependencies.json", versions)
    return versions

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)

def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()

def preserve_json(path, value):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise RuntimeError("Saved protocol differs; preserve evidence and use a new explicit run directory: " + str(path))
    else:
        write_json(path, value)

def initialize_part2():
    required = ["fine_tuned_model", "tokenizer", "lfm_training_report", "lfm_run", "lfm_evaluation"]
    if any(name not in globals() for name in required):
        raise RuntimeError("Finish Steps 1.5 and 1.6 first. Part 2 will not load a base model or restart training.")
    if lfm_training_report.get("completed_epochs", 0) < 2:
        raise RuntimeError("A complete assessed training run is required.")
    if fine_tuned_model is not lfm_model or tokenizer is not lfm_tokenizer:
        raise RuntimeError("Use the exact selected LFM3 model and tokenizer exported in Step 1.6.")
    selected = (ROOT / lfm_training_report["checkpoint_relative"]).resolve()
    if not selected.is_relative_to(ROOT.resolve()):
        raise RuntimeError("Selected checkpoint is outside this LFM3 workspace.")
    for name, expected in lfm_training_report["selected_checkpoint_hashes"].items():
        if hashlib.sha256((selected / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError("Selected adapter integrity mismatch: " + name)
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(selected.iterdir()) if p.is_file()}
    folder = Path(lfm_run) / "agent_assessment_v1"
    folder.mkdir(parents=True, exist_ok=True)
    versions = prepare_agent_dependencies(ROOT)
    return folder, manifest, versions

RUN_ROOT, checkpoint_manifest, agent_dependency_versions = initialize_part2()
print("LFM3_AGENT_ARTIFACT_ROOT", RUN_ROOT)
print("Selected Part 1 adapter verified. No Qwen weights, historical answers or old scores are loaded.")
