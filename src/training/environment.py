"""Record actual dependency and hardware readiness without downloading a model."""
import importlib
import importlib.metadata
import json
import os
import platform
from pathlib import Path
import random
import shutil
import sys
from .common import write_json


def verify_environment(root, config):
    root = Path(root).resolve()
    # Caches belong to this project rather than a sibling model workspace.
    for name, folder in {
        "HF_HOME": ".cache/huggingface", "TORCH_HOME": ".cache/torch",
        "MPLCONFIGDIR": ".cache/matplotlib", "XDG_CACHE_HOME": ".cache",
        "TRITON_CACHE_DIR": ".cache/triton", "TORCHINDUCTOR_CACHE_DIR": ".cache/torchinductor",
    }.items():
        os.environ[name] = str(root / folder)
    report = {"python": sys.version, "interpreter": sys.executable,
              "platform": platform.platform(), "packages": {}, "errors": [],
              "model_downloaded": False, "model_compatibility_verified": False,
              "training_started": False}
    if Path(sys.prefix).resolve() != (root / ".venv-lfm3").resolve():
        report["errors"].append("Use the project-local .venv-lfm3 interpreter, not a shared/global environment.")
    if sys.version_info[:2] != (3, 12):
        report["errors"].append("Select the separate project-local Python 3.12 LFM3 kernel.")
    aliases = {"rouge-score": "rouge_score"}
    for name, expected in config["required_packages"].items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = None
        entry = {"expected": expected, "actual": actual, "import_verified": False}
        if actual is None or actual.split("+")[0] != expected:
            report["errors"].append(name + ": required pinned version is missing or differs")
        else:
            try:
                importlib.import_module(aliases.get(name, name.replace("-", "_")))
                entry["import_verified"] = True
            except Exception as exc:
                entry["import_error"] = type(exc).__name__ + ": " + str(exc)[:300]
                report["errors"].append(name + ": import failed")
        report["packages"][name] = entry
    report["accessible_logical_cpus"] = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    report["free_storage_gib"] = shutil.disk_usage(root).free / 2**30
    output = root / "outputs/environment.json"
    write_json(output, report)
    if report["errors"]:
        raise RuntimeError("LFM3 environment is not ready; see outputs/environment.json\n" + json.dumps(report, indent=2))

    import psutil
    import numpy as np
    import torch
    limits = [psutil.virtual_memory().total]
    for filename in ["/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            value = Path(filename).read_text().strip()
            if value.isdigit() and 0 < int(value) < 2**60:
                limits.append(int(value))
        except OSError:
            pass
    report["memory_limit_gib"] = min(limits) / 2**30
    report["available_ram_gib"] = psutil.virtual_memory().available / 2**30
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    assert torch.from_numpy(np.array([1., 2.], dtype=np.float32)).sum().item() == 3
    assert np.array_equal(torch.tensor([1., 2.]).numpy(), np.array([1., 2.], dtype=np.float32))
    report.update(seed=config["seed"], cpu_numpy_torch_interop="passed",
                  cuda_available=torch.cuda.is_available(), torch_cuda=torch.version.cuda,
                  gpu_compute_test_performed=False)
    report["training_hardware_ready"] = False
    if report["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        report.update(gpu_name=props.name, allocated_gpu_gib=total/2**30,
                      free_gpu_gib=free/2**30, gpu_sms=props.multi_processor_count,
                      bf16_supported=torch.cuda.is_bf16_supported())
        report["training_hardware_ready"] = bool(report["bf16_supported"] and free >= 12*2**30 and report["free_storage_gib"] >= 20)
    report["dependency_environment_ready"] = True
    report["model_feasibility_ready"] = False
    write_json(output, report)
    write_json(root/"outputs/dependencies_actual.json", {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata.get("Name")})
    print("LFM3_ENVIRONMENT", json.dumps(report, indent=2))
    return report
