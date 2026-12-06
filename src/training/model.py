"""Pinned model loading and weight-preserving gradient/adapter feasibility checks."""
import json,time,math
from .common import sha256_bytes,write_json

def load_original_model(root,config):
    import torch
    from transformers import AutoModelForCausalLM
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    for name,digest in config["custom_file_sha256"].items():
        path=root/"models/base/source_audit"/name
        assert path.exists() and sha256_bytes(path.read_bytes())==digest,"Run source verification before executing pinned model code."
    free,total=torch.cuda.mem_get_info()
    assert free/2**30>=12,"Need a dedicated free GPU slot; do not co-run with Qwen training. No processes are stopped."
    model=AutoModelForCausalLM.from_pretrained(config["model_id"],revision=config["model_revision"],code_revision=config["model_revision"],trust_remote_code=True,dtype=torch.bfloat16,device_map={"":"cuda"})
    assert not getattr(model,"peft_config",None),"Baseline must be original weights."
    model.eval();return model

def attach_lora_and_probe(model,tokenizer,data,collator,root,config):
    import torch
    from peft import get_peft_model,LoraConfig,TaskType
    assert not getattr(model,"peft_config",None),"Do not silently continue a previous adapter."
    batch={k:v.to("cuda") for k,v in collator(data["train"][:config["microbatch"]]).items()}
    model.eval();model.config.use_cache=False
    with torch.no_grad():base_loss=model(**batch,use_cache=False).loss.item()
    model=get_peft_model(model,LoraConfig(task_type=TaskType.CAUSAL_LM,r=config["lora_rank"],lora_alpha=config["lora_alpha"],lora_dropout=config["lora_dropout"],target_modules=config["target_modules"]))
    model.eval()
    with torch.no_grad():adapter_loss=model(**batch,use_cache=False).loss.item()
    assert math.isclose(base_loss,adapter_loss,rel_tol=1e-5,abs_tol=1e-5),"Initial adapter changes baseline unexpectedly."
    trainable=[(name,p) for name,p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name,p in trainable)
    versions=[(name,p._version) for name,p in model.named_parameters()]
    torch.cuda.reset_peak_memory_stats();started=time.perf_counter();model.train();model.zero_grad(set_to_none=True)
    loss=model(**batch,use_cache=False).loss;assert torch.isfinite(loss).item();loss.backward();torch.cuda.synchronize()
    gradients=[p.grad for _,p in trainable if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all().item() for g in gradients)
    assert any(torch.count_nonzero(g).item()>0 for g in gradients),"No nonzero adapter gradient."
    assert versions==[(name,p._version) for name,p in model.named_parameters()],"Probe modified weights."
    report={"baseline_probe_loss":base_loss,"initial_adapter_probe_loss":adapter_loss,"forward_backward_seconds":time.perf_counter()-started,"peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,"trainable_parameters":sum(p.numel() for _,p in trainable),"total_parameters":sum(p.numel() for p in model.parameters()),"trainable_module_names":[name for name,_ in trainable],"optimizer_steps":0,"probe_weights_modified":False,"status":"compatibility evidence only; not training quality"}
    model.zero_grad(set_to_none=True);model.eval();write_json(root/"outputs/training/lfm3_feasibility.json",report)
    print("LFM3_GRADIENT_FEASIBILITY",json.dumps(report,indent=2));return model,report
