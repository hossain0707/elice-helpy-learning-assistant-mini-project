"""Part0/1 orchestration. CLI execution is explicit; importing performs no work."""
import json,time
from pathlib import Path
from .common import workspace_root,read_json,read_jsonl,write_json,sha256_bytes
from .environment import verify_environment
from .data import collect_sources,prepare_clean_data
from .preprocessing import load_lfm_tokenizer,tokenize_and_freeze,LFMDataCollator,plot_lengths
from .model import load_original_model,attach_lora_and_probe
from .evaluation import validation_loss,select_validation_examples,generate_validation,evaluate_selected
from .trainer import train_full

def prepare_part1(root,config):
    source=collect_sources(root,config);clean,quality=prepare_clean_data(source,root,config["seed"])
    tokenizer=load_lfm_tokenizer(config);data,collator,manifest=tokenize_and_freeze(clean,root,config,tokenizer);plot_lengths(data,root)
    return tokenizer,data,collator,manifest,{row["source_id"]:row for row in clean},quality

def execute_part1_training(root,config,tokenizer,data,collator,manifest,lookup):
    model=load_original_model(root,config)
    run=root/"models/fine_tuned"/("lfm3_part1_"+time.strftime("%Y%m%d_%H%M%S"));run.mkdir(parents=True,exist_ok=False)
    write_json(run/"config.json",config);write_json(run/"dataset_manifest.json",manifest)
    baseline_validation=validation_loss(model,data["validation"],collator,config["microbatch"])
    print("LFM3_BASELINE_VALIDATION",json.dumps(baseline_validation,indent=2));write_json(run/"baseline_validation.json",baseline_validation)
    selected=select_validation_examples(data,config)
    baseline=generate_validation(model,tokenizer,selected,lookup,config,"unchanged_lfm3")
    write_json(run/"baseline_generations.json",baseline)
    model,probe=attach_lora_and_probe(model,tokenizer,data,collator,root,config);write_json(run/"feasibility.json",probe)
    model,run,report=train_full(model,tokenizer,data,collator,config,root,manifest,baseline_validation,run=run)
    return model,run,report,baseline

def restore_prepared(root,config):
    tokenizer=load_lfm_tokenizer(config);manifest=read_json(root/"data/processed/gsm8k/lfm3_snapshot.json")
    assert manifest["model_revision"]==config["model_revision"]
    data={}
    for split in ["train","validation"]:
        path=root/("data/"+split+"/gsm8k/records.jsonl")
        assert sha256_bytes(path.read_bytes())==manifest["artifacts"][split]["sha256"]
        data[split]=read_jsonl(path)
    lookup={row["source_id"]:row for row in read_jsonl(root/"data/processed/gsm8k/clean_records.jsonl")}
    return tokenizer,data,LFMDataCollator(tokenizer.pad_token_id,config["max_length"]),manifest,lookup

def restore_selected(root,config):
    import torch
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    pointer=read_json(root/"outputs/training/lfm3_active_run.json");run=root/pointer["run_relative"]
    assert read_json(run/"config.json")==config,"Run configuration differs; do not silently evaluate a different model."
    report=read_json(run/"training_report.json");assert report["completed_epochs"]>=2
    for name,digest in report["selected_checkpoint_hashes"].items():assert sha256_bytes((root/pointer["checkpoint_relative"]/name).read_bytes())==digest
    base=load_original_model(root,config)
    model=PeftModel.from_pretrained(base,str(root/pointer["checkpoint_relative"]),is_trainable=False)
    return model,run,report,read_json(run/"baseline_generations.json")

def main():
    import argparse
    parser=argparse.ArgumentParser(description="Explicit LFM3 Part0/1 execution; use an isolated kernel/environment after Qwen completes.")
    parser.add_argument("stage",choices=["environment","prepare","train","evaluate"]);parser.add_argument("--root",required=True)
    args=parser.parse_args();root=workspace_root(args.root);config=read_json(root/"configs/part1.json")
    verify_environment(root,config)
    if args.stage=="environment":return
    if args.stage=="prepare":prepare_part1(root,config);return
    tokenizer,data,collator,manifest,lookup=restore_prepared(root,config)
    if args.stage=="train":execute_part1_training(root,config,tokenizer,data,collator,manifest,lookup)
    else:
        model,run,report,baseline=restore_selected(root,config)
        assert read_json(run/"dataset_manifest.json")==manifest
        verified=validation_loss(model,data["validation"],collator,config["microbatch"])
        assert abs(verified["nll"]-report["selected_validation"]["nll"])<=1e-5
        evaluate_selected(model,tokenizer,data,lookup,collator,config,root,run,baseline,verified)
if __name__=="__main__":main()
