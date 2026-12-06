"""Two complete LoRA epochs; best full-validation-loss selection and verified export."""
import math,time,random,json
from collections import Counter
from .common import write_json,sha256_bytes
from .evaluation import validation_loss

def train_full(model,tokenizer,data,collator,config,root,manifest,baseline_validation,run=None):
    import torch
    from peft import set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    assert config["epochs"]>=2 and getattr(model,"peft_config",None)
    random.seed(config["seed"]);torch.manual_seed(config["seed"]);torch.cuda.manual_seed_all(config["seed"])
    if run is None:
        run=root/"models/fine_tuned"/("lfm3_part1_"+time.strftime("%Y%m%d_%H%M%S"));run.mkdir(parents=True,exist_ok=False)
    else:assert run.is_dir(),"Create the run directory before baseline generation."
    write_json(run/"config.json",config);write_json(run/"dataset_manifest.json",manifest)
    trainable=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(trainable,lr=config["learning_rate"],weight_decay=config["weight_decay"])
    effective=config["microbatch"]*config["gradient_accumulation"]
    steps_per_epoch=math.ceil(len(data["train"])/effective);total_steps=steps_per_epoch*config["epochs"];warmup=max(1,math.ceil(config["warmup_fraction"]*total_steps))
    best_loss=float("inf");best_path=None;updates=0;exposures=Counter();history=[];epoch_reports=[];compute_seconds=0.;started=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,config["epochs"]+1):
        order=list(range(len(data["train"])));random.Random(config["seed"]+epoch).shuffle(order)
        numerator=0.;denominator=0
        for start in range(0,len(order),effective):
            indices=order[start:start+effective];items=[data["train"][i] for i in indices]
            total_tokens=sum(sum(v!=-100 for v in row["labels"][1:]) for row in items)
            scale=(updates+1)/warmup if updates<warmup else .5*(1+math.cos(math.pi*(updates+1-warmup)/(total_steps-warmup)))
            for group in optimizer.param_groups:group["lr"]=config["learning_rate"]*scale
            model.train();model.config.use_cache=False;optimizer.zero_grad(set_to_none=True);tick=time.perf_counter();step_sum=0.
            for offset in range(0,len(items),config["microbatch"]):
                batch={k:v.to("cuda") for k,v in collator(items[offset:offset+config["microbatch"]]).items()}
                count=int((batch["labels"][:,1:]!=-100).sum().item());loss=model(**batch,use_cache=False).loss
                assert torch.isfinite(loss).item();(loss*(count/total_tokens)).backward();step_sum+=loss.item()*count
            norm=torch.nn.utils.clip_grad_norm_(trainable,1.);assert torch.isfinite(norm).item();optimizer.step();torch.cuda.synchronize();compute_seconds+=time.perf_counter()-tick
            updates+=1;exposures.update(indices);numerator+=step_sum;denominator+=total_tokens
            point={"epoch":epoch,"update":updates,"loss":step_sum/total_tokens,"learning_rate":optimizer.param_groups[0]["lr"]};history.append(point)
            if updates%25==0:
                write_json(run/"progress.json",{**point,"total_updates":total_steps,"supervised_tokens_processed":denominator,"wall_seconds":time.perf_counter()-started})
                write_json(run/"steps_partial.json",history)
                print("LFM3_TRAINING_PROGRESS",json.dumps(point),flush=True)
        metrics=validation_loss(model,data["validation"],collator,config["microbatch"])
        result={"epoch":epoch,"update":updates,"training_loss":numerator/denominator,**metrics};epoch_reports.append(result)
        checkpoint=run/("epoch_"+str(epoch));model.save_pretrained(checkpoint);tokenizer.save_pretrained(checkpoint)
        write_json(run/("epoch_"+str(epoch)+"_metrics.json"),result)
        if metrics["nll"]<best_loss:best_loss=metrics["nll"];best_path=checkpoint
        print("LFM3_EPOCH_RESULT",json.dumps(result))
    assert updates==total_steps and len(exposures)==len(data["train"]) and set(exposures.values())=={config["epochs"]}
    state=load_peft_weights(str(best_path),device="cpu");loaded=set_peft_model_state_dict(model,state)
    assert not [k for k in loaded.missing_keys if "lora_" in k] and not loaded.unexpected_keys
    selected=validation_loss(model,data["validation"],collator,config["microbatch"])
    assert math.isclose(selected["nll"],best_loss,rel_tol=1e-5,abs_tol=1e-5)
    checkpoint_hashes={p.name:sha256_bytes(p.read_bytes()) for p in [best_path/"adapter_config.json"]+sorted(best_path.glob("adapter_model*.safetensors"))}
    report={"selected_checkpoint_hashes":checkpoint_hashes,"completed_epochs":config["epochs"],"optimizer_updates":updates,"unique_examples":len(exposures),"exposures_per_example":config["epochs"],"checkpoint_relative":best_path.relative_to(root).as_posix(),"criterion":"minimum full validation assistant-token loss among trained epoch checkpoints","selected_validation":selected,"baseline_validation":baseline_validation,"epochs":epoch_reports,"training_compute_seconds":compute_seconds,"training_stage_wall_seconds":time.perf_counter()-started,"peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,"status":"training verified; generated evaluation/manual review pending"}
    write_json(run/"training_report.json",report);write_json(run/"steps.json",history)
    write_json(root/"outputs/training/lfm3_active_run.json",{"run_relative":run.relative_to(root).as_posix(),"checkpoint_relative":best_path.relative_to(root).as_posix(),"model_revision":config["model_revision"]})
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.5));ax.plot([x["update"] for x in history],[x["loss"] for x in history],alpha=.3,label="training effective batch")
    ax.plot([0]+[x["update"] for x in epoch_reports],[baseline_validation["nll"]]+[x["nll"] for x in epoch_reports],marker="o",label="full validation")
    ax.set(xlabel="Optimizer update",ylabel="Assistant-token cross entropy");ax.legend();fig.tight_layout();fig.savefig(run/"loss_curves.png",dpi=160);plt.show()
    print("LFM3_PART1_TRAINING_COMPLETE",json.dumps(report,indent=2));return model,run,report
