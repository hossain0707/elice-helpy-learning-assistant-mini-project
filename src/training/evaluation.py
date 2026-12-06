"""Controlled direct inference and scientific validation metrics."""
import json,math,time,random,statistics,hashlib
from .common import MATH_SYSTEM,helpy_target,parse_helpy,write_json

def validation_loss(model,records,collator,batch_size=1):
    import torch
    model.eval();model.config.use_cache=False;numerator=0.;tokens=0
    with torch.no_grad():
        for start in range(0,len(records),batch_size):
            batch={k:v.to("cuda") for k,v in collator(records[start:start+batch_size]).items()}
            count=int((batch["labels"][:,1:]!=-100).sum().item());loss=model(**batch,use_cache=False).loss
            assert count>0 and torch.isfinite(loss).item()
            numerator+=loss.item()*count;tokens+=count
            if start%400==0:print("LFM3_VALIDATION_PROGRESS",start,len(records))
    nll=numerator/tokens
    return {"nll":nll,"perplexity":math.exp(nll),"supervised_tokens":tokens,"examples":len(records),"scope":"teacher-forced assistant tokens includingEOS; prompts/padding excluded"}

def select_validation_examples(data,config):
    return random.Random(config["seed"]).sample(sorted(data["validation"],key=lambda x:x["source_id"]),min(config["evaluation_n"],len(data["validation"])))

def generate_validation(model,tokenizer,selected,source_lookup,config,condition):
    import torch
    model.eval();model.config.use_cache=True;results=[]
    for encoded in selected:
        row=source_lookup[encoded["source_id"]]
        prompt=tokenizer.apply_chat_template([{"role":"system","content":MATH_SYSTEM},{"role":"user","content":row["instruction"]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=tokenizer(prompt,add_special_tokens=False,return_tensors="pt").to("cuda")
        assert inputs["input_ids"].shape[1]+config["generation_max_new_tokens"]<=model.config.max_position_embeddings
        started=time.perf_counter()
        with torch.no_grad():output=model.generate(**inputs,max_new_tokens=config["generation_max_new_tokens"],do_sample=False,use_cache=True,pad_token_id=tokenizer.pad_token_id,eos_token_id=tokenizer.eos_token_id)
        generated_ids=output[0,inputs["input_ids"].shape[1]:]
        generated_tokens=int(generated_ids.shape[0])
        ended_with_eos=bool(generated_tokens and int(generated_ids[-1])==tokenizer.eos_token_id)
        text=tokenizer.decode(generated_ids,skip_special_tokens=True)
        parsed=parse_helpy(text)
        record={"source_id":row["source_id"],"condition":condition,"instruction":row["instruction"],"expected":helpy_target(row["reasoning"],row["response"]),"reference":row["response"],"output":text,"format_ok":parsed is not None,"response":parsed["response"] if parsed else None,"latency_s":time.perf_counter()-started,"input_tokens":int(inputs["input_ids"].shape[1]),"generated_tokens":generated_tokens,"termination_reason":"eos" if ended_with_eos else "generation_limit_or_other_stop","output_sha256":hashlib.sha256(text.encode()).hexdigest(),"mathematical_correct":None,"explanation_correct":None,"review_status":"manual review pending; no semantic correctness inferred"}
        results.append(record);print("LFM3_GENERATION",json.dumps(record,ensure_ascii=False))
    return results

def score_generations(baseline,candidate):
    from rouge_score import rouge_scorer
    assert [r["source_id"] for r in baseline]==[r["source_id"] for r in candidate]
    scorer=rouge_scorer.RougeScorer(["rougeL"],use_stemmer=True);summary={}
    for condition,records in [("baseline",baseline),("fine_tuned",candidate)]:
        scores=[scorer.score(row["expected"],row["output"])["rougeL"].fmeasure for row in records]
        summary[condition]={"n":len(records),"rouge_l_mean":statistics.mean(scores),"rouge_l_sample_std":statistics.stdev(scores) if len(scores)>1 else 0.,"raw_format_correct":sum(row["format_ok"] for row in records),"raw_format_rate":sum(row["format_ok"] for row in records)/len(records),"median_latency_s":statistics.median(row["latency_s"] for row in records)}
    return summary

def evaluate_selected(model,tokenizer,data,source_lookup,collator,config,root,run,baseline,selected_validation):
    chosen=select_validation_examples(data,config)
    candidate_path=run/"candidate_generations.json"
    if candidate_path.exists():candidate=json.loads(candidate_path.read_text(encoding="utf-8"))
    else:
        candidate=generate_validation(model,tokenizer,chosen,source_lookup,config,"selected_lfm3_part1");write_json(candidate_path,candidate)
    assert len(candidate)==len(chosen) and [r["source_id"] for r in candidate]==[r["source_id"] for r in chosen]
    metrics=score_generations(baseline,candidate)
    report={"full_validation":selected_validation,"generated_metrics":metrics,"generation_conditions":{"thinking_requested":False,"sampling":False,"max_new_tokens":config["generation_max_new_tokens"],"raw_thinking_or_tag_violations_preserved":True},"rouge_scope":"entire Helpy target; lexical overlap,not mathematical correctness","manual_semantic_review":"pending for every paired output","limitations":["Small seeded validation sample is not independent Part3","Benchmark contamination cannot be ruled out","Disabling native thinking is documented as imperfect; raw violations count","GSM8K supports mathematics,not broad programming/science claims"],"status":"numeric evaluation executed; semantic review and reflections pending"}
    write_json(run/"evaluation.json",report);write_json(run/"manual_review_packet.json",baseline+candidate)
    print("LFM3_PART1_METRICS",json.dumps(report,indent=2))
    for row in candidate[:3]:print("LFM3_REQUIRED_DEMONSTRATION",json.dumps(row,ensure_ascii=False,indent=2))
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(9,3.5));labels=["baseline","fine_tuned"]
    axes[0].bar(labels,[metrics[k]["rouge_l_mean"] for k in labels],yerr=[metrics[k]["rouge_l_sample_std"] for k in labels],capsize=4);axes[0].set(ylabel="ROUGE-L F1",title="Validation sample; sampleSD")
    axes[1].bar(labels,[metrics[k]["raw_format_rate"] for k in labels]);axes[1].set(ylim=(0,1.05),ylabel="Raw format compliance");fig.tight_layout();fig.savefig(run/"evaluation.png",dpi=160);plt.show()
    return report,candidate
