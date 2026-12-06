"""Model-specific serialization, final grouped split and immutable snapshot."""
import json,re,random,math
from collections import Counter
from .common import helpy_target,parse_helpy,grouped_split,write_json,write_jsonl,MATH_SYSTEM,sha256_bytes

def load_lfm_tokenizer(config):
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(config["model_id"],revision=config["model_revision"],trust_remote_code=True)
    if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side="right"
    return tokenizer

def encode_record(row,tokenizer):
    prefix=tokenizer.apply_chat_template([{"role":"system","content":MATH_SYSTEM},{"role":"user","content":row["instruction"]}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
    # LFM3's pinned native non-thinking prompt closes its own think tag in the prefix.
    assert prefix.endswith("<think></think>"),"Pinned LFM3 template changed; inspect assistant boundary."
    target=helpy_target(row["reasoning"],row["response"])
    assert parse_helpy(target)
    p=tokenizer(prefix,add_special_tokens=False)["input_ids"];t=tokenizer(target+tokenizer.eos_token,add_special_tokens=False)["input_ids"]
    assert tokenizer.decode(p+t,skip_special_tokens=False)==prefix+target+tokenizer.eos_token
    assert t[-1]==tokenizer.eos_token_id and p
    return {"source_id":row["source_id"],"input_ids":p+t,"attention_mask":[1]*(len(p)+len(t)),"labels":[-100]*len(p)+t}

class LFMDataCollator:
    def __init__(self,pad_token_id,max_length=512):self.pad_token_id=pad_token_id;self.max_length=max_length
    def __call__(self,items):
        import torch
        width=max(len(x["input_ids"]) for x in items);assert width<=self.max_length
        batch={key:torch.tensor([x[key]+[pad]*(width-len(x[key])) for x in items],dtype=torch.long) for key,pad in [("input_ids",self.pad_token_id),("attention_mask",0),("labels",-100)]}
        for i,row in enumerate(items):
            n=len(row["input_ids"]);assert batch["labels"][i,:n].tolist()==row["labels"]
            assert (batch["labels"][i,n:]==-100).all() and (batch["attention_mask"][i,n:]==0).all()
        return batch

def tokenize_and_freeze(rows,root,config,tokenizer):
    encoded={};retained=[];overlength=[]
    for row in rows:
        item=encode_record(row,tokenizer)
        if len(item["input_ids"])>config["max_length"]:overlength.append({"source_id":row["source_id"],"tokens":len(item["input_ids"]),"reason":"whole example excluded; no target truncation","instruction":row["instruction"],"reasoning":row["reasoning"],"response":row["response"]})
        else:encoded[row["source_id"]]=item;retained.append(row)
    assert len(retained)>=1000
    train,val=grouped_split(retained,config["seed"])
    data={"train":[encoded[x["source_id"]] for x in train],"validation":[encoded[x["source_id"]] for x in val]}
    collator=LFMDataCollator(tokenizer.pad_token_id,config["max_length"])
    artifacts={}
    for split,items in data.items():
        for row in items:
            ids,labels=row["input_ids"],row["labels"];first=next(i for i,v in enumerate(labels) if v!=-100)
            assert 0<first<len(ids)<=512 and labels[first:]==ids[first:] and all(v==-100 for v in labels[:first])
        ordered=sorted(items,key=lambda x:len(x["input_ids"]));collator([ordered[0],ordered[-1]])
        digest=write_jsonl(root/("data/"+split+"/gsm8k/records.jsonl"),items,immutable=True)
        artifacts[split]={"records":len(items),"sha256":digest,"max_tokens":max(len(x["input_ids"]) for x in items),"supervised_tokens":sum(sum(v!=-100 for v in x["labels"]) for x in items)}
    manifest={"model_id":config["model_id"],"model_revision":config["model_revision"],"tokenizer_chat_template_sha256":sha256_bytes(tokenizer.chat_template.encode()),"dataset_revision":config["gsm8k_revision"],"seed":config["seed"],"max_length":512,"input_rows":len(rows),"retained":len(retained),"overlength_count":len(overlength),"artifacts":artifacts,"quality_limitations":["Whole-record exclusions preserve complete reasoning/tags but may bias lengths","Grouped split reduces known overlap without proving semantic independence","LFM3 compatibility and model gradients still require actual checks"]}
    write_json(root/"data/processed/gsm8k/overlength.json",overlength)
    path=root/"data/processed/gsm8k/lfm3_snapshot.json"
    if path.exists():
        previous=json.loads(path.read_text(encoding="utf-8"));assert previous==manifest,"Frozen manifest changed; use an explicit new version instead of overwriting."
    else:write_json(path,manifest)
    print("LFM3_TOKENIZATION_REPORT",json.dumps(manifest,indent=2))
    for row in overlength:print("LFM3_OVERLENGTH_REVIEW",json.dumps(row,ensure_ascii=False))
    return data,collator,manifest

def plot_lengths(data,root,filename="lfm3_final_lengths.png"):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,3.5))
    for split,items in data.items():ax.hist([len(x["input_ids"]) for x in items],bins=35,alpha=.5,label=split)
    ax.axvline(512,color="red",linestyle="--");ax.set(xlabel="Full serialized LFM3 tokens",ylabel="Examples");ax.legend();fig.tight_layout()
    folder=root/"outputs/charts";folder.mkdir(parents=True,exist_ok=True);fig.savefig(folder/filename,dpi=160);plt.show()
