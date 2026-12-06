"""Shared portable IO and exact-format utilities. No side effects on import."""
from pathlib import Path
import json,hashlib,re,math,random,os

MATH_SYSTEM="You are Helpy, an educational mathematics assistant. Provide a concise educational explanation in <reasoning> tags followed by the final answer in <response> tags. Do not add other text."

def workspace_root(explicit=None):
    if explicit is not None:root=Path(explicit).resolve()
    else:
        cwd=Path.cwd()
        if cwd.name.casefold()=="qwen":raise RuntimeError("Do not execute LFM3 in the active Qwen kernel/project directory.")
        root=cwd if cwd.name.casefold()=="lfm3" else cwd/"lfm3"
    root.mkdir(parents=True,exist_ok=True)
    return root

def sha256_bytes(payload):return hashlib.sha256(payload).hexdigest()
def read_json(path):return json.loads(Path(path).read_text(encoding="utf-8"))
def read_jsonl(path):
    # JSONL records end at LF. str.splitlines() also splits valid U+2028/U+2029
    # characters inside JSON strings and can corrupt otherwise valid records.
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
def write_jsonl(path,rows,immutable=False):
    path=Path(path);payload="".join(json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n" for row in rows).encode()
    path.parent.mkdir(parents=True,exist_ok=True)
    if immutable and path.exists():assert path.read_bytes()==payload,"Frozen data changed: "+str(path)
    else:path.write_bytes(payload)
    return sha256_bytes(payload)

def to_helpy(instruction: str, reasoning: str, response: str)->str:
    return f"Instruction: {instruction}\n<reasoning>\n{reasoning}\n</reasoning>\n<response>\n{response}\n</response>"

def helpy_target(reasoning,response):return "<reasoning>"+reasoning.strip()+"</reasoning>\n<response>"+response.strip()+"</response>"
def parse_helpy(text):
    if any(text.count(tag)!=1 for tag in ["<reasoning>","</reasoning>","<response>","</response>"]):return None
    match=re.fullmatch(r"\s*<reasoning>(.+?)</reasoning>\s*<response>(.+?)</response>\s*",text,re.S)
    return {"reasoning":match.group(1).strip(),"response":match.group(2).strip()} if match else None

def number_mask(text):return re.sub(r"[0-9]+(?:[.,][0-9]+)*","<number>"," ".join(text.casefold().split()))

def grouped_split(rows,seed=42):
    from collections import defaultdict
    groups=defaultdict(list)
    reviewed_pairs=[(2483,6691),(1137,5002),(1314,5162),(4997,5419)]
    for row in rows:
        key=number_mask(row["instruction"])
        for pair in reviewed_pairs:
            if row["source_id"] in pair:key="previously-reviewed-pair-"+str(pair)
        groups[key].append(row)
    keys=sorted(groups);random.Random(seed).shuffle(keys);target=math.ceil(.2*len(rows))
    train=[];validation=[]
    for key in keys:
        group=groups[key]
        (validation if len(validation)+len(group)<=target else train).extend(group)
    assert len(validation)==target,"Whole-group80/20 allocation did not fit; inspect grouping rather than split a group."
    lookup={r["source_id"]:"train" for r in train};lookup.update({r["source_id"]:"validation" for r in validation})
    assert not {r["source_id"] for r in train}&{r["source_id"] for r in validation}
    assert not {number_mask(r["instruction"]) for r in train}&{number_mask(r["instruction"]) for r in validation}
    for group in groups.values():assert len({lookup[r["source_id"]] for r in group})==1
    return train,validation
