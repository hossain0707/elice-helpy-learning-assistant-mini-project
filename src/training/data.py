"""Pinned public-source acquisition and proportionate GSM8K cleaning/audit."""
import urllib.request,json,re,ast,math
from fractions import Fraction
from collections import Counter
from .common import sha256_bytes,write_json,write_jsonl,grouped_split

def fetch_verified(url,path,digest):
    if path.exists():payload=path.read_bytes()
    else:
        payload=urllib.request.urlopen(url,timeout=60).read()
        assert sha256_bytes(payload)==digest,"Source hash mismatch: "+url
        path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
    assert sha256_bytes(payload)==digest,"Cached source changed: "+str(path)
    return payload

def collect_sources(root,config):
    revision=config["gsm8k_revision"];folder=root/"data/raw/gsm8k"
    raw=fetch_verified(f"https://raw.githubusercontent.com/openai/grade-school-math/{revision}/grade_school_math/data/train.jsonl",folder/"train.jsonl",config["gsm8k_sha256"])
    fetch_verified(f"https://raw.githubusercontent.com/openai/grade-school-math/{revision}/LICENSE",folder/"LICENSE",config["gsm8k_license_sha256"])
    records=[json.loads(line) for line in raw.decode().splitlines() if line.strip()];assert len(records)==7473
    audit={}
    for name,digest in config["custom_file_sha256"].items():
        payload=fetch_verified(f"https://huggingface.co/{config['model_id']}/resolve/{config['model_revision']}/{name}",root/"models/base/source_audit"/name,digest)
        audit[name]={"sha256":sha256_bytes(payload),"bytes":len(payload)}
    provenance={"dataset":"GSM8K main; original repository train split only","revision":revision,"records":len(records),"license":"MIT","raw_sha256":config["gsm8k_sha256"],"official_test_downloaded":False,"model_revision":config["model_revision"],"custom_files":audit,"model_license":config["model_license"],"assessment_license_alignment":config["assessment_license_alignment"],"custom_code_review":"Pinned hashes and prior static import/forward review; not a security certification or runtime compatibility result"}
    write_json(root/"data/raw/gsm8k/provenance.json",provenance)
    print("LFM3_SOURCE_PROVENANCE",json.dumps(provenance,indent=2))
    for sid in [0,204,1073,5239]:print("RAW_INSPECTION",json.dumps({"source_id":sid,**records[sid]},ensure_ascii=False))
    return records

def arithmetic_value(expression):
    expression=expression.replace(",","")
    if len(expression)>200:raise ValueError("Expression too long")
    tree=ast.parse(expression,mode="eval")
    if len(list(ast.walk(tree)))>100:raise ValueError("Expression too complex")
    def visit(node):
        if isinstance(node,ast.Expression):return visit(node.body)
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):return Fraction(str(node.value))
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.USub,ast.UAdd)):return (-1 if isinstance(node.op,ast.USub) else 1)*visit(node.operand)
        if isinstance(node,ast.BinOp):
            a,b=visit(node.left),visit(node.right)
            if isinstance(node.op,ast.Add):v=a+b
            elif isinstance(node.op,ast.Sub):v=a-b
            elif isinstance(node.op,ast.Mult):v=a*b
            elif isinstance(node.op,ast.Div):v=a/b
            elif isinstance(node.op,ast.Pow) and b.denominator==1 and abs(b)<=10:v=a**int(b)
            else:raise ValueError("Unsupported arithmetic")
            if abs(v)>10**12:raise ValueError("Out of audit bounds")
            return v
        raise ValueError("Unsupported arithmetic")
    return visit(tree)

def prepare_clean_data(records,root,seed=42):
    counts=Counter();clean=[];quarantine=[];seen=set();unsupported=[];mismatches=[]
    exclusions={1073:"Previously reviewed source explanation inconsistency; decision imported as labeled prior assessment evidence",5239:"Previously reviewed peanut endpoint ambiguity; decision imported as labeled prior assessment evidence"}
    for sid,source in enumerate(records):
        question=source["question"].strip();answer=source["answer"].strip()
        if sid in exclusions:
            quarantine.append({"source_id":sid,"reason":exclusions[sid],**source});counts["reviewed_quality_exclusions"]+=1;continue
        if not question or answer.count("####")!=1:quarantine.append({"source_id":sid,"reason":"invalid_source",**source});counts["invalid_source"]+=1;continue
        reasoning,response=[s.strip() for s in answer.split("####")]
        for annotation in re.findall(r"<<([^<>]+)>>",reasoning):
            try:
                expression,expected=annotation.rsplit("=",1);actual=arithmetic_value(expression);expected=Fraction(expected.replace(",",""))
                if not math.isclose(float(actual),float(expected),rel_tol=1e-4,abs_tol=1e-4):mismatches.append({"source_id":sid,"annotation":annotation,"actual":str(actual)})
                else:counts["calculator_annotations_verified"]+=1
            except (ValueError,SyntaxError,ZeroDivisionError,OverflowError):unsupported.append({"source_id":sid,"annotation":annotation})
        cleaned=re.sub(r"<<[^<>]*>>","",reasoning).strip()
        if not cleaned or not response or "<<" in cleaned or ">>" in cleaned or any(t in cleaned+response for t in ["<reasoning>","</reasoning>","<response>","</response>"]):quarantine.append({"source_id":sid,"reason":"invalid_target",**source});counts["invalid_target"]+=1;continue
        key=" ".join(question.casefold().split())
        if key in seen:quarantine.append({"source_id":sid,"reason":"exact_duplicate",**source});counts["exact_duplicate"]+=1;continue
        seen.add(key);counts["annotation_records_cleaned"]+=int(cleaned!=reasoning)
        clean.append({"source_id":sid,"instruction":question,"reasoning":cleaned,"response":response})
    assert len(clean)>=1000
    train,validation=grouped_split(clean,seed)
    report={"source":len(records),"retained_before_tokenizer":len(clean),"seed":seed,"provisional_split":{"train":len(train),"validation":len(validation)},"counts":dict(counts),"arithmetic_mismatches":mismatches,"unsupported_annotations":unsupported,"limitations":["Verified annotations do not prove full explanations or question assumptions","Exact/number-masked and four reviewed-pair groups do not eliminate all semantic overlap","Known quality exclusions are prior-reference decisions, not newly discovered by this run","Final split is recomputed after whole-record token-length filtering"]}
    write_jsonl(root/"data/processed/gsm8k/clean_records.jsonl",clean)
    write_json(root/"data/processed/gsm8k/quality_report.json",report);write_json(root/"data/processed/gsm8k/quarantine.json",quarantine)
    print("LFM3_CLEANING_REPORT",json.dumps(report,indent=2))
    if mismatches:raise RuntimeError("Arithmetic mismatches require review before dataset freeze; see quality_report.json. Unsupported annotations are separately reported,not automatically excluded.")
    return clean,report
