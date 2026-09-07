"""Fixed verified problems, target-only concise completion experiment."""
import argparse
import asyncio
import copy
import json
import os
from pathlib import Path

import httpx

from .behavioral_difficulty import candidate_trace, classify_rollout, aggregate, protocol_identity
from .contracts import stable_hash
from .r62_anchored import read, atomic_json
from .r6_config import resolve_config
from .r6_services import services

PROMPT = r"""Solve the problem using one clear approach.
Show the necessary reasoning concisely.
Once the answer is established, state it in \boxed{} and stop.
Do not repeat the solution or verify it using multiple alternative methods.
FORMAT TIP: End with exactly one final line: Final answer: \boxed{your_answer}
For a fraction, use an exact reduced fraction, for example \boxed{2/7}.
Replace the example with your own answer. Do not write anything after the final line."""

CONTEXT_LENGTH = 16384
TOKEN_MARGIN = 32


def output_budget(prompt_tokens):
    if type(prompt_tokens) is not int or prompt_tokens <= 0:
        raise ValueError("Invalid prompt token count from target /tokenize")
    budget = CONTEXT_LENGTH - prompt_tokens - TOKEN_MARGIN
    if budget <= 0:
        raise ValueError("Prompt leaves no output budget within max-model-len")
    return budget


def configure(source):
    cfg=copy.deepcopy(source)
    profile=os.environ.get("R62_TARGET_PROFILE", "qwen")
    if profile not in {"qwen", "llama8b"}:
        raise ValueError("Unknown R62_TARGET_PROFILE")
    llama=profile == "llama8b"
    max_seqs=os.environ.get("TARGET_MAX_NUM_SEQS", "32" if llama else "default").strip().lower()
    max_seqs=None if max_seqs in {"", "default"} else int(max_seqs)
    if max_seqs is not None and max_seqs <= 0:
        raise ValueError("TARGET_MAX_NUM_SEQS must be positive or 'default'")
    cfg["target"].update(api_bases=["http://127.0.0.1:8005/v1","http://127.0.0.1:8006/v1"],
                         max_tokens=CONTEXT_LENGTH-TOKEN_MARGIN,max_model_len=CONTEXT_LENGTH,concurrency=32)
    cfg["managed_services"]={"enabled":True,"vllm_env":os.environ.get("VLLM_ENV","vllm-cu128"),
        "editor":{"enabled":False},"target":{
            "model_path":os.environ.get("TARGET_MODEL_DIR") or cfg["target"].get("checkpoint_path") or str(Path.home()/"models"),
            "gpu_groups":[[0,1],[2,3]],"max_model_len":16384,"max_num_seqs":max_seqs,"utilization":.95}}
    cfg["target"]["chat_template_kwargs"]={"enable_thinking":True}
    if llama:
        model_path=os.environ.get("TARGET_MODEL_DIR") or str(Path.home()/"new_models/Meta-Llama-3.1-8B-Instruct")
        # Never inherit the source Qwen checkpoint identity or thinking template.
        cfg["target"].update(model="llama-3.1-8b-instruct",checkpoint_path=model_path,
            checkpoint_fingerprint="auto",chat_template_kwargs={},enable_thinking=False,
            api_bases=[f"http://127.0.0.1:{8005+i}/v1" for i in range(4)])
        cfg["managed_services"]["target"].update(model_path=model_path,gpu_groups=[[i] for i in range(4)])
    return cfg


def load_candidates(source):
    reliable=read(source/"completed_reliability.json")
    old=read(source/"candidate_traces.json")
    accepted={r["slot_id"]:r for r in reliable["results"] if r["gold_pass"] and r["structure_pass"]}
    proposals={p["slot_id"]:p["proposal"] for p in reliable["proposals"]}
    if len(old)!=8 or len({c["slot_id"] for c in old})!=8:
        raise ValueError("This experiment freezes exactly eight distinct verified candidates")
    for c in old:
        pair=accepted[c["slot_id"]]["pair"]
        if pair["problem_id"]!=c["sample_id"] or pair["normalized_answer"]!=c["gold_answer"] or proposals[c["slot_id"]]["problem"]!=c["problem"]:
            raise ValueError("candidate/source identity mismatch")
    return old


async def run(source, output, *, candidates=None, instruction=PROMPT):
    old=load_candidates(source) if candidates is None else candidates
    original=read(source/"manifest.json")
    cfg=resolve_config(configure(original["live_config"]))
    sampling={**cfg["target"],"temperature":.7,"top_p":.9,"top_k":-1,
              "enable_thinking":cfg["target"]["chat_template_kwargs"].get("enable_thinking",False),
              "k":8,"seed":cfg.get("seed",42),"instruction":instruction}
    manifest={"version":"R62_FIXED_TARGET_DYNAMIC_V3","sampling":protocol_identity(sampling),
        "target_model":cfg["target"]["model"],"chat_template_kwargs":cfg["target"]["chat_template_kwargs"],
        "output_budget_policy":{"mode":"SERVER_TOKENIZE_REMAINING_CONTEXT","margin":TOKEN_MARGIN,
                                "max_model_len":CONTEXT_LENGTH},
        "source":str(source.resolve()),"source_hashes":{n:stable_hash(read(source/n)) for n in
            ("completed_reliability.json","candidate_traces.json","manifest.json")},
        "deployment":cfg["managed_services"],"batch_size":32,
        "code":stable_hash(Path(__file__).read_text(encoding="utf-8"))}
    work=output/stable_hash(manifest)
    atomic_json(work/"manifest.json",manifest)
    target=cfg["target"]
    jobs=[]
    for i,c in enumerate(old):
        for j in range(8):
            body={"model":target["model"],"messages":[{"role":"user","content":c["problem"]+"\n"+instruction}],
                "temperature":.7,"top_p":.9,"top_k":-1,"seed":cfg.get("seed",42)+997*j,
                "add_generation_prompt":True}
            if target["chat_template_kwargs"]:
                body["chat_template_kwargs"]=target["chat_template_kwargs"]
            url=target["api_bases"][(i*8+j)%len(target["api_bases"])]+"/chat/completions"
            path=work/"target_calls"/(stable_hash({"body":body,"url":url})+".json")
            jobs.append((c,body,url,path))
    needs_calls=any(not p.exists() for _,_,_,p in jobs)
    service_cfg=cfg if needs_calls else {**cfg,"managed_services":{"enabled":False}}
    async with services(service_cfg,"target",work/"service_logs"), httpx.AsyncClient(timeout=target.get("timeout_seconds",1000)) as http:
        headers={"Authorization":"Bearer "+os.environ.get(target.get("api_key_env","TARGET_API_KEY"),"dummy")}
        budgets={}
        # Count each distinct rendered prompt on each replica, including the thinking prefix.
        for c,body,url,path in jobs:
            if path.exists():
                continue
            token_body={k:body[k] for k in ("model","messages","add_generation_prompt","chat_template_kwargs") if k in body}
            token_url=url.rsplit("/v1/",1)[0]+"/tokenize"
            key=stable_hash({"url":token_url,"request":token_body})
            if key not in budgets:
                budget_path=work/"token_budgets"/(key+".json")
                if budget_path.exists():
                    count=read(budget_path)["prompt_tokens"]
                else:
                    response=await http.post(token_url,json=token_body,headers=headers)
                    response.raise_for_status()
                    count=response.json()["count"]
                budget=output_budget(count)
                atomic_json(budget_path,{"request":token_body,"url":token_url,"prompt_tokens":count,
                                        "max_tokens":budget,"margin":TOKEN_MARGIN})
                budgets[key]=budget
            body["max_tokens"]=budgets[key]
        async def sample(job):
            c,body,url,path=job
            if path.exists(): payload=read(path)["response"]
            else:
                response=await http.post(url,json=body,headers=headers)
                response.raise_for_status()
                payload=response.json()
                atomic_json(path,{"request":body,"response":payload})
            return classify_rollout(payload,c["answer_type"],c["gold_answer"])
        records=[]
        # Two batches of 32, spread evenly across the configured replicas.
        for start in range(0,len(jobs),32):
            records.extend(await asyncio.gather(*(sample(j) for j in jobs[start:start+32])))
            print(f"Target retest: {len(records)}/{len(jobs)}",flush=True)
    traces=[candidate_trace(records[i*8:i*8+8],gold=c["gold_answer"],gold_valid=True,structure_valid=True)
            for i,c in enumerate(old)]
    atomic_json(work/"candidate_traces.json",[{**{k:c[k] for k in ("slot_id","sample_id","problem","gold_answer","answer_type")},**t}
                for c,t in zip(old,traces)])
    atomic_json(work/"completed_target_records.json",records)
    before=aggregate(old,8) if candidates is None else None
    after=aggregate(traces,len(old))
    # No movement reward: original parents were measured under a different prompt/deployment.
    result={"evaluation_status":"COMPLETE","mode":"FIXED_TARGET_RETEST","new_editor_calls":0,"new_gold_calls":0,
        "target_model":target["model"],"checkpoint_fingerprint":target.get("checkpoint_fingerprint"),
        "before_reference":"SOURCE_MEASUREMENT_NOT_NECESSARILY_SAME_MODEL_OR_PROTOCOL",
        "before":before,"after":after,"work_dir":str(work.resolve()),
        "parent_child_movement":"NOT_COMPARABLE_UNTIL_PARENTS_REMEASURED",
        "score":None,"formal_claims_allowed":False}
    if after["mean_completion_rate_assessed"]<.6 or after["resolved_count"]<4:
        result["diagnostic_feedback"]="COMPLETION_UNSTABLE: do not infer a hardness direction from the resolved subset"
    atomic_json(work/"result.json",result)
    atomic_json(output/"result.json",result)
    return result


def main():
    import signal
    from .r6_services import terminate_owned
    def stop(signum,frame):
        terminate_owned();raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,default=root/"artifacts/r62_pro_editor")
    p.add_argument("--output",type=Path,default=root/"artifacts/r62_target_concise_tp2")
    a=p.parse_args()
    source=a.source
    if not (source/"completed_reliability.json").exists():
        result=read(source/"pro_editor_result.json")
        source=source/"evaluations/measurements"/result["baseline_trace"]["measurement_protocol_hash"]/result["baseline_program"]
    result=asyncio.run(run(source,a.output))
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
