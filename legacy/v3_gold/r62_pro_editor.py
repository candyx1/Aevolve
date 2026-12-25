"""Eight fixed slots with a remote Pro editor; optimizer is never invoked."""
import argparse
import copy
import os
from pathlib import Path
from types import SimpleNamespace
import asyncio

from .r62_anchored import read, atomic_json
from .contracts import stable_hash


def prepare(cfg, *, thinking=True, effort="high", max_tokens=32768):
    cfg = copy.deepcopy(cfg)
    cfg["editor"] = {"api_base":"https://api.deepseek.com/v1","model":"deepseek-v4-pro",
        "api_key_env":"DEEPSEEK_API_KEY", "provider":"deepseek", "thinking":thinking,
        "reasoning_effort":effort, "max_tokens":max_tokens, "concurrency":2,
        "timeout_seconds":1000., "temperature":0., "provider_epoch":"R62_PRO_EDITOR_V1"}
    if "managed_services" not in cfg:
        cfg["managed_services"] = {"enabled":True,"vllm_env":os.environ.get("VLLM_ENV","vllm-cu128"),
            "target":{"model_path":cfg["target"].get("checkpoint_path") or os.environ.get("TARGET_MODEL_DIR",str(Path.home()/"models")),
                "gpu_groups":[[i] for i in range(len(cfg["target"]["api_bases"]))],
                "max_model_len":cfg["target"]["max_model_len"],"max_num_seqs":32,"utilization":.95}}
    cfg["managed_services"]["editor"] = {"enabled":False}
    return cfg


def main():
    import sys
    import signal
    from .r6_services import terminate_owned
    from .r62_cli import run
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"openevolve"))
    def stop(signum,frame):
        terminate_owned()
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=root/"r6_live.json")
    parser.add_argument("--source",type=Path,default=root/"artifacts/r62_anchored")
    parser.add_argument("--output",type=Path,default=root/"artifacts/r62_pro_editor")
    parser.add_argument("--thinking",choices=("enabled","disabled"),default="enabled")
    parser.add_argument("--effort",choices=("low","high","max"),default="high")
    parser.add_argument("--max-tokens",type=int,default=32768)
    parser.add_argument("--audit",action="store_true")
    args=parser.parse_args()
    if not 1 <= args.max_tokens <= 384000:
        parser.error("invalid editor token budget")
    if not args.audit and not os.environ.get("DEEPSEEK_API_KEY"):
        parser.error("Set DEEPSEEK_API_KEY on the remote host")
    from ..regenerate_schema import GeneratorProgram
    program=GeneratorProgram.model_validate_json((args.source/"seed_program.json").read_text(encoding="utf-8"))
    if program.output.attempted_candidates != 8:
        parser.error("this editor comparison freezes exactly 8 slots")
    cfg=prepare(read(args.config),thinking=args.thinking=="enabled",effort=args.effort,max_tokens=args.max_tokens)
    path=args.output/"configs"/(stable_hash(cfg)+".json")
    atomic_json(path,cfg)
    opts=SimpleNamespace(output=args.output,config=path,pool=args.source/"parent_pool/pool.json",
        program=args.source/"seed_program.json",variant="full",stage="audit" if args.audit else "run")
    try:
        result=asyncio.run(run(opts))
    except Exception as exc:
        result={"evaluation_status":"INFRA_FAILED","score":None,"reason":str(exc)}
    atomic_json(args.output/"pro_editor_result.json",result)
    import json
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result["evaluation_status"] != "COMPLETE":
        raise SystemExit(2)


if __name__ == "__main__": main()
