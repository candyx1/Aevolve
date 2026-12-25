"""Exactly one typed patch; at most one repair; raw API evidence retained."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from ..regenerate_schema import GeneratorProgram, validate_program_mutation
from ..regenerate_v3_runtime import _program_hypothesis
from .contracts import stable_hash
from .r61_trace import POLICY, failure
from .utility import atomic_json
from .r61_generation import ACTIVE_FIELDS, validate_effect

SYSTEM = """You are a program mutation optimizer, not a mathematics solver or problem generator.
Modify exactly one mutable block using the evaluation trace. Return exactly one ProgramPatch JSON object.
Copy old_value exactly from the actual parent. Preserve output budgets and weakness definitions. A_TO_B, B_TO_A and JOINT are all allowed; dependency direction is descriptive, not frozen. Keep one COMPOSE using one of these three supported labels; do not invent A_TO_B_TO_C.
Choose the smallest useful structural change; do not maximize raw hardness or change evaluator thresholds.
If locality and difficulty feedback are both present, address them together rather than ignoring difficulty
until locality is perfect. Explain how the mutation changes necessary reasoning. Flipping a direction label
alone is not evidence of increased challenge or repaired locality; all directions remain allowed.
Do not use large constants, irrelevant constraints, repetitive arithmetic, verbose/obscure wording or unrelated subquestions.
Only synthesis.constructors, representation.mode and reasoning.depth_band are active.
Keep reasoning.max_new_macro_dependencies unchanged. Anchor selection is frozen;
anchor, novelty and answer_space are not mutable in this runtime.
Do not write analysis, Markdown, examples, or a full program. Follow the supplied JSON schema."""
SYSTEM += """ When recent_programs is supplied, do not cycle back to an earlier program without measured evidence.
A return requires return_evidence naming the earlier round and a metric on which it strictly beat the current round.
Generic claims that reversing a direction makes problems easier are not evidence. Otherwise choose a new program.
PREFERRED slots are protected by the runtime; focus the global mutation on remaining slots."""


class ReturnEvidence(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    round: int
    metric: Literal['qualified_moderate_yield','preferred_yield','signed_movement']
    rationale: str = Field(min_length=10,max_length=300)


class ProgramPatch(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    block: Literal["synthesis","reasoning","representation"]
    old_value: dict[str, Any]
    new_value: dict[str, Any]
    reason: str = Field(min_length=5, max_length=300)
    return_evidence: ReturnEvidence | None = None


def check_cycle(child, patch, trace):
    history=trace.get('recent_programs',[])
    matches=[r for r in history if r['program']==child.fingerprint]
    if not matches:return {'status':'NEW_PROGRAM'}
    evidence=patch.return_evidence
    if evidence is None:raise ValueError('PROGRAM_CYCLE_REQUIRES_MEASURED_EVIDENCE')
    cited=next((r for r in matches if r['round']==evidence.round),None)
    current=history[-1]
    if cited is None or cited['metrics'][evidence.metric]<=current['metrics'][evidence.metric]:
        raise ValueError('PROGRAM_CYCLE_EVIDENCE_NOT_SUPPORTED')
    return {'status':'EVIDENCE_SUPPORTED_RETURN','round':evidence.round,'metric':evidence.metric,
            'previous':cited['metrics'][evidence.metric],'current':current['metrics'][evidence.metric],
            'note':'Observed comparison supports a revisit, not causal proof of superiority.'}


def unique_object(pairs):
    row = {}
    for key,value in pairs:
        if key in row:
            raise ValueError("DUPLICATE_JSON_KEY")
        row[key] = value
    return row


def parse_patch(content):
    # Entire response only: no fenced-block extraction and no full-program recovery.
    row = json.loads(content, object_pairs_hook=unique_object)
    return ProgramPatch.model_validate(row)


def apply_patch(parent, patch):
    row = parent.model_dump(mode="json")
    if stable_hash(patch.old_value) != stable_hash(row[patch.block]):
        raise ValueError("OLD_VALUE_MISMATCH")
    if stable_hash(patch.new_value) == stable_hash(patch.old_value):
        raise ValueError("NO_OP_MUTATION")
    row[patch.block] = patch.new_value
    child = GeneratorProgram.model_validate_json(json.dumps(row))
    if validate_program_mutation(parent,child) != patch.block:
        raise ValueError("MULTI_BLOCK_MUTATION")
    _program_hypothesis(child)  # Validate the supported label, not agreement with parent.
    validate_effect(parent, child)
    return child


def repair_prompt(parent, error, previous, block=None):
    row = parent.model_dump(mode="json")
    return ("PATCH ERROR:\n"+str(error)+"\nCURRENT PARENT PROGRAM:\n"+json.dumps(row,ensure_ascii=False)+
        "\nACTUAL CURRENT BLOCK:\n"+json.dumps(row[block] if block else row,ensure_ascii=False)+
        "\nPREVIOUS RESPONSE:\n"+previous+"\nReturn one corrected ProgramPatch JSON only. " +
        (f"Do not change the chosen block: {block}. " if block else "Choose one allowed mutable block. ")+
        "Copy old_value exactly from the actual parent, not an example. This is the only repair attempt.")


def user_prompt(parent, trace):
    return "CURRENT STAGE: "+str(trace.get("feedback_code", "DIFFICULTY_POSITIONING"))+"\nCURRENT PARENT PROGRAM:\n"+parent.model_dump_json(indent=2)+\
        "\nEVALUATION TRACE:\n"+json.dumps(trace,ensure_ascii=False)+\
        "\nALLOWED MUTABLE FIELDS:\n"+json.dumps({k:sorted(v) for k,v in ACTIVE_FIELDS.items()})+\
        "\nPROGRAM SCHEMA:\n"+json.dumps(GeneratorProgram.model_json_schema())+\
        "\nPATCH SCHEMA:\n"+json.dumps(ProgramPatch.model_json_schema())


async def optimize(parent, trace, cfg, output: Path, *, http=None):
    output.mkdir(parents=True,exist_ok=True)
    protocol = {"version":"R6_1_OPTIMIZER_V1","system":SYSTEM,"patch_schema":ProgramPatch.model_json_schema(),
                "program_schema":GeneratorProgram.model_json_schema(),
                "mutation_guard_source":stable_hash((Path(__file__).parents[1]/"regenerate_schema.py").read_text(encoding="utf-8")),
                "policy":POLICY,"parent":parent.fingerprint,"trace":trace,
                "config":{k:v for k,v in cfg.items() if k != "api_key"},
                "source":stable_hash(Path(__file__).read_text(encoding="utf-8"))}
    protocol["generation_sources"] = {p.name:stable_hash(p.read_text(encoding="utf-8")) for p in
        (Path(__file__).with_name("r61_generation.py"), Path(__file__).parents[1]/"regenerate_v3_runtime.py")}
    fingerprint = stable_hash(protocol)
    run = output / fingerprint
    run.mkdir(exist_ok=True)
    atomic_json(run/"manifest.json",protocol)
    if (run/"result.json").exists():
        saved = json.loads((run/"result.json").read_text(encoding="utf-8"))
        if saved["evaluation_status"] in {"COMPLETE","MUTATION_FAILED"}: return saved
    messages = [{"role":"system","content":SYSTEM},{"role":"user","content":user_prompt(parent,trace)}]
    locked_block = None
    own = http is None
    if own: http = httpx.AsyncClient(timeout=cfg.get("timeout_seconds",180))
    try:
        for attempt in range(2):
            body = {"model":cfg["model"],"messages":messages,"max_tokens":cfg.get("max_tokens",2048),
                    "temperature":0.,"thinking":{"type":"disabled"},"stream":False,
                    "response_format":{"type":"json_object"}}
            if cfg.get("structured_output") == "json_schema":
                body["response_format"] = {"type":"json_schema","json_schema":{
                    "name":"ProgramPatch","strict":True,"schema":ProgramPatch.model_json_schema()}}
            request_hash = stable_hash(body)
            cache = run/f"attempt_{attempt}.json"
            if cache.exists():
                entry = json.loads(cache.read_text(encoding="utf-8"))
                if entry["request_hash"] != request_hash: raise ValueError("OPTIMIZER_CACHE_MISMATCH")
                payload = entry["response"]
            else:
                response = await http.post(cfg["api_base"].rstrip("/")+"/chat/completions",json=body,
                    headers={"Authorization":"Bearer "+os.environ.get(cfg.get("api_key_env","DEEPSEEK_API_KEY"),"")})
                if response.is_error:
                    atomic_json(run/f"http_error_{attempt}.json",{"request":body,"status_code":response.status_code,
                                "response_text":response.text})
                response.raise_for_status()
                payload = response.json()
                atomic_json(cache,{"request_hash":request_hash,"request":body,"response":payload})
            content, patch = "", None
            try:
                choices = payload["choices"]
                if len(choices) != 1: raise ValueError("EXPECTED_ONE_CHOICE")
                choice = choices[0]
                content = choice["message"].get("content") or ""
                if choice.get("finish_reason") != "stop": raise ValueError("OUTPUT_INCOMPLETE:"+str(choice.get("finish_reason")))
                patch = parse_patch(content)
                if locked_block and patch.block != locked_block: raise ValueError("REPAIR_CHANGED_BLOCK")
                locked_block = patch.block
                child = apply_patch(parent,patch)
                cycle=check_cycle(child,patch,trace)
                result = {"evaluation_status":"COMPLETE","patch_status":"PATCH_VALID","child_status":"CHILD_VALID",
                          "score":None,"child":child.model_dump(mode="json"),"patch":patch.model_dump(mode="json"),
                          "optimizer_protocol_hash":fingerprint,"attempts":attempt+1}
                result["generation_effect"] = validate_effect(parent, child)
                result['cycle_check']=cycle
                atomic_json(run/"result.json",result)
                return result
            except (ValueError,KeyError,TypeError,IndexError) as exc:
                if str(exc).startswith('PROGRAM_CYCLE_'):locked_block=None
                atomic_json(run/f"validation_{attempt}.json",{"error":str(exc),"chosen_block":locked_block})
                if attempt == 1:
                    result = {**failure("MUTATION_FAILED",exc),"optimizer_protocol_hash":fingerprint,"attempts":2}
                    atomic_json(run/"result.json",result)
                    return result
                messages = [messages[0],messages[1],{"role":"user","content":repair_prompt(parent,exc,content,locked_block)}]
    except (httpx.HTTPError,ValueError,OSError) as exc:
        result = {**failure("INFRA_FAILED",exc),"optimizer_protocol_hash":fingerprint}
        atomic_json(run/"result.json",result)
        return result
    finally:
        if own: await http.aclose()
