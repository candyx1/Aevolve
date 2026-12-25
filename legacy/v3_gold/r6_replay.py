"""Replay frozen R4 target completions under R6, without API/GPU calls."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .behavioral_difficulty import (aggregate, archive_result, candidate_trace, classify_rollout,
                                   protocol_identity, stage_result)
from .contracts import stable_hash
from .r5_smoke import raw_rollouts
from .utility import atomic_json, select_candidates
from ..regenerate_schema import GeneratorProgram


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run(parent: Path, report_path: Path, seeds: Path, output: Path):
    parent_result = read(parent / "final_result.json")
    source_manifest = read(parent / "utility_manifest.json")
    report = read(report_path)
    if stable_hash(report) != source_manifest["source_report_hash"]:
        raise ValueError("R4 source report hash mismatch")
    selected, _ = select_candidates(report)
    candidates = parent_result["results"]
    if {r["sample_id"] for r in candidates} != {r["sample_id"] for r in selected}:
        raise ValueError("candidate set mismatch")
    by_id = {r["sample_id"]: r for r in selected}
    for row in candidates:
        if any(row[k] != by_id[row["sample_id"]][k] for k in by_id[row["sample_id"]]):
            raise ValueError("candidate identity/gold mismatch")
    raw = raw_rollouts(parent, candidates)
    sampling = read(parent / "kbu_results.json")["sampling_config"]
    manifest = {"protocol": protocol_identity(sampling), "source_manifest_hash": stable_hash(source_manifest),
                "source_report_hash": stable_hash(report), "raw_rollouts_hash": stable_hash(raw),
                "mode": "OFFLINE_R4_REPLAY", "selection_policy": source_manifest["selection_policy"]}
    fingerprint = stable_hash(manifest)
    output.mkdir(parents=True, exist_ok=True)
    traces, programs = [], []
    for c in candidates:
        trace = candidate_trace([classify_rollout(p, c["answer_type"], c["gold_answer"]) for p in raw[c["sample_id"]]],
                                gold=c["gold_answer"], gold_valid=True, structure_valid=c["direction_matched"])
        traces.append({**trace, "sample_id": c["sample_id"], "slot_id": c["slot_id"],
                       "requested_hypothesis": c["requested_hypothesis"], "observed_dependency": c["observed_dependency"],
                       "direction_matched": c["direction_matched"], "observed_dual_skill_support": True})
    attempted_total = 0
    for source in report["programs"]:
        hypothesis = source["hypothesis"]
        program = GeneratorProgram.model_validate_json((seeds / f"{hypothesis}.json").read_text(encoding="utf-8"))
        attempted = program.output.attempted_candidates
        if len(source["results"]) != attempted:
            raise ValueError("source slot count mismatch")
        attempted_total += attempted
        summary = aggregate([t for t in traces if t["requested_hypothesis"] == hypothesis], attempted)
        reliability = {"evaluation_status": "COMPLETE", "structure_yield": sum(
            r["terminal_status"] == "STRUCTURE_PASS" for r in source["results"]) / attempted}
        result = stage_result("DIFFICULTY_POSITIONING", summary, reliability)
        result.update({"hypothesis": hypothesis, "scope": "FROZEN_R4_REPLAY_NOT_NEW_GENERATION"})
        archive_result(output, program.fingerprint, fingerprint, result)
        programs.append(result)
    if attempted_total != source_manifest["original_attempted_slots"]:
        raise ValueError("attempted denominator mismatch")
    result = {"evaluation_status": "COMPLETE", "mode": manifest["mode"], "protocol_hash": fingerprint,
              "new_target_calls": 0, "new_teacher_calls": 0, "new_gradient_calls": 0,
              "summary": aggregate(traces, attempted_total), "candidate_traces": traces, "programs": programs,
              "note": "Observed dual-skill support retained. Requested-direction failures are not formal KBU eligible."}
    atomic_json(output / "r6_manifest.json", manifest)
    atomic_json(output / "final_result.json", result)
    lines = ["# R6 行为难度重评", "", "复用旧模型回复；没有重新生成、盲解或计算梯度。", "",
             "宽松范围：0.125 ≤ p_solved ≤ 0.875；至少 6/8 次完成且可判分。", "",
             "| 原生成方向 | 评估题数 / 生成槽位 | TOO_EASY | 完成不足 | 中等难度命中率 | 允许进入 Utility |",
             "| --- | ---: | ---: | ---: | ---: | --- |"]
    for p in programs:
        s = p["difficulty"]
        lines.append(f'| {p["hypothesis"]} | {s["assessed_count"]}/{s["attempted_count"]} | {s["region_counts"].get("TOO_EASY",0)} | {s["region_counts"].get("COMPLETION_UNRESOLVED",0)} | {s["moderate_difficulty_yield"]:.3f} | {p["next_phase_allowed"]} |')
    lines += ["", "这些结果反映旧题在旧采样预算下的表现。不能据此宣称新生成策略有效，也不能把截断解释为数学错误。",
              "", "B_TO_A/JOINT 的实际 A_TO_B 轨迹支持保留为探索信息，不覆盖原生成方向失败。",
              "", "程序反馈使用全部生成槽位作分母；通过审核题目的条件分布不能替代生成端命中率。"]
    (output / "R6_REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--parent", type=Path, default=root / "artifacts/v3_r4_kbu_gradient_dual_vllm_seed42")
    parser.add_argument("--report", type=Path, default=root / "artifacts/v3_r4_structure_recheck/replay_report.json")
    parser.add_argument("--seeds", type=Path, default=root / "artifacts/regenerate_anchorpool_v3_reliability_r2_seed42/lineages/COMB_ENUM+PROBABILITY/seeds")
    parser.add_argument("--output", type=Path, default=root / "artifacts/v3_r6_behavioral_difficulty_seed42")
    parser.add_argument("--resume", action="store_true", help="Replay is deterministic; matching reports are safely overwritten")
    args = parser.parse_args()
    result = run(args.parent, args.report, args.seeds, args.output)
    print(json.dumps({k: result[k] for k in ("evaluation_status", "mode", "new_target_calls", "summary")}, indent=2))


if __name__ == "__main__":
    main()
