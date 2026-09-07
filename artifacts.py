from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .engine import SearchResult
from .models import EvolutionEvent, WeaknessCard


def write_weakness_cards(path: str | Path, cards: Iterable[WeaknessCard]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps([card.to_dict() for card in cards], ensure_ascii=False, indent=2), encoding="utf-8")
    return target


def write_search_result(directory: str | Path, result: SearchResult) -> Path:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "evolution_trace.jsonl").open("w", encoding="utf-8") as handle:
        for event in result.events:
            handle.write(json.dumps(_event_dict(event), ensure_ascii=False) + "\n")
    archive = {
        "best_program_id": result.best.program.id if result.best else None,
        "elites": [
            {
                "descriptor": elite.descriptor,
                "program": elite.program.to_dict(),
                "evaluation": {
                    "passed": elite.evaluation.passed,
                    "stage": elite.evaluation.stage,
                    "fitness": elite.evaluation.fitness,
                    "metrics": dict(elite.evaluation.metrics),
                    "reasons": elite.evaluation.reasons,
                },
            }
            for elite in result.elites
        ],
        "islands": [
            {"id": island.id, "population_size": len(island.population), "archive_coverage": island.archive.coverage}
            for island in result.islands
        ],
    }
    output = root / "qd_archive.json"
    output.write_text(json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def _event_dict(event: EvolutionEvent) -> dict[str, object]:
    return {
        "generation": event.generation,
        "island_id": event.island_id,
        "program_id": event.program_id,
        "parent_id": event.parent_id,
        "accepted": event.accepted,
        "stage": event.stage,
        "fitness": event.fitness,
        "descriptor": event.descriptor,
        "reasons": event.reasons,
    }
