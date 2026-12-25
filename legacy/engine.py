from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Iterable, Protocol, Sequence

from .archive import Elite, MapElitesArchive
from .evaluation import CascadeEvaluator
from .models import DataEvolutionProgram, EvaluationResult, EvolutionEvent
from .mutation import LocalMutationOperator, ProgramPatch
from .novelty import NoveltyFilter


class PatchProposer(Protocol):
    def __call__(
        self,
        parent: DataEvolutionProgram,
        inspirations: Sequence[DataEvolutionProgram],
        feedback: EvaluationResult | None,
    ) -> Iterable[ProgramPatch]: ...


@dataclass(frozen=True, slots=True)
class SearchConfig:
    generations: int = 20
    islands: int = 4
    migration_interval: int = 5
    migrants_per_island: int = 1
    seed: int = 0


@dataclass(slots=True)
class IslandState:
    id: int
    archive: MapElitesArchive = field(default_factory=MapElitesArchive)
    population: list[DataEvolutionProgram] = field(default_factory=list)
    evaluations: dict[str, EvaluationResult] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SearchResult:
    islands: tuple[IslandState, ...]
    events: tuple[EvolutionEvent, ...]

    @property
    def elites(self) -> tuple[Elite, ...]:
        combined = MapElitesArchive()
        for island in self.islands:
            combined.merge(island.archive.elites())
        return combined.elites()

    @property
    def best(self) -> Elite | None:
        return max(self.elites, key=lambda elite: elite.evaluation.fitness, default=None)


class EvolutionEngine:
    def __init__(
        self,
        *,
        evaluator: CascadeEvaluator,
        mutator: LocalMutationOperator,
        proposer: PatchProposer | None = None,
        novelty: NoveltyFilter | None = None,
        config: SearchConfig = SearchConfig(),
    ) -> None:
        if config.islands < 1:
            raise ValueError("at least one island is required")
        self.evaluator = evaluator
        self.mutator = mutator
        self.proposer = proposer
        self.novelty = novelty or NoveltyFilter()
        self.config = config
        self._rng = random.Random(config.seed)

    def run(self, seeds: Iterable[DataEvolutionProgram]) -> SearchResult:
        islands = tuple(IslandState(index) for index in range(self.config.islands))
        events: list[EvolutionEvent] = []
        for index, program in enumerate(seeds):
            island = islands[index % len(islands)]
            if self.novelty.add(program).novel:
                self._evaluate_and_record(island, program, events)
        if not any(island.population for island in islands):
            raise ValueError("no valid seed programs were supplied")

        for generation in range(1, self.config.generations + 1):
            for island in islands:
                if not island.population:
                    continue
                parent = self._select_parent(island)
                inspirations = self._inspirations(island, parent)
                patches = list(self._propose(parent, inspirations, island.evaluations.get(parent.id)))
                try:
                    mutation = self.mutator.apply(parent, patches)
                except ValueError as exc:
                    events.append(
                        EvolutionEvent(generation, island.id, parent.id, parent.parent_id, False, "mutation", float("-inf"), island.archive.descriptor(parent), (str(exc),))
                    )
                    continue
                child = mutation.child
                novelty = self.novelty.add(child)
                if not novelty.novel:
                    events.append(
                        EvolutionEvent(generation, island.id, child.id, parent.id, False, "novelty", float("-inf"), island.archive.descriptor(child), (f"duplicate_of:{novelty.nearest_id}",))
                    )
                    continue
                self._evaluate_and_record(island, child, events)
            if self.config.migration_interval > 0 and generation % self.config.migration_interval == 0:
                self._migrate(islands)
        return SearchResult(islands, tuple(events))

    def _propose(
        self,
        parent: DataEvolutionProgram,
        inspirations: Sequence[DataEvolutionProgram],
        feedback: EvaluationResult | None,
    ) -> Iterable[ProgramPatch]:
        if self.proposer is not None:
            return self.proposer(parent, inspirations, feedback)
        neighborhood = self.mutator.neighborhood(parent)
        return self._rng.choice(neighborhood)

    def _select_parent(self, island: IslandState) -> DataEvolutionProgram:
        elites = island.archive.elites()
        if elites and self._rng.random() < 0.8:
            return self._rng.choice(elites).program
        return self._rng.choice(island.population)

    def _inspirations(self, island: IslandState, parent: DataEvolutionProgram) -> tuple[DataEvolutionProgram, ...]:
        choices = [elite.program for elite in island.archive.elites() if elite.program.id != parent.id]
        self._rng.shuffle(choices)
        return tuple(choices[:2])

    def _evaluate_and_record(
        self,
        island: IslandState,
        program: DataEvolutionProgram,
        events: list[EvolutionEvent],
    ) -> None:
        try:
            evaluation = self.evaluator.evaluate(program)
        except Exception as exc:
            evaluation = EvaluationResult(program.id, False, "evaluator", float("-inf"), {}, (f"evaluator_error:{type(exc).__name__}",))
        island.population.append(program)
        island.evaluations[program.id] = evaluation
        update = island.archive.add(program, evaluation)
        events.append(
            EvolutionEvent(
                program.generation,
                island.id,
                program.id,
                program.parent_id,
                update.accepted,
                evaluation.stage,
                evaluation.fitness,
                update.descriptor,
                evaluation.reasons,
            )
        )

    def _migrate(self, islands: Sequence[IslandState]) -> None:
        if len(islands) < 2:
            return
        migrants = [
            list(sorted(island.archive.elites(), key=lambda elite: elite.evaluation.fitness, reverse=True))[
                : self.config.migrants_per_island
            ]
            for island in islands
        ]
        for index, source in enumerate(migrants):
            target = islands[(index + 1) % len(islands)]
            for elite in source:
                if elite.program.id not in target.evaluations:
                    target.population.append(elite.program)
                    target.evaluations[elite.program.id] = elite.evaluation
                    target.archive.add(elite.program, elite.evaluation)
