"""Mission-relevant shortest paths for offline certification and training labels."""

from dataclasses import dataclass

from .core import Action as A
from .core import Ineligible


@dataclass(frozen=True)
class Route:
    actions: tuple[int, ...]
    first: frozenset[int]


def _front(state):
    x, y, direction, _ = state
    dx, dy = ((1, 0), (0, 1), (-1, 0), (0, -1))[direction]
    return x + dx, y + dy


def _solve(ep, face=None) -> Route:
    """BFS with an inventory bit. Only the mission object may be relocated."""
    env = ep.native
    task = ep.layout.task
    carrying = env.carrying
    if carrying is not None and carrying is not env.target:
        raise Ineligible("The teacher cannot navigate with a distractor in hand")
    origin = (*map(int, env.agent_pos), int(env.agent_dir), carrying is env.target)
    anchor = tuple(env.target.cur_pos)
    fixed = tuple(env.fixed.cur_pos) if env.fixed is not None else None

    def free(pos, held):
        cell = env.grid.get(*pos)
        return cell is None or (held and pos == anchor) or cell.can_overlap()

    def transitions(state):
        x, y, heading, held = state
        front = _front(state)
        yield A.LEFT, (x, y, (heading - 1) % 4, held)
        yield A.RIGHT, (x, y, (heading + 1) % 4, held)
        if free(front, held):
            yield A.FORWARD, (*front, heading, held)
        if face is not None:
            return
        if task != "goto" and not held and front == anchor:
            yield A.PICKUP, (x, y, heading, True)
        if task == "open" and held and front == fixed:
            yield A.TOGGLE, state
        if (
            task == "putnext"
            and held
            and free(front, held)
            and sum(abs(u - v) for u, v in zip(front, fixed)) == 1
        ):
            yield A.DROP, state

    def goal(state, action):
        if face is not None:
            return _front(state) == face
        if task == "goto":
            return _front(state) == anchor
        if task == "pick_up_seq_go_to":
            return state[3] and _front(state) == fixed
        return action == {"open": A.TOGGLE, "pickup": A.PICKUP, "putnext": A.DROP}[task]

    if face is not None and _front(origin) == face:
        return Route((), frozenset())
    if face is None and (
        (task == "goto" and _front(origin) == anchor)
        or (task == "pick_up_seq_go_to" and origin[3] and _front(origin) == fixed)
    ):
        # Native GoTo checks after an action. A blocked move leaves the agent facing the target.
        return Route((int(A.FORWARD),), frozenset([int(A.FORWARD)]))

    layer = {origin: Route((), frozenset())}
    visited = set()
    while layer:
        visited.update(layer)
        following = {}
        endpoints = []
        for state, path in layer.items():
            for action, nxt in transitions(state):
                candidate = Route(path.actions + (int(action),), path.first or frozenset([int(action)]))
                if goal(nxt, action):
                    endpoints.append(candidate)
                elif nxt not in visited:
                    if nxt in following:
                        existing = following[nxt]
                        candidate = Route(
                            min(candidate.actions, existing.actions), existing.first | candidate.first
                        )
                    following[nxt] = candidate
        if endpoints:
            return Route(
                min(path.actions for path in endpoints), frozenset().union(*(p.first for p in endpoints))
            )
        layer = following
    raise Ineligible("No mission-relevant route")


def teacher(ep) -> Route:
    if ep.layout.split != "train":
        raise ValueError("Teacher labels require a training layout")
    if ep.done:
        raise ValueError("Cannot label terminal states")
    return _solve(ep)


def witness(ep):
    """Offline geometric certification. Never passed to evaluation policies."""
    route = _solve(ep)
    if not route.actions or len(route.actions) > ep.max_steps:
        raise Ineligible("No nonempty route within the native horizon")
    for index, action in enumerate(route.actions, 1):
        ep.step(action)
        if ep.done != (index == len(route.actions)):
            raise Ineligible("The verifier ended the route unexpectedly")
    if not ep.success:
        raise Ineligible("Native replay did not succeed")
    return route
