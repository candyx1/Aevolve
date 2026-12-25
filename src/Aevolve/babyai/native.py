"""Native MiniGrid BabyAI missions, distractor insertion and position exchanges."""

from functools import lru_cache
from hashlib import sha256
from random import Random

from .core import Action, Ineligible, Layout, Observation, draw_seed


@lru_cache(maxsize=1)
def _level_class():
    from minigrid.envs.babyai.core.roomgrid_level import RoomGridLevel
    from minigrid.envs.babyai.core.verifier import (
        AfterInstr,
        BeforeInstr,
        GoToInstr,
        ObjDesc,
        OpenInstr,
        PickupInstr,
        PutNextInstr,
    )

    class MissionLevel(RoomGridLevel):
        """One native verifier per mission, with a locked second room for Open."""

        def __init__(self, task):
            self.task = task
            super().__init__(
                room_size=8,
                num_rows=1,
                num_cols=2 if task == "open" else 1,
                max_steps=64 if task in ("goto", "pickup") else 128,
            )

        def gen_mission(self):
            def descriptor(obj):
                if (obj.type, obj.color) in {("box", "yellow"), ("key", "red"), ("ball", "green")}:
                    raise Ineligible("Reserved mission attributes")
                return ObjDesc(obj.type, obj.color)

            self.place_agent(0, 0)
            self.fixed = None
            if self.task == "open":
                color = self._rand_elem(("yellow", "green", "blue", "purple"))
                self.fixed, _ = self.add_door(0, 0, 0, color=color, locked=True)
                self.target, _ = self.add_object(0, 0, "key", color)
                self.instrs = OpenInstr(ObjDesc("door", self._rand_elem((color, None))))
                return

            self.target, _ = self.add_object(0, 0)
            desc = descriptor(self.target)
            if self.task == "pickup":
                self.instrs = PickupInstr(desc)
            elif self.task == "goto":
                self.instrs = GoToInstr(desc)
            else:
                self.fixed, _ = self.add_object(0, 0)
                if (self.fixed.type, self.fixed.color) == (self.target.type, self.target.color):
                    raise Ineligible("Both objects match the same description")
                fixed = descriptor(self.fixed)
                if self.task == "putnext":
                    if _adjacent(self.target.cur_pos, self.fixed.cur_pos):
                        raise Ineligible("PutNext starts solved")
                    self.instrs = PutNextInstr(desc, fixed)
                else:
                    pick, go = PickupInstr(desc), GoToInstr(fixed)
                    self.instrs = BeforeInstr(pick, go) if self._rand_bool() else AfterInstr(go, pick)

    return MissionLevel


def _adjacent(a, b):
    return sum(abs(int(x) - int(y)) for x, y in zip(a, b, strict=True)) == 1


def _bindings(env):
    """Resolve native instruction identities, including the unique usable key."""
    instr = env.instrs
    if env.task == "putnext":
        descriptions = [instr.desc_move, instr.desc_fixed]
        if instr.objs_next():
            raise Ineligible("PutNext objects are already adjacent")
    elif env.task == "pick_up_seq_go_to":
        from minigrid.envs.babyai.core.verifier import BeforeInstr

        order = (
            (instr.instr_a, instr.instr_b)
            if isinstance(instr, BeforeInstr)
            else (instr.instr_b, instr.instr_a)
        )
        descriptions = [part.desc for part in order]
    else:
        descriptions = [instr.desc]
    if any(len(d.obj_set) != 1 for d in descriptions):
        raise Ineligible("A native verifier descriptor is ambiguous")
    roles = [d.obj_set[0] for d in descriptions]
    if env.task == "open":
        door = roles[0]
        keys = [o for o in env.grid.grid if o and o.type == "key" and o.color == door.color]
        if not door.is_locked or door.is_open or len(keys) != 1:
            raise Ineligible("Open needs a locked door and a unique matching key")
        roles.insert(0, keys[0])
    expected = (env.target,) if env.fixed is None else (env.target, env.fixed)
    if tuple(roles) != expected or any(env.grid.get(*obj.cur_pos) is not obj for obj in roles):
        raise Ineligible("The verifier selected different mission objects")
    return expected


def _insert(env, seed):
    from minigrid.core.constants import COLOR_NAMES
    from minigrid.core.world_object import Ball, Box, Key

    kinds = {"ball": Ball, "box": Box, "key": Key}
    anchor = env.target
    used = {(obj.type, obj.color) for obj in env.grid.grid if obj is not None}
    colors = sorted(color for color in COLOR_NAMES if (anchor.type, color) not in used)
    types = sorted(kind for kind in kinds if (kind, anchor.color) not in used)
    room = env.room_from_pos(*env.agent_pos)
    x, y = room.top
    width, height = room.size
    cells = [
        (i, j)
        for i in range(x + 1, x + width - 1)
        for j in range(y + 1, y + height - 1)
        if (i, j) != tuple(env.agent_pos)
        and not _adjacent((i, j), env.agent_pos)
        and env.grid.get(i, j) is None
    ]
    if not types or not colors or len(cells) < 2:
        raise Ineligible("No legal pair of decoys")
    rng = Random(draw_seed(["decoy", env.task], seed))
    locations = rng.sample(cells, 2)
    props = [kinds[anchor.type](rng.choice(colors)), kinds[rng.choice(types)](anchor.color)]
    for prop, location in zip(props, locations, strict=True):
        env.put_obj(prop, *location)
        room.objs.append(prop)
    return props


def _swap(env, distractor):
    """Transpose identities, preserving pose, geometry, inventory and all other cells."""
    import numpy as np

    before = env.grid.encode()
    first, second = tuple(env.target.cur_pos), tuple(distractor.cur_pos)
    if not env.target.can_pickup() or not distractor.can_pickup():
        raise Ineligible("Only portable objects can be exchanged")
    old_room, new_room = (env.room_from_pos(*p) for p in (first, second))
    if old_room is not new_room:
        raise Ineligible("An exchange must stay in the agent's accessible room")
    env.put_obj(env.target, *second)
    env.put_obj(distractor, *first)
    after = env.grid.encode()
    cells = set(map(tuple, np.argwhere((before != after).any(axis=2))))
    if (
        cells != {first, second}
        or not np.array_equal(after[first], before[second])
        or not np.array_equal(after[second], before[first])
    ):
        raise RuntimeError("Native grid exchange changed unrelated cells")


class Episode:
    """A single complete start. Policy inputs intentionally exclude world and teacher state."""

    def __init__(self, layout: Layout, condition: str):
        self.layout = layout
        self.condition = condition
        self.native = _level_class()(layout.task)
        self.done = self.success = False
        self.actions: list[int] = []
        self.decoys = []
        env = self.native
        try:
            env.reset(seed=layout.seed)
            self.mission = env.mission
            self.max_steps = env.max_steps
            pose = tuple(env.agent_pos), int(env.agent_dir)
            targets = _bindings(env)
            if condition != "clean":
                self.decoys = _insert(env, layout.seed)
                if condition == "swapped":
                    _swap(env, self.decoys[layout.which])
                env.instrs.reset_verifier(env)
                if (
                    _bindings(env) != targets
                    or env.instrs.surface(env) != self.mission
                    or (tuple(env.agent_pos), int(env.agent_dir)) != pose
                ):
                    raise Ineligible("The edit changed the instruction, agent pose or verifier identities")
            if env.carrying is not None or env.step_count != 0:
                raise RuntimeError("Non-pristine native reset")
            self._frames = [self.image()]
            if (
                layout.fingerprints
                and self.identity() != layout.fingerprints[layout.conditions.index(condition)]
            ):
                raise ValueError(f"Frozen reset changed for {layout.id}/{condition}")
        except BaseException:
            self.close()
            raise

    def image(self):
        import numpy as np
        from PIL import Image

        pov = self.native.get_pov_render(tile_size=16)
        return np.array(Image.fromarray(pov).resize((280, 280), Image.Resampling.NEAREST))

    def identity(self) -> str:
        n = self.native
        h = sha256(self.mission.encode())
        h.update(n.grid.encode().tobytes())
        h.update(bytes([*map(int, n.agent_pos), int(n.agent_dir), self.max_steps]))
        h.update(self._frames[-1].tobytes())
        return h.hexdigest()

    def observe(self) -> Observation:
        if self.done:
            raise RuntimeError("No further decisions in a terminal episode")
        return Observation(
            self.mission, tuple(image.copy() for image in self._frames), tuple(self.actions[-8:])
        )

    def step(self, action: int) -> bool:
        if self.done:
            raise RuntimeError("Episode already ended")
        if not isinstance(action, Action) and type(action) is not int:
            raise ValueError("Actions are integer vocabulary indices")
        action = Action(action)
        _, reward, terminated, truncated, _ = self.native.step(int(action))
        self.actions.append(int(action))
        self.done = bool(terminated or truncated or len(self.actions) >= self.max_steps)
        self.success = bool(reward > 0)
        if not self.done:
            self._frames = [self._frames[-1], self.image()]
        return self.success

    def close(self):
        self.native.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def start(layout: Layout, condition: str = "original") -> Episode:
    """Reset in clean, original double-decoy or target-swapped condition."""
    if condition not in layout.conditions:
        raise ValueError(f"Unsupported condition {condition!r} for task {layout.task!r}")
    return Episode(layout, condition)
