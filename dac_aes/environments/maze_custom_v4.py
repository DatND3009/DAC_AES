import gymnasium as gym
import numpy as np

from ..action_processing import CollisionActionProjection
from ..maze import DacMaze


class MazeCustomV4(gym.Env):
    WIDTH = HEIGHT = 100.0
    layout = "maze_custom_v4"
    coordinate_dtype = observation_dtype = np.float64
    dynamic_drift_schedule = True
    DOOR_WIDTH = 6
    SLOT_STARTS = (3, 10, 17, 24, 31, 38)

    def __init__(self, *, door_drift=False, target_mode="fixed", episode_length=None,
                 protocol_revision=1, drift_interval=(400, 800), door_min_jump=14,
                 door_history=3, schedule_steps=150000, wall_backoff=1e-4,
                 fixed_targets=((75, 25), (25, 75))):
        """Configure seeded abrupt door drift, fixed targets and deferred changes."""
        if protocol_revision != 1 or episode_length is not None or target_mode != "fixed":
            raise ValueError("Custom v4 uses fixed targets and reward-terminated episodes")
        if (len(drift_interval) != 2 or any(int(v) != v for v in drift_interval)
                or not 1 <= drift_interval[0] <= drift_interval[1]):
            raise ValueError("drift_interval must be two increasing positive integers")
        if door_min_jump != 14 or door_history != 3 or schedule_steps < 1:
            raise ValueError("Custom v4 requires jump=14, history=3 and a positive schedule horizon")
        targets = np.asarray(fixed_targets)
        if (targets.shape != (2, 2) or not np.equal(targets, np.floor(targets)).all()
                or [self.room_at(t + .5) for t in targets] != [1, 2]):
            raise ValueError("Expected one integer target cell in each adjacent room")
        self.protocol_revision = protocol_revision
        self.door_drift, self.target_mode = bool(door_drift), target_mode
        self.drift_interval = tuple(map(int, drift_interval))
        self.door_min_jump, self.door_history = door_min_jump, door_history
        self.schedule_steps = int(schedule_steps)
        self.wall_backoff = wall_backoff
        self.fixed_targets = targets.astype(int)
        self.action_space = gym.spaces.Box(-1., 1., shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(0., 100., shape=(2,), dtype=np.float64)
        self.reset(seed=0)

    room_at = staticmethod(DacMaze.room_at)

    @classmethod
    def _mask(cls, layout):
        """Build a 100x100 obstacle mask from vertical and horizontal door intervals."""
        vertical, horizontal = layout
        mask = np.zeros((100, 100), dtype=bool)
        mask[:, 48:53] = True
        mask[48:53, :] = True
        for low, high in vertical:
            mask[int(low):int(high), 48:53] = False
        for low, high in horizontal:
            mask[48:53, int(low):int(high)] = False
        return mask

    def _build_schedule(self, seed):
        """Precompute seed-specific layouts and drift intervals independently of agent RNG."""
        slots = np.asarray(self.SLOT_STARTS)
        starts = np.array([17, 77, 17, 77])
        history = [[int(v)] for v in starts]
        self.door_layouts, self.drift_steps, self.drift_intervals = [], [], []

        def layout():
            """Convert opening starts into vertical and horizontal door intervals."""
            pairs = tuple((int(v), int(v + self.DOOR_WIDTH)) for v in starts)
            return (pairs[:2], pairs[2:])

        self.door_layouts.append(layout())
        elapsed = 0
        if self.door_drift:
            phase = 0
            while True:
                timing = np.random.default_rng(np.random.SeedSequence([int(seed), phase, 1298]))
                interval = int(timing.integers(self.drift_interval[0], self.drift_interval[1] + 1))
                self.drift_intervals.append(interval)
                elapsed += interval
                if elapsed >= self.schedule_steps:
                    break
                self.drift_steps.append(elapsed)
                phase += 1
                for door in range(4):
                    rng = np.random.default_rng(np.random.SeedSequence([int(seed), phase, door, 1297]))
                    candidates = slots + (53 if door % 2 else 0)
                    candidates = candidates[(np.abs(candidates - starts[door]) >= self.door_min_jump)
                                            & ~np.isin(candidates, history[door][-self.door_history:])]
                    starts[door] = int(rng.choice(candidates))
                    history[door].append(int(starts[door]))
                self.door_layouts.append(layout())
        self._masks = [self._mask(v) for v in self.door_layouts]

    def _door_info(self):
        """Return the current door openings in serializable form."""
        vertical, horizontal = self.door_layouts[self.phase]
        return {"vertical": [list(v) for v in vertical],
                "horizontal": [list(v) for v in horizontal]}

    def reset(self, *, seed=None, options=None):
        """Reset to start and select targets and layout for the new episode."""
        super().reset(seed=seed)
        if seed is not None:
            self._build_schedule(seed)
            self.steps = self.phase = self.phase_start = 0
            self.phase_starts = [0]
            self.episode = -1
            self.next_drift_at = self.drift_intervals[0] if self.door_drift and self.drift_steps else None
            self._deferred = False
        self.episode += 1
        self.position = np.array([.5, .5], dtype=np.float64)
        self.obstacle_mask = self._masks[self.phase]
        self.target_cells = self.fixed_targets.copy()
        self.episode_target_hits = np.zeros(2, dtype=int)
        self._last_room = 0
        self._prepared_at = None
        self._pending = {}
        self._events = []
        self._search = {}
        return self.position.copy(), {"room": 0, "episode": self.episode, "phase": self.phase,
                                      "target_cells": self.target_cells.tolist(),
                                      "door_openings": self._door_info()}

    def make_action_processor(self):
        """Build SAlpha projection geometry for the available door phases."""
        return CollisionActionProjection(self._masks[0], self._masks if self.door_drift else None,
                                         self.wall_backoff)

    def _in_passage(self):
        """Test whether the current position occupies a door corridor."""
        return self.room_at(self.position) is None

    def prepare_step(self):
        """Apply due drift when safe and return the current observation and phase."""
        if self._prepared_at == self.steps:
            return self.position.copy(), self.phase
        if self.next_drift_at is not None and self.steps >= self.next_drift_at:
            if self._in_passage():
                if not self._deferred:
                    self._events.append({"event": "door_change_deferred", "phase": self.phase,
                                         "scheduled_step": self.next_drift_at + 1,
                                         "position": self.position.tolist()})
                    self._deferred = True
            else:
                due = self.next_drift_at
                self.phase += 1
                self.phase_start = self.steps
                self.phase_starts.append(self.steps)
                self.obstacle_mask = self._masks[self.phase]
                self._pending = {"door_changed": True, "door_openings": self._door_info(),
                                 "door_change_details": {"scheduled_step": due + 1,
                                                         "delay_steps": self.steps - due}}
                self._search.clear()
                self._deferred = False
                self.next_drift_at = (self.steps + self.drift_intervals[self.phase]
                                      if self.phase < len(self.door_layouts) - 1 else None)
        self._prepared_at = self.steps
        return self.position.copy(), self.phase

    def _record_search(self, room):
        """Record wall-adjacent coordinate bins searched from the current room."""
        x, y = self.position
        right, upper = room % 2, room // 2
        if (x <= 58 if right else x >= 43):
            self._search.setdefault((room, room ^ 1), set()).add(int(np.floor(y)))
        if (y <= 58 if upper else y >= 43):
            self._search.setdefault((room, room ^ 2), set()).add(int(np.floor(x)))

    def _advance_action(self,action):
        """Return the next position produced by the configured action execution rule."""
        return self.position + np.asarray(action,dtype=np.float64)

    def step(self, action):
        """Advance once, record room/door events and terminate on a target hit."""
        self.prepare_step()
        previous_cell = np.floor(self.position).astype(int)
        self.position = self._advance_action(action)
        self.steps += 1
        self._prepared_at = None
        cell = np.clip(np.floor(self.position).astype(int), 0, 99)
        entered = np.all(self.target_cells == cell, axis=1) & ~np.all(self.target_cells == previous_cell, axis=1)
        hit = int(np.flatnonzero(entered)[0]) if entered.any() else -1
        if hit >= 0:
            self.episode_target_hits[hit] += 1
        room = self.room_at(self.position)
        crossed = room is not None and room != self._last_room
        if crossed:
            source = self._last_room
            self._events.append({"event": "room_crossing", "from_room": source, "to_room": room,
                                 "phase": self.phase, "steps_since_drift": self.steps - self.phase_start,
                                 "wall_positions_searched": len(self._search.get((source, room), set()))})
            self._search.pop((source, room), None)
        if room is not None:
            self._last_room = room
            self._record_search(room)
        info = {"room": room, "door": f"phase_{self.phase}", "phase": self.phase,
                "phase_start": self.phase_start, "crossed_door": crossed, "target_hit": hit,
                "unique_targets": int(np.count_nonzero(self.episode_target_hits)),
                "reset_on_reward": hit >= 0, "door_changed": False, "events": self._events}
        info.update(self._pending)
        self._pending, self._events = {}, []
        return self.position.copy(), float(hit >= 0), hit >= 0, False, info
