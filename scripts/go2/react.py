"""People who step aside, as `Offsets::step` in `examples/support/thor.rs`:
each recorded track is pushed away from the robot by a social force
(Helbing and Molnár 1995: `strength * exp((radii - distance) / range)`,
weaker for a robot behind them) and pulled back onto the recording by a
critically damped spring, so people still walk where they walked, around
the robot. Same parameters as `Reaction::default()`."""

import math

STRENGTH = 2.1  # m/s^2 at contact
RANGE = 0.3  # m
BEHIND = 0.35  # weight of a robot directly behind a person (1 in front)
SPRING = 2.0  # 1/s^2
MAX_SPEED = 1.0  # m/s
MAX_OFFSET = 1.0  # m
RADII = 0.5  # robot (0.25) + person (0.25), as in thor_crossing
FRAME_DT = 0.4


def _clamp(v, cap):
    n = math.hypot(*v)
    return v if n <= cap else (v[0] * cap / n, v[1] * cap / n)


class Offsets:
    def __init__(self):
        self.state = {}  # id -> (offset, velocity), the latest

    def step(self, tracks, position, robot, t, dt):
        """One step of `dt` with the robot at `robot` (x, y); returns
        {id: (x, y)} of everyone present at t."""
        out = {}
        for pid, track in tracks.items():
            rec = position(track, t)
            if rec is None:
                continue
            (ox, oy), (vx, vy) = self.state.get(pid, ((0.0, 0.0), (0.0, 0.0)))
            px, py = rec[0] + ox, rec[1] + oy
            ax_, ay_ = px - robot[0], py - robot[1]
            dist = max(math.hypot(ax_, ay_), 1e-6)
            nx, ny = ax_ / dist, ay_ / dist
            before = position(track, t - FRAME_DT)
            wx, wy = (0.0, 0.0) if before is None else (rec[0] - before[0], rec[1] - before[1])
            wn = math.hypot(wx, wy)
            # Facing the robot: cos = 1; with it behind: -1.
            cos = 1.0 if wn == 0 else (wx * -nx + wy * -ny) / wn
            w = BEHIND + (1.0 - BEHIND) * 0.5 * (1.0 + cos)
            push = STRENGTH * math.exp((RADII - dist) / RANGE) * w
            damp = 2.0 * math.sqrt(SPRING)
            accx = nx * push - ox * SPRING - vx * damp
            accy = ny * push - oy * SPRING - vy * damp
            vx, vy = _clamp((vx + accx * dt, vy + accy * dt), MAX_SPEED)
            ox, oy = _clamp((ox + vx * dt, oy + vy * dt), MAX_OFFSET)
            self.state[pid] = ((ox, oy), (vx, vy))
            out[pid] = (rec[0] + ox, rec[1] + oy)
        return out
