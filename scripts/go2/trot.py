"""A trot controller for the MuJoCo Menagerie Unitree Go2: velocity
command (vx, vy, wz in the body frame) -> foot targets -> leg IK -> PD."""
import math

import mujoco
import numpy as np

L1 = L2 = 0.213
D = 0.0955  # thigh lateral offset from the hip (abduction) axis
HIPS = {  # leg: (hip x, hip y, side)
    "FL": (0.1934, 0.0465, 1),
    "FR": (0.1934, -0.0465, -1),
    "RL": (-0.1934, 0.0465, 1),
    "RR": (-0.1934, -0.0465, -1),
}
LEGS = ["FL", "FR", "RL", "RR"]
PAIR = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}


def leg_ik(x, y, z, side):
    d = D * side
    L = math.sqrt(max(y * y + z * z - d * d, 1e-6))
    q1 = math.atan2(z, y) - math.atan2(-L, d)
    r2 = x * x + L * L
    c3 = (r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    q3 = -math.acos(max(-1.0, min(1.0, c3)))
    a = math.atan2(-x, L)
    b = math.atan2(L2 * math.sin(q3), L1 + L2 * math.cos(q3))
    return q1, a - b, q3


class Trot:
    def __init__(self, period=0.3, height=0.28, swing_h=0.07, kp=200.0, kd=5.0, k_raibert=0.05, ki=3.0):
        self.period, self.height, self.swing_h = period, height, swing_h
        self.kp, self.kd, self.kr, self.ki = kp, kd, k_raibert, ki
        self.phase = 0.0
        # Integral of the velocity error (vx, vy, wz): the stride makes up
        # for feet that slip and a body that lags.
        self.bias = np.zeros(3)

    def foot(self, leg, cmd, v_body, w_body, phase):
        hx, hy, side = HIPS[leg]
        vx, vy, wz = cmd
        # The hip's velocity over the ground, commanded and measured.
        vcx, vcy = vx - wz * hy, vy + wz * hx
        vmx, vmy = v_body[0] - w_body * hy, v_body[1] + w_body * hx
        t_st = self.period / 2
        u = (phase + PAIR[leg]) % 1.0
        if u < 0.5:  # stance: the foot slides back under the hip
            s = u / 0.5
            dx = vcx * t_st * (0.5 - s)
            dy = vcy * t_st * (0.5 - s)
            dz = 0.0
        else:  # swing: from behind to the landing point
            s = (u - 0.5) / 0.5
            lx = vcx * t_st / 2 + self.kr * (vmx - vcx)
            ly = vcy * t_st / 2 + self.kr * (vmy - vcy)
            sx, sy = -vcx * t_st / 2, -vcy * t_st / 2
            w = 0.5 - 0.5 * math.cos(math.pi * s)
            dx = sx + (lx - sx) * w
            dy = sy + (ly - sy) * w
            dz = self.swing_h * math.sin(math.pi * s)
        return leg_ik(dx, D * side + dy, -self.height + dz, side)

    def targets(self, cmd, v_body, w_body, dt, moving=True):
        if moving:
            self.phase = (self.phase + dt / self.period) % 1.0
            err = np.array(cmd, dtype=float) - np.array([v_body[0], v_body[1], w_body])
            # Small and bounded: an integral that winds up while the body
            # cannot follow asks for strides it cannot take.
            self.bias = np.clip(self.bias + self.ki * err * dt, [-0.3, -0.2, -0.5], [0.3, 0.2, 0.5])
            cmd = tuple(np.clip(np.array(cmd, dtype=float) + self.bias, [-0.5, -0.5, -1.5], [1.2, 0.5, 1.5]))
        else:
            self.bias[:] = 0.0
        q = []
        for leg in LEGS:
            q.extend(self.foot(leg, cmd, v_body, w_body, self.phase if moving else 0.0)
                     if moving else leg_ik(0.0, D * HIPS[leg][2], -self.height, HIPS[leg][2]))
        return np.array(q)


def body_velocity(m, d):
    """Base linear (x, y) and yaw rate in the body frame."""
    quat = d.qpos[3:7]
    w, x, y, z = quat
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    vx, vy = d.qvel[0], d.qvel[1]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * vx + s * vy, -s * vx + c * vy]), d.qvel[5], yaw


def step(m, d, trot, cmd, moving=True):
    v, wz, _ = body_velocity(m, d)
    q_t = trot.targets(cmd, v, wz, m.opt.timestep, moving)
    q, qd = d.qpos[7:19], d.qvel[6:18]
    tau = trot.kp * (q_t - q) - trot.kd * qd
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    d.ctrl[:] = np.clip(tau, lo, hi)
    mujoco.mj_step(m, d)


if __name__ == "__main__":
    import sys
    m = mujoco.MjModel.from_xml_path(sys.argv[1])
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    trot = Trot()
    plan = [(1.0, (0, 0, 0), False), (3.0, (0.5, 0, 0), True), (3.0, (1.0, 0, 0), True),
            (3.0, (0.5, 0.0, 0.8), True), (2.0, (0.0, 0.4, 0), True), (2.0, (0, 0, 0), True)]
    for dur, cmd, mv in plan:
        n = int(dur / m.opt.timestep)
        vs = []
        for k in range(n):
            step(m, d, trot, cmd, mv)
            if k > n // 2:
                v, wz, yaw = body_velocity(m, d)
                vs.append((v[0], v[1], wz))
        w, x, y, z = d.qpos[3:7]
        roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = math.asin(max(-1, min(1, 2 * (w * y - z * x))))
        print(f"cmd {cmd}: v {np.mean(vs, axis=0).round(2)}, h {d.qpos[2]:.3f}, roll {roll:.2f}, pitch {pitch:.2f}")
