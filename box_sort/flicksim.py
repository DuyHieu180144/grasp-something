"""Physics rollout of one flick (flick.py): STAR1 + table + one box, measured, filmed.

Executor (like a robot with joint torque control): the arm joints' position servos follow the planned
joint trajectory; feed-forward torques are added: the servo damping (kv x planned joint speed), the arm
inertia (M x planned joint acceleration), and J^T F at each hand's contact for the planned squeeze (into
the end face) and push (along the flick).  Gravity of the robot is compensated (star1.py).

The box's label is on the face that should end up on top after the flick (stand->flat: the front face
for an away flick, the back face for a toward flick; flat->stand: the bottom face, which comes to the
front / back: the first of two flicks).

Result: the box's turn about the roll axis (90 deg wanted), its tilt off that axis, where it came to rest,
peak hand force, hand-table contact, joint torques vs the URDF limits, and the time until the box is at
rest.  ok = turn within TURN_OK of 90 deg, at rest, still on the table.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

import boxes
import flick
import kin
import star1

TURN_OK = 10.0              # deg
REST_V = 0.03               # m/s, rad/s: at rest below this ...
REST_T = 0.25               # s ... for this long
SETTLE_MAX = 2.5            # s after the plan ends
FORCE_FILTER = 0.03         # s
GIF_FPS = 20
GIF_SIZE = (320, 240)
EFFORT = np.array([110.0, 110.0, 110.0, 110.0, 35.0, 35.0, 35.0] * 2)   # N m, URDF arm limits


def box_quat(kind, s=+1):
    """Box own frame (x = M, y = L, z = S; label on own +z) -> world, for the flick layout."""
    if kind == "stand_flat" and s > 0:   # on its L x S face, label in front (own z -> world -x), own x up
        R = np.column_stack([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    elif kind == "stand_flat":           # label at the back (own z -> world +x): a toward flick lays it up
        R = np.column_stack([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    else:                          # flat on its L x M face, label down: own z -> world -z, own x -> world -x
        R = np.column_stack([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.astype(float).ravel())
    return q


class FlickSim:
    def __init__(self, S, M, L, mass, kind, XN, render=False, s=+1):
        """Box sides S <= M <= L; kind: "stand_flat" (depth a = S, height b = M) or "flat_stand"
        (a = M, b = S); near face at x = XN; s = +1 away, -1 toward (where the label is put)."""
        self.kind, self.s = kind, s
        self.a, self.b = (S, M) if kind == "stand_flat" else (M, S)
        self.L, self.mass, self.XN = L, mass, XN
        self.T = star1.TABLE_TOP
        self.box = boxes.Box(size=np.array([M, L, S]), mass=mass, label_sign=1,
                             label_size=np.array([0.7 * M, 0.7 * L]), label_pos=np.zeros(2), name="box")
        self.pos0 = np.array([XN + self.a / 2, 0.0, self.T + self.b / 2 + 0.0005])
        self.quat0 = box_quat(kind, s)
        self.m, self.d, self.info = star1.build(
            extra=lambda sp: boxes.add_to_spec(sp, self.box, self.pos0, self.quat0))
        m = self.m
        self.bid = m.body("box").id
        self.bgeom = m.geom("box").id
        self.table = m.geom("table").id
        self.box_qadr = m.jnt_qposadr[m.joint("box_free").id]
        self.box_vadr = m.jnt_dofadr[m.joint("box_free").id]
        self.acts = np.concatenate([self.info["left_arm_act"], self.info["right_arm_act"]])
        self.qadr = np.concatenate([self.info["left_arm_q"], self.info["right_arm_q"]])
        self.vadr = np.concatenate([self.info["left_arm_v"], self.info["right_arm_v"]])
        self.kv = np.array([m.actuator_biasprm[a, 2] for a in self.acts]) * -1.0
        self.hand = {s: set() for s in star1.SIDES}
        for g in range(m.ngeom):
            bn = m.body(m.geom_bodyid[g]).name
            for s in star1.SIDES:
                if bn.startswith(f"{s}_hand") or bn == f"{s}_wrist_roll_link":
                    self.hand[s].add(g)
        self.hand_body = {s: m.body(f"{s}_wrist_roll_link").id for s in star1.SIDES}
        self.tool = {s: kin.tool_frame(m, s, "flick") for s in star1.SIDES}
        self.renderer = mujoco.Renderer(m, GIF_SIZE[1], GIF_SIZE[0]) if render else None

    def _tool_pos(self, side):
        hb = self.hand_body[side]
        return self.d.xpos[hb] + self.d.xmat[hb].reshape(3, 3) @ self.tool[side][0]

    def _label_up(self):
        R = self.d.xmat[self.bid].reshape(3, 3)
        return R @ np.array([0.0, 0.0, 1.0])

    def run(self, plan, frames=None):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.box_qadr:self.box_qadr + 3] = self.pos0
        d.qpos[self.box_qadr + 3:self.box_qadr + 7] = self.quat0
        d.qpos[self.qadr] = plan.q[0]
        d.ctrl[self.acts] = plan.q[0]
        for s in star1.SIDES:
            d.qpos[self.info[f"{s}_hand_q"]] = kin.SHAPES["flick"]
            d.ctrl[self.info[f"{s}_hand_act"]] = kin.SHAPES["flick"]
        mujoco.mj_forward(m, d)
        for _ in range(int(0.15 / m.opt.timestep)):          # let the box settle on the table
            mujoco.mj_step(m, d)
        R0 = d.xmat[self.bid].reshape(3, 3).copy()
        s_dir = plan.meta["s"]
        dt = m.opt.timestep
        frame_every = max(1, int(round(1.0 / (GIF_FPS * dt))))
        jp = np.zeros((3, m.nv))
        Mv = np.zeros(m.nv)
        acc = np.zeros(m.nv)
        met = dict(fmax=0.0, hand_table=0, tau_ratio=0.0)
        ff = {s: 0.0 for s in star1.SIDES}
        t0 = d.time
        T_end = plan.t[-1]
        rest_since, t_rest = None, None
        step = 0
        n_in = {"left": np.array([0.0, -1.0, 0.0]), "right": np.array([0.0, 1.0, 0.0])}
        while True:
            t = d.time - t0
            if t <= T_end:
                q = np.array([np.interp(t, plan.t, plan.q[:, j]) for j in range(plan.q.shape[1])])
                qd = np.array([np.interp(t, plan.t, plan.qd[:, j]) for j in range(plan.q.shape[1])])
                qdd = np.array([np.interp(t, plan.t, plan.qdd[:, j]) for j in range(plan.q.shape[1])])
                sq = float(np.interp(t, plan.t, plan.squeeze))
                push = np.array([np.interp(t, plan.t, plan.push[:, k]) for k in range(3)])
            else:
                q, qd, qdd, sq, push = plan.q[-1], 0 * plan.q[-1], 0 * plan.q[-1], 0.0, np.zeros(3)
            d.ctrl[self.acts] = q
            d.qfrc_applied[:] = 0.0
            d.qfrc_applied[self.vadr] += self.kv * qd
            acc[:] = 0.0
            acc[self.vadr] = qdd
            mujoco.mj_mulM(m, d, Mv, acc)
            d.qfrc_applied[self.vadr] += Mv[self.vadr]
            if sq > 0 or np.any(push):
                for s in star1.SIDES:
                    F = sq * n_in[s] + push
                    mujoco.mj_jac(m, d, jp, None, self._tool_pos(s), self.hand_body[s])
                    d.qfrc_applied[self.vadr] += jp[:, self.vadr].T @ F
            mujoco.mj_step(m, d)
            step += 1
            self._measure(met, ff)
            tau = np.abs(d.qfrc_actuator[self.vadr] + d.qfrc_applied[self.vadr]) / EFFORT
            met["tau_ratio"] = max(met["tau_ratio"], float(tau.max()))
            if frames is not None and step % frame_every == 0:
                ph = next((n for n, a, b in plan.phases if a <= t <= b), "settle")
                frames.append(self._frame(ph, t))
            # rest detection after the plan
            v = np.linalg.norm(d.qvel[self.box_vadr:self.box_vadr + 6])
            if t > T_end:
                if v < REST_V:
                    rest_since = rest_since if rest_since is not None else t
                    if t - rest_since > REST_T:
                        t_rest = rest_since
                        break
                else:
                    rest_since = None
                if t > T_end + SETTLE_MAX:
                    break
        R = d.xmat[self.bid].reshape(3, 3)
        Rrel = R @ R0.T                                   # world-frame rotation of the box
        turn = math.degrees(math.atan2(Rrel[0, 2], Rrel[2, 2])) * s_dir
        tilt = math.degrees(math.acos(np.clip(Rrel[1, 1], -1, 1)))   # roll axis (world y) moved
        c = d.xpos[self.bid]
        a, b = self.a, self.b
        piv_x = self.XN + (a if s_dir > 0 else 0.0)
        c_goal_x = piv_x + s_dir * b / 2
        met.update(turn=turn, tilt=tilt, turn_err=abs(turn - 90.0) + tilt,
                   drift_x=float(c[0] - c_goal_x), drift_y=float(c[1]),
                   on_table=bool(c[2] > self.T and abs(c[1]) < star1.TABLE_SIZE[1] / 2
                                 and star1.TABLE_FRONT < c[0] < star1.TABLE_FRONT + star1.TABLE_SIZE[0]),
                   t_rest=t_rest if t_rest is not None else float("nan"), t_plan=float(T_end),
                   label_up=float(self._label_up()[2]) if self.kind == "stand_flat"
                   else float(-self.s * self._label_up()[0]))
        met["ok"] = bool(met["turn_err"] < TURN_OK and t_rest is not None and met["on_table"])
        return met

    def _measure(self, met, ff):
        m, d = self.m, self.d
        f6 = np.zeros(6)
        tot = {s: 0.0 for s in star1.SIDES}
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.bgeom in (g1, g2):
                o = g2 if g1 == self.bgeom else g1
                for s in star1.SIDES:
                    if o in self.hand[s]:
                        mujoco.mj_contactForce(m, d, i, f6)
                        tot[s] += abs(f6[0])
            elif self.table in (g1, g2):
                o = g2 if g1 == self.table else g1
                if any(o in self.hand[s] for s in star1.SIDES):
                    met["hand_table"] = 1
        k = m.opt.timestep / FORCE_FILTER
        for s in star1.SIDES:
            ff[s] += k * (tot[s] - ff[s])
        met["fmax"] = max(met["fmax"], *ff.values())

    def _frame(self, tag, t):
        """Side view (along the roll axis) and a view from the front-left, aimed at the box."""
        from PIL import Image, ImageDraw
        a, b, L = self.a, self.b, self.L
        size = max(a, b, 0.4 * L)
        look = np.array([self.XN + a / 2, 0.0, self.T + 0.5 * max(a, b)])
        imgs = []
        for az, el, k in ((90.0, -10.0, 1.0), (155.0, -30.0, 1.3)):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = look
            cam.distance = k * max(0.6, 2.4 * size + 0.4)
            cam.azimuth, cam.elevation = az, el
            self.renderer.update_scene(self.d, camera=cam)
            imgs.append(self.renderer.render())
        im = Image.fromarray(np.hstack(imgs))
        ImageDraw.Draw(im).text((6, 4), f"{t:4.2f}s {tag}", fill=(20, 20, 20))
        return im


def save_gif(frames, path, caption=None):
    if not frames:
        return
    from PIL import ImageDraw
    if caption:
        for im in frames:
            ImageDraw.Draw(im).text((6, GIF_SIZE[1] - 14), caption, fill=(20, 20, 20))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / GIF_FPS), loop=0,
                   optimize=True)
