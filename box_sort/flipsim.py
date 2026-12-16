"""Physics rollout of one 90 deg flip: STAR1 + table + one box, a flip.Plan executed, measured and scored.

Execution: joint waypoints followed with smooth interpolation by the position servos.  While a waypoint
is a "hold" one the executor also pushes each hand's contact point into its end face with the squeeze
force, and (pads / palm, when lifted) up with its half of the box weight: force = J^T F added to the joint
forces, like a robot with arm torque control.  The force is a plan parameter, so how hard the box is
squeezed does not depend on how stiff the servos are.

Score (start 100, subtract; a failed flip scores at most 30, graded by how far it turned):
  turn error      angle between the box's final orientation and the 90 deg target   1 / deg
  drift           final centre vs where it should be                                 1.5 / cm
  squeeze         peak hand force over SQUEEZE_OK (cardboard must not be crushed)     0.5 / N
  slip            contact sliding on the box while holding                           0.3 / mm
  table drag      box pressing on the table while it should be in the air (pads/palm) 0.3 / N
  hand on table   any hand-table contact                                            5
  time            total time over 6 s                                               1 / s
A flip counts as done when the turn error is under 10 deg and the box is at rest.
"""
from __future__ import annotations

import math
import time

import mujoco
import numpy as np

import boxes
import flip
import star1

NEAR = 0.20                  # m, x of the box's near face (table_study.py: 0.20..0.25 at table 0.90)
SQUEEZE_OK = 40.0            # N, more than this per hand counts as crushing the box
FORCE_FILTER = 0.05          # s, time constant of the hand force filter
GIF_FPS = 12
GIF_SIZE = (320, 240)


def make_box(a, L, b, mass, name="box"):
    """A Box in the flip's layout: own x = depth a, y = length L, z = height b; label on top (+z)."""
    M = np.array([a, L, b])
    return boxes.Box(size=M, mass=mass, label_sign=1, label_size=M[:2] * 0.6, label_pos=np.zeros(2), name=name)


class FlipSim:
    def __init__(self, a, L, b, mass, render=False):
        self.dims = (a, L, b)
        self.box = make_box(a, L, b, mass)
        self.T = star1.TABLE_TOP
        pos = [NEAR + a / 2, 0.0, self.T + b / 2 + 0.001]
        self.m, self.d, self.info = star1.build(extra=lambda sp: boxes.add_to_spec(sp, self.box, pos, [1, 0, 0, 0]))
        self.planner = flip.Planner(self.m, self.T)
        self.q_ready = self.planner.ready()
        m = self.m
        self.bid = m.body(self.box.name).id
        self.bgeom = m.geom(self.box.name).id
        self.table = m.geom("table").id
        self.box_qadr = m.jnt_qposadr[m.joint(self.box.name + "_free").id]
        self.box_vadr = m.jnt_dofadr[m.joint(self.box.name + "_free").id]
        self.mass0 = float(m.body_mass[self.bid])
        self.inertia0 = m.body_inertia[self.bid].copy()
        self.hand = {s: set() for s in star1.SIDES}
        for g in range(m.ngeom):
            bn = m.body(m.geom_bodyid[g]).name
            for s in star1.SIDES:
                if bn.startswith(f"{s}_hand") or bn == f"{s}_wrist_roll_link":
                    self.hand[s].add(g)
        self.acts = np.concatenate([self.info["waist_act"], self.info["left_arm_act"], self.info["right_arm_act"]])
        self.qadr = np.concatenate([self.info["waist_q"], self.info["left_arm_q"], self.info["right_arm_q"]])
        self.vadr = np.concatenate([self.info["waist_v"], self.info["left_arm_v"], self.info["right_arm_v"]])
        self.renderer = mujoco.Renderer(m, GIF_SIZE[1], GIF_SIZE[0]) if render else None

    # ------------------------------------------------------------------ setup
    def state(self, mass=None):
        a, L, b = self.dims
        return flip.BoxState(NEAR + a / 2, 0.0, a, L, b, "x", self.mass0 if mass is None else mass)

    def reset(self, dx=0.0, dy=0.0, dyaw=0.0, mass_scale=1.0, box_friction=boxes.BOX_FRICTION):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        a, L, b = self.dims
        d.qpos[self.box_qadr:self.box_qadr + 3] = [NEAR + a / 2 + dx, dy, self.T + b / 2 + 0.001]
        q = np.zeros(4)
        mujoco.mju_axisAngle2Quat(q, np.array([0.0, 0.0, 1.0]), dyaw)
        d.qpos[self.box_qadr + 3:self.box_qadr + 7] = q
        m.body_mass[self.bid] = self.mass0 * mass_scale
        m.body_inertia[self.bid] = self.inertia0 * mass_scale
        m.geom_friction[self.bgeom, 0] = box_friction
        d.qpos[self.qadr] = self.q_ready
        d.ctrl[self.acts] = self.q_ready
        for s in star1.SIDES:
            d.qpos[self.info[f"{s}_hand_q"]] = flip.kin.SHAPES["rest"]
            d.ctrl[self.info[f"{s}_hand_act"]] = flip.kin.SHAPES["rest"]
        mujoco.mj_forward(m, d)
        for _ in range(150):
            mujoco.mj_step(m, d)

    # ------------------------------------------------------------------ run
    def run(self, plan, frames=None):
        """Execute `plan` from READY; returns metrics (dict)."""
        m, d = self.m, self.d
        a, L, b = self.dims
        st = self.state()
        s, mode = plan.s, plan.mode
        mass = float(m.body_mass[self.bid])
        x0 = d.xpos[self.bid].copy()
        R0 = d.xmat[self.bid].reshape(3, 3).copy()
        R_goal = flip.roty(s * math.pi / 2) @ R0
        if mode == "point":
            c_goal = np.array([x0[0] + s * (a + b) / 2, x0[1], self.T + a / 2])
        else:
            c_goal = np.array([x0[0], x0[1], self.T + a / 2])
        met = dict(fmax=0.0, table_drag=0.0, hand_table=0, slip=0.0, t=0.0)
        self._ref, self._slip = None, 0.0
        self._ff = {s: 0.0 for s in star1.SIDES}
        jp = np.zeros((3, m.nv))
        dt = m.opt.timestep
        frame_every = max(1, int(round(1.0 / (GIF_FPS * dt))))
        step_i = 0
        q_cur = d.ctrl[self.acts].copy()
        prev_hold = 0.0
        for w in plan.waypoints:
            for side in star1.SIDES:
                d.ctrl[self.info[f"{side}_hand_act"]] = flip.kin.SHAPES[w.shape]
            n = max(1, int(round(w.dur / dt)))
            q0 = q_cur.copy()
            for k in range(1, n + 1):
                u = k / n
                us = u * u * (3 - 2 * u)
                q_cur = q0 + (w.q - q0) * us
                d.ctrl[self.acts] = q_cur
                hold = prev_hold + (w.hold - prev_hold) * u
                d.qfrc_applied[:] = 0.0
                if hold > 0:
                    lift = w.lifted
                    for side, sy in (("left", 1.0), ("right", -1.0)):
                        p, _ = self._tool(side, mode)
                        F = plan.force * hold * np.array([0.0, -sy, 0.0])
                        F[2] += lift * hold * mass * 9.81 / 2
                        mujoco.mj_jac(m, d, jp, None, p, self.planner.K.hand_body[side])
                        d.qfrc_applied[self.vadr] += jp[:, self.vadr].T @ F
                mujoco.mj_step(m, d)
                step_i += 1
                self._measure(met, w, mode)
                if frames is not None and step_i % frame_every == 0:
                    frames.append(self._frame(w.tag))
            prev_hold = w.hold
        d.qfrc_applied[:] = 0.0
        # back to READY, hands relaxed, then settle
        for side in star1.SIDES:
            d.ctrl[self.info[f"{side}_hand_act"]] = flip.kin.SHAPES["rest"]
        n = int(round(0.8 / dt))
        q0 = q_cur.copy()
        for k in range(1, n + 1):
            u = k / n
            d.ctrl[self.acts] = q0 + (self.q_ready - q0) * (u * u * (3 - 2 * u))
            mujoco.mj_step(m, d)
            step_i += 1
            if frames is not None and step_i % frame_every == 0:
                frames.append(self._frame("ready"))
        for _ in range(int(0.4 / dt)):
            mujoco.mj_step(m, d)
        met["t"] = d.time
        # result
        R = d.xmat[self.bid].reshape(3, 3)
        E = R_goal.T @ R
        met["turn_err"] = math.degrees(math.acos(np.clip((np.trace(E) - 1) / 2, -1, 1)))
        # where the box actually turned to (about y), for grading failures
        met["turned"] = math.degrees(math.atan2(R[0, 2], R[2, 2]) - math.atan2(R0[0, 2], R0[2, 2])) * s
        met["drift"] = float(np.linalg.norm((d.xpos[self.bid] - c_goal)[:2]))
        met["rest_vel"] = float(np.linalg.norm(d.qvel[self.box_vadr:self.box_vadr + 6]))
        met["slip"] = self._slip
        met["ok"] = bool(met["turn_err"] < 10.0 and met["rest_vel"] < 0.05)
        met["score"] = score(met, mode)
        return met

    def _tool(self, side, mode):
        hb = self.planner.K.hand_body[side]
        tp, tR = self.planner.K.tools[(side, mode)]
        R = self.d.xmat[hb].reshape(3, 3)
        return self.d.xpos[hb] + R @ tp, R @ tR

    def _tool_in_box(self, mode):
        R = self.d.xmat[self.bid].reshape(3, 3)
        c = self.d.xpos[self.bid]
        return {s: R.T @ (self._tool(s, mode)[0] - c) for s in star1.SIDES}

    def _measure(self, met, w, mode):
        m, d = self.m, self.d
        f6 = np.zeros(6)
        tot = {s: 0.0 for s in star1.SIDES}
        table_f = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.bgeom in (g1, g2):
                o = g2 if g1 == self.bgeom else g1
                mujoco.mj_contactForce(m, d, i, f6)
                if o == self.table:
                    table_f += f6[0]
                for s in star1.SIDES:
                    if o in self.hand[s]:
                        tot[s] += f6[0]
            elif self.table in (g1, g2):
                o = g2 if g1 == self.table else g1
                if any(o in self.hand[s] for s in star1.SIDES):
                    met["hand_table"] = 1
        # squeeze force filtered over ~50 ms: a contact spike is not a crushing squeeze
        a = self.m.opt.timestep / FORCE_FILTER
        for s in star1.SIDES:
            self._ff[s] += a * (tot[s] - self._ff[s])
        met["fmax"] = max(met["fmax"], *self._ff.values())
        if mode != "point" and w.tag.startswith("turn") and w.lifted > 0.6:
            met["table_drag"] = max(met["table_drag"], table_f)
        if w.tag == "squeeze":
            self._ref = self._tool_in_box(mode)
            self._slip = 0.0
        elif w.tag.startswith("turn") and self._ref is not None:
            cur = self._tool_in_box(mode)
            sl = max(np.linalg.norm(cur[s] - self._ref[s]) for s in star1.SIDES)
            self._slip = max(self._slip, sl * 1000.0)

    def _frame(self, tag):
        """Side view (along +y, the flip turns in its plane) and a view from the front-right, both
        aimed at the box's start place and zoomed to its size."""
        from PIL import Image, ImageDraw
        a, L, b = self.dims
        size = max(a, b, 0.35 * L)
        look = np.array([NEAR + a / 2, 0.0, self.T + 0.6 * max(a, b)])
        imgs = []
        for az, el, k in ((90.0, -12.0, 1.0), (205.0, -28.0, 1.25)):
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = look
            cam.distance = k * max(0.55, 2.6 * size + 0.35)
            cam.azimuth, cam.elevation = az, el
            self.renderer.update_scene(self.d, camera=cam)
            imgs.append(self.renderer.render())
        im = Image.fromarray(np.hstack(imgs))
        ImageDraw.Draw(im).text((6, 4), f"{self.d.time:4.1f}s {tag}", fill=(20, 20, 20))
        return im


def score(met, mode):
    if not met["ok"]:
        return float(max(0.0, min(30.0, 30.0 * max(0.0, met.get("turned", 0.0)) / 90.0) - 0.2 * met["turn_err"] / 9))
    sc = 100.0
    sc -= 1.0 * met["turn_err"]
    sc -= 1.5 * met["drift"] * 100
    sc -= 0.5 * max(0.0, met["fmax"] - SQUEEZE_OK)
    sc -= 0.3 * met["slip"]
    sc -= 0.3 * met["table_drag"]
    sc -= 5.0 * met["hand_table"]
    sc -= 1.0 * max(0.0, met["t"] - 6.0)
    return float(max(30.0, sc))


def save_gif(frames, path, caption=None):
    if not frames:
        return
    from PIL import ImageDraw
    if caption:
        for im in frames:
            ImageDraw.Draw(im).text((6, GIF_SIZE[1] - 14), caption, fill=(20, 20, 20))
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / GIF_FPS), loop=0,
                   optimize=True)


def evaluate(sim, mode, s, prm, perturb=None, frames=None):
    """Plan + run one rollout.  prm: one parameter set, or a list tried in order until one is
    reachable (the bank at work).  Returns metrics (score 0 if no plan is reachable)."""
    t0 = time.time()
    sim.reset(**(perturb or {}))
    st = sim.state()
    plan, why, used = None, "", -1
    for i, p in enumerate(prm if isinstance(prm, list) else [prm]):
        plan, why = sim.planner.plan(st, s, mode, p, sim.q_ready)
        if plan is not None:
            used = i
            break
    if plan is None:
        return dict(score=0.0, ok=False, why=why, wall=time.time() - t0)
    met = sim.run(plan, frames)
    met["why"] = ""
    met["used"] = used
    met["force"] = plan.force
    met["wall"] = time.time() - t0
    return met
