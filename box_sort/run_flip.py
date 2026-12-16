"""One random box in front of STAR1: plan and do the flips until the code label faces up (physics).

    python box_sort/run_flip.py --seed 3                 # viewer, real time
    python box_sort/run_flip.py --seed 3 --video out.mp4 # no window: render a video (needs imageio-ffmpeg)
    python box_sort/run_flip.py --seed 3 --headless      # no window, just the report
    python box_sort/run_flip.py --seed 3 --label bottom  # force where the label starts (top/front/back/bottom)

The box is random (boxes.random_box), its long side along the robot's left-right, its near face
NEAR m in front of the pelvis, resting either on its big face (label top or bottom) or on its long
narrow face (label front or back).  The robot starts in READY (hands up beside the box), then loops:
  read the box from the sim -> label up?  done.  -> plan the flips (flip.plan_sequence) -> do the first
  one (joint waypoints, smooth interpolation, hand shapes) -> back to READY -> read again.
Reported: the flips done (direction, hand mode), the largest squeeze force of each hand on the box,
and the final angle between the label normal and straight up.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import boxes  # noqa: E402
import flip  # noqa: E402
import kin  # noqa: E402
import star1  # noqa: E402

NEAR = 0.25                 # m, x of the box's near face (set by table_study.py)
LABEL_OK_DEG = 10.0         # the label counts as "up" within this angle
MAX_FLIPS = 4
READY_TOOL = dict(x=0.12, y=0.42, up=0.30, phi=math.radians(60))   # hands raised beside the work zone


def place(box, label, near, T):
    """(pos, quat) for the box: long side along world y, `label` side, near face at x = near."""
    M, L, S = box.size
    # box frame: x along M, y along L, z along S; label normal = sign * z
    rots = {"top": 0.0, "bottom": math.pi, "back": math.pi / 2, "front": -math.pi / 2}
    ang = rots[label] if box.label_sign > 0 else rots[label] + math.pi
    R = np.array([[math.cos(ang), 0, math.sin(ang)], [0, 1, 0], [-math.sin(ang), 0, math.cos(ang)]])
    ext = np.abs(R) @ box.size
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, R.flatten())
    return np.array([near + ext[0] / 2, 0.0, T + ext[2] / 2 + 0.002]), q


class Sim:
    def __init__(self, seed, label=None, near=NEAR, viewer=None, video=None, fps=30):
        self.rng = np.random.default_rng(seed)
        self.box = boxes.random_box(self.rng)
        self.label0 = label or str(self.rng.choice(["top", "front", "back", "bottom"]))
        self.T = star1.TABLE_TOP
        pos, quat = place(self.box, self.label0, near, self.T)
        self.m, self.d, self.info = star1.build(extra=lambda spec: boxes.add_to_spec(spec, self.box, pos, quat))
        self.planner = flip.FlipPlanner(self.m, self.T)
        self.K = self.planner.K
        self.box_geom = self.m.geom(self.box.name).id
        self.hand_geoms = {s: set() for s in star1.SIDES}
        for g in range(self.m.ngeom):
            bn = self.m.body(self.m.geom_bodyid[g]).name
            for s in star1.SIDES:
                if bn.startswith(f"{s}_hand") or bn == f"{s}_wrist_roll_link":
                    self.hand_geoms[s].add(g)
        self.fmax = {s: 0.0 for s in star1.SIDES}
        self.viewer, self.video, self.fps = viewer, video, fps
        self.frames = []
        self.renderer = None
        if video:
            self.renderer = mujoco.Renderer(self.m, 540, 960)
        self.q_ready = self._ready()
        # start in READY, hands relaxed
        self._set_arm_q(self.q_ready, qpos=True)
        for s in star1.SIDES:
            self._set_shape(s, "rest", qpos=True)
        mujoco.mj_forward(self.m, self.d)
        self.wall0 = time.time()

    # -- robot commands
    def _ready(self):
        tasks = {}
        for side, sy in (("left", 1.0), ("right", -1.0)):
            n_in = np.array([0.0, -sy, 0.0])
            ph = READY_TOOL["phi"]
            x = np.array([math.cos(ph), 0.0, math.sin(ph)])
            tasks[side] = dict(tool="pads", pos=np.array([READY_TOOL["x"], sy * READY_TOOL["y"], self.T + READY_TOOL["up"]]),
                               rot=np.column_stack([x, np.cross(n_in, x), n_in]))
        q, ok, ep, er, mg = self.planner._solve(tasks, kin.rest_q(), "pads")
        if not ok:
            print(f"warning: READY pose off by {ep * 1000:.0f} mm")
        return q

    def _set_arm_q(self, q, qpos=False):
        a = np.concatenate([self.info["waist_act"], self.info["left_arm_act"], self.info["right_arm_act"]])
        self.d.ctrl[a] = q
        if qpos:
            adr = np.concatenate([self.info["waist_q"], self.info["left_arm_q"], self.info["right_arm_q"]])
            self.d.qpos[adr] = q

    def _set_shape(self, side, shape, qpos=False):
        self.d.ctrl[self.info[f"{side}_hand_act"]] = kin.SHAPES[shape]
        if qpos:
            self.d.qpos[self.info[f"{side}_hand_q"]] = kin.SHAPES[shape]

    def arm_q(self):
        adr = np.concatenate([self.info["waist_q"], self.info["left_arm_q"], self.info["right_arm_q"]])
        return self.d.qpos[adr].copy()

    # -- stepping
    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.m, self.d)
            self._forces()
            if self.renderer is not None and self.d.time * self.fps >= len(self.frames):
                self.renderer.update_scene(self.d, camera="front")
                self.frames.append(self.renderer.render().copy())
            if self.viewer is not None and int(round(self.d.time / self.m.opt.timestep)) % 8 == 0:
                self.viewer.sync()
                lag = self.d.time - (time.time() - self.wall0)
                if lag > 0:
                    time.sleep(lag)

    def _forces(self):
        f6 = np.zeros(6)
        tot = {s: 0.0 for s in star1.SIDES}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.box_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.box_geom else g1
            for s in star1.SIDES:
                if other in self.hand_geoms[s]:
                    mujoco.mj_contactForce(self.m, self.d, i, f6)
                    tot[s] += f6[0]
        for s in star1.SIDES:
            self.fmax[s] = max(self.fmax[s], tot[s])

    def move(self, q_to, dur, shape=None):
        """Smooth joint-space move to q_to in dur seconds; hand shape set at the start."""
        if shape:
            for s in star1.SIDES:
                self._set_shape(s, shape)
        q0 = self.d.ctrl[np.concatenate([self.info["waist_act"], self.info["left_arm_act"], self.info["right_arm_act"]])].copy()
        n = max(1, int(round(dur / self.m.opt.timestep)))
        for k in range(1, n + 1):
            u = k / n
            u = u * u * (3 - 2 * u)                      # smoothstep
            self._set_arm_q(q0 + (q_to - q0) * u)
            self.step()

    def settle(self, t=0.5):
        self.step(int(t / self.m.opt.timestep))

    # -- the task
    def run(self):
        print(f"box {self.box.size[2] * 100:.0f} x {self.box.size[0] * 100:.0f} x {self.box.size[1] * 100:.0f} cm, "
              f"{self.box.mass:.2f} kg, label starts {self.label0}" + (f"  ({self.box.note})" if self.box.note else ""))
        self.settle(0.5)
        log = []
        for it in range(MAX_FLIPS + 1):
            st = flip.box_state(self.m, self.d, self.box)
            err = boxes.label_up_error_deg(self.m, self.d, self.box)
            if err < LABEL_OK_DEG:
                print(f"label up (off by {err:.1f} deg) after {len(log)} flip(s)")
                return True, log, err
            if it == MAX_FLIPS:
                break
            if st.label == "side":
                print("label on a side face: the box must be turned square first (not part of this step)")
                return False, log, err
            t = time.time()
            plans, seq, why = flip.plan_sequence(self.planner, st)
            if plans is None:
                print(f"state {st.label}, a {st.a:.2f} b {st.b:.2f}: no flip plan -> {why}")
                return False, log, err
            p = plans[0]
            dname = "away (lật ngửa)" if p.s > 0 else "toward (lật về)"
            print(f"flip {len(log) + 1}: label {st.label} -> {dname}, mode {p.mode}, planned in {time.time() - t:.1f} s"
                  f" (sequence {seq})")
            self.fmax = {s: 0.0 for s in star1.SIDES}
            for w in p.waypoints:
                self.move(w.q, w.dur, shape=w.shape)
            for s in star1.SIDES:
                self._set_shape(s, "rest")
            self.move(self.q_ready, 1.2)
            self.settle(0.4)
            log.append(dict(s=p.s, mode=p.mode, fmax=dict(self.fmax)))
            print(f"   squeeze force max: left {self.fmax['left']:.0f} N, right {self.fmax['right']:.0f} N")
        err = boxes.label_up_error_deg(self.m, self.d, self.box)
        print(f"gave up after {len(log)} flips, label off by {err:.0f} deg")
        return False, log, err

    def save_video(self):
        if not self.video or not self.frames:
            return
        import imageio_ffmpeg
        h, w = self.frames[0].shape[:2]
        wr = imageio_ffmpeg.write_frames(self.video, (w, h), fps=self.fps, quality=7)
        wr.send(None)
        for f in self.frames:
            wr.send(np.ascontiguousarray(f))
        wr.close()
        print(f"video: {self.video} ({len(self.frames) / self.fps:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", choices=["top", "front", "back", "bottom"])
    ap.add_argument("--near", type=float, default=NEAR)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--video")
    args = ap.parse_args()
    if args.headless or args.video:
        sim = Sim(args.seed, args.label, args.near, video=args.video)
        sim.run()
        sim.save_video()
        return
    from mujoco import viewer
    sim = Sim(args.seed, args.label, args.near)
    with viewer.launch_passive(sim.m, sim.d) as v:
        v.cam.lookat[:] = [0.45, 0.0, star1.TABLE_TOP + 0.1]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.0, 150, -20
        sim.viewer = v
        sim.wall0 = time.time()
        sim.run()
        while v.is_running():
            sim.step(10)


if __name__ == "__main__":
    main()
