"""Interactive pick and place in MuJoCo: the H1-2 right arm (cuRobo) + the Inspire hand (grasp bank).

    python robot_sim/pick_place.py                                  # beer_can
    python robot_sim/pick_place.py --object coca_can + rubik        # several objects
    python robot_sim/pick_place.py --object beer_can --test         # no viewer: scripted placements

Every object has a GHOST next to it: a see-through copy with the same shape, mass and physics that
touches only the table (not the robot, not the objects, not other ghosts).  Where the ghost lies, and
how (resting pose and turn), is that object's goal.  In the viewer, drag the objects AND the ghosts:
double-click selects, Ctrl + right mouse button drags, Ctrl + left turns.  When an object or its
ghost has been moved and both lie still, the robot moves the object onto its ghost.  An object lying
inside its ghost: the first double-click selects the object, the next one (same place) the ghost.
Top left: red lines when something is wrong (out of reach, not lying still, no path), under them
what the robot is doing.

Who does what:
  main thread     MuJoCo physics in real time, the viewer, the state machine; the fingers follow the
                  grasp bank's law (guarded close, then the planned squeeze torques); the arm's
                  position servos follow the planned joint trajectories
  planner thread  cuRobo, started ONCE (GPU warm-up ~30-60 s; per object a reach map the first time,
                  then read from robot_sim/cache/).  Per job (~1 s):
                    1. batched IK: which grasps of the bank (transition: object's pose -> ghost's
                       pose) reach the object (any of its symmetric copies), a pre-grasp pose along
                       an allowed approach direction, the lift, and the ghost's pose (any symmetric
                       copy of it)
                    2. for the best of them, the trajectories: side pose -> pre-grasp, the straight
                       approach, the straight lift, the carry (the object attached to the hand as
                       spheres) to above the goal, the straight lowering, the straight retreat, back
  Out of reach = the reach map (IK over the table, made once per object) has no grasp reaching the
  object (or its ghost) there: then nothing is computed.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import queue
import re
import sys
import threading
import time
import traceback

import numpy as np

os.environ.setdefault("TQDM_DISABLE", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, os.path.join(HERE, "curobo_cfg"), os.path.join(ROOT, "grasp_bank")):
    sys.path.insert(0, _p)
import mujoco  # noqa: E402

import h1_2_inspire as HI  # noqa: E402
import make_config as MC  # noqa: E402
import reachability as RB  # noqa: E402
from core import objects as ob  # noqa: E402
from core import sim as BS  # noqa: E402
from core.candidates import APPROACH  # noqa: E402
from core.torch_geom import FINGER_BODIES, FINGERS  # noqa: E402

OBJECTS = ["beer_can"]           # default for --object
START_POSE_NAME = "đứng"         # objects and ghosts start in this resting pose (poses.json name) if it exists
TABLE_TOP = 1.00                 # world [m]; robot_sim/README.md: why 1 m
TABLE_X = (0.20, 1.00)           # world x of the table's front and back edges (pelvis at x = 0)
TABLE_Y = (-0.55, 0.45)          # right and left edges
START_OBJ_X, START_GHOST_X = 0.46, 0.31   # start: objects in a row, each ghost in front of its object
START_Y0, START_DY = -0.42, 0.17          # ... from the right, this far apart
SIDE = dict(HI.HANG, right_shoulder_roll_joint=-0.30)   # arm a little out: the open 'C' clears the hip
DT = BS.DT
LIFT = 0.10                      # straight up after closing [m]
ABOVE = 0.10                     # the carry ends this high above the goal, then straight down
APPROACH_LEN = BS.APPROACH_LEN   # straight approach / retreat [m]
DROP = 0.005                     # the object is let go this high above the table (bank: + 5 mm)
TIME_SCALE = 1.6                 # cuRobo's time-optimal trajectories, slowed down
MIN_T = dict(approach=0.8, lift=0.8, lower=1.0, retreat=0.6)   # bank's phase durations [s]
A_MAX = 2.0                      # peak acceleration of the carried object's centre of mass [m/s^2] (bank)
G = 24                           # goal set size (symmetric copies)
MAP_STEP, MAP_YAWS, MAP_RADIUS, MAP_COPIES = 0.02, 8, 0.70, 8
SETTLE_T = 0.5                   # an object / ghost counts as put down after lying still this long [s]
MOVED = 0.015                    # ... at least this far from where the robot last saw it [m]
TURNED = 0.15                    # ... or turned this much [rad] (up to symmetry)
AT_GOAL = (0.02, 0.20)           # object on its ghost: centres this close [m], turned this little [rad]
DONE_OK = (0.03, 0.25)           # after placing: success if within this
GHOST_BIT = 4                    # collision bit of the ghosts: only the table and the floor accept it
CACHE = os.path.join(HERE, "cache")
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
V_APP = {n: np.asarray(v, float) / np.linalg.norm(v) for n, v in APPROACH.items()}
READY_TEXT = ("Sẵn sàng — kéo vật hoặc bóng của nó (double-click chọn, Ctrl + chuột phải kéo, Ctrl + chuột trái "
              "xoay)")


# ------------------------------------------------------------------------------------- helpers
def rot_z(a):
    return ob.rot([0, 0, 1.0], a)


def quat(R):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
    return q


def mat(q):
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, float))
    return R.reshape(3, 3)


def rest_place(o, down, x, y, yaw):
    """Object -> world (R, p) resting on the table on `down` (object frame), com above (x, y)."""
    down = np.asarray(down, float) / np.linalg.norm(down)
    R = rot_z(yaw) @ ob.rest_rotation(down)
    h = float(((o.hull_pts - o.com) @ down).max())
    return R, np.array([x, y, TABLE_TOP + h]) - R @ o.com


def sym_residual(o, R1, R2):
    """How far [rad] R1^T R2 is from a symmetry of the object (0: the same physical pose)."""
    D = R1.T @ R2
    a = np.asarray(o.symmetry.continuous[0], float) if o.symmetry.continuous else None
    best = math.pi
    for g in o.symmetry.discrete_group():
        E = D @ g.T
        r = math.acos(np.clip((E @ a) @ a, -1, 1)) if a is not None else \
            math.acos(np.clip((np.trace(E) - 1) / 2, -1, 1))
        best = min(best, r)
    return best


def pose_class(o, R, com):
    """Resting pose id of the object lying still on the table at (R, com), else None."""
    if not (TABLE_X[0] < com[0] < TABLE_X[1] and TABLE_Y[0] < com[1] < TABLE_Y[1]):
        return None
    d = R.T @ np.array([0, 0, -1.0])
    for p in o.poses:
        down = np.asarray(p["down"], float)
        h = float(((o.hull_pts - o.com) @ down).max())
        if o.symmetry.same_direction(d, down, 0.12) and abs(com[2] - TABLE_TOP - h) < 0.012:
            return p["id"]
    return None


def candidates(B, i, j):
    """Grasp ids of the bank for transition i -> j: main list in rank order, then the reserve."""
    out = [e["grasp"] for e in B["transitions"].get(f"{i}>{j}", [])]
    out += [e["grasp"] for e in B["reserve"] if e["transition"] == f"{i}>{j}" and e["grasp"] not in out]
    return out


def grasps_with_pose(B, p):
    """Grasp ids used with resting pose p, to pick it up or to put it down."""
    out = []
    for e in [x for v in B["transitions"].values() for x in v] + B["reserve"]:
        i, j = e["transition"].split(">")
        if str(p) in (i, j) and e["grasp"] not in out:
            out.append(e["grasp"])
    return out


def parse_objects(tokens):
    names = [n for t in tokens for n in re.split(r"[+,\s]+", t) if n]
    out = []
    for n in names:
        if n not in out:
            out.append(n)
    return out


# ------------------------------------------------------------------------------------- scene
class World:
    """The MuJoCo scene: robot (h1_2_inspire), table, the objects (free bodies) and their ghosts
    (free bodies touching only the table and the floor).  The hand motors and frictions are those
    of the grasp bank's simulation (core/sim.py)."""

    def __init__(self, objs):
        self.objs = objs                                  # list of ob.load() objects
        n = len(objs)
        start = []
        for k, o in enumerate(objs):
            down = next((p for p in o.poses if p.get("name") == START_POSE_NAME), o.poses[0])["down"]
            y = START_Y0 + START_DY * k
            start.append((rest_place(o, down, START_OBJ_X, y, 0.0), rest_place(o, down, START_GHOST_X, y, 0.0)))

        def add_free(spec, k, o, name, pose, ghost):
            R, p = pose
            b = spec.worldbody.add_body(name=name, pos=p, quat=quat(R))
            b.add_freejoint(name=name + "_free")
            b.explicitinertial = True
            b.mass = float(o.mass)
            b.ipos = o.com
            I = o.inertia
            b.fullinertia = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
            for c in range(self._nparts[k]):
                g = b.add_geom(name=f"{name}_c{c}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"o{k}_c{c}", group=3,
                               rgba=[0.8, 0.3, 0.3, 0.4])
                g.condim = 4
                g.friction = [BS.MU_OBJ, 0.02, 0.001]
                g.solref = [0.004, 1.0]
                g.solimp = [0.95, 0.99, 0.001, 0.5, 2.0]
                if ghost:
                    g.contype, g.conaffinity = GHOST_BIT, 0
            rgba = list(o.info.get("rgba", [0.8, 0.8, 0.85, 1.0]))
            if ghost:
                rgba = [min(1.0, 0.5 * x + 0.5) for x in rgba[:3]] + [0.35]
            gv = b.add_geom(name=f"{name}_vis", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"o{k}_vis", contype=0,
                            conaffinity=0, group=2, rgba=rgba)
            gv.density = 0

        def extra(spec):
            spec.option.timestep = DT
            w = spec.worldbody
            c = [(TABLE_X[0] + TABLE_X[1]) / 2, (TABLE_Y[0] + TABLE_Y[1]) / 2, TABLE_TOP / 2]
            hs = [(TABLE_X[1] - TABLE_X[0]) / 2, (TABLE_Y[1] - TABLE_Y[0]) / 2, TABLE_TOP / 2]
            tg = w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=c, size=hs, rgba=[0.62, 0.52, 0.40, 1])
            tg.friction = [BS.MU_OBJ, 0.01, 0.001]
            tg.conaffinity = 1 | GHOST_BIT
            for g in spec.geoms:
                if g.name == "floor":
                    g.conaffinity = g.conaffinity | GHOST_BIT
            self._nparts = []
            for k, o in enumerate(objs):
                files = sorted(glob.glob(os.path.join(o.folder, "model_collision_*.obj"))) or \
                    [os.path.join(o.folder, "model.obj")]
                for c, f in enumerate(files):
                    spec.add_mesh(name=f"o{k}_c{c}", file=f)
                spec.add_mesh(name=f"o{k}_vis", file=os.path.join(o.folder, "model.obj"))
                self._nparts.append(len(files))
                add_free(spec, k, o, f"obj{k}", start[k][0], False)
                add_free(spec, k, o, f"ghost{k}", start[k][1], True)
            # finger motors as in the bank's simulation: torque = clip(KP (target - q), +-limit)
            for a in list(spec.actuators):
                if a.name.startswith(HI.HAND_PREFIX):
                    spec.delete(a)
            for j in HI.HAND_DRIVEN:
                a = spec.add_actuator(name=HI.HAND_PREFIX + j, target=HI.HAND_PREFIX + j,
                                      trntype=mujoco.mjtTrn.mjTRN_JOINT)
                a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
                a.ctrlrange = [-BS.TLIM, BS.TLIM]

        m, d, I = HI.build(extra=extra)
        self.m, self.d, self.I = m, d, I
        self.body = {}                                    # ("obj"|"ghost", k) -> body id
        self.qadr, self.vadr = {}, {}
        for k in range(n):
            for kind in ("obj", "ghost"):
                b = m.body(f"{kind}{k}").id
                jn = m.joint(f"{kind}{k}_free").id
                self.body[kind, k] = b
                self.qadr[kind, k], self.vadr[kind, k] = m.jnt_qposadr[jn], m.jnt_dofadr[jn]
        self.who = {b: key for key, b in self.body.items()}   # body id -> ("obj"|"ghost", k)
        self.table = m.geom("table").id
        self.obj_geoms = {g: m.geom_bodyid[g] for g in range(m.ngeom)
                          if m.geom_bodyid[g] in self.who and self.who[m.geom_bodyid[g]][0] == "obj" and m.geom_contype[g]}
        self.finger_of = {m.body(HI.HAND_PREFIX + b).id: f for f, bl in FINGER_BODIES.items() for b in bl}
        self.finger_of[m.body(HI.HAND_PREFIX + "thumb_proximal_base").id] = "thumb"
        hand = {b for b in range(m.nbody) if m.body(b).name.startswith(HI.HAND_PREFIX)}
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in hand and (m.geom_contype[g] or m.geom_conaffinity[g]):
                m.geom_friction[g, 0] = BS.MU_FINGER if m.geom_bodyid[g] in self.finger_of else BS.MU_PALM
        self.pel = d.xpos[m.body("pelvis").id].copy()
        self.R_H_hb = MC.quat_mat(MC.Q_HB_IN_H)
        mujoco.mj_forward(m, d)

    def pose(self, kind, k):
        b = self.body[kind, k]
        return self.d.xmat[b].reshape(3, 3).copy(), self.d.xpos[b].copy()

    def com(self, kind, k):
        R, p = self.pose(kind, k)
        return p + R @ self.objs[k].com

    def speed(self, kind, k):
        v = self.d.qvel[self.vadr[kind, k]:self.vadr[kind, k] + 6]
        return float(np.linalg.norm(v[:3])), float(np.linalg.norm(v[3:]))

    def set_pose(self, kind, k, R, p):
        a, v = self.qadr[kind, k], self.vadr[kind, k]
        self.d.qpos[a:a + 7] = np.r_[p, quat(R)]
        self.d.qvel[v:v + 6] = 0
        mujoco.mj_forward(self.m, self.d)

    def contacts(self, k):
        """Fingers touching object k; whether it touches the table."""
        m, d = self.m, self.d
        ob_body = self.body["obj", k]
        fingers, table = set(), False
        for c in range(d.ncon):
            g1, g2 = d.contact[c].geom1, d.contact[c].geom2
            if self.obj_geoms.get(g1) == ob_body:
                other = g2
            elif self.obj_geoms.get(g2) == ob_body:
                other = g1
            else:
                continue
            if other == self.table:
                table = True
            f = self.finger_of.get(m.geom_bodyid[other])
            if f:
                fingers.add(f)
        return fingers, table

    def hand_frame(self):
        hb = self.I["hand_base"]
        return self.d.xmat[hb].reshape(3, 3) @ self.R_H_hb.T, self.d.xpos[hb].copy()

    def arm_q(self):
        return self.d.qpos[self.I["arm_q"]].copy()


class Fingers:
    """The grasp bank's finger law (core/sim.py): preshape, guarded close + squeeze, hold, open."""

    def __init__(self, w):
        self.w = w
        self.mode = "relax"
        self.u_pre = np.zeros(6)
        self.target, self.lim = np.zeros(6), np.full(6, BS.TLIM)

    def relax(self):
        self.mode, self.target, self.lim = "relax", np.zeros(6), np.full(6, BS.TLIM)

    def preshape(self, u_pre):
        self.u_pre = np.asarray(u_pre, float)
        self.mode, self.target, self.lim = "pre", self.u_pre.copy(), np.full(6, BS.TLIM)

    def close(self, t, k, plan, i, j):
        self.mode, self.t0, self.obj = "close", t, k
        self.u_c = np.asarray(plan["u_contact"], float)
        self.tau = np.asarray(plan["transitions"][f"{i}>{j}"]["tau"], float)
        self.u_cap = np.minimum(np.asarray(plan["poses"][str(i)].get("u_limit", BS.H.U_HI), float),
                                np.asarray(plan["poses"][str(j)].get("u_limit", BS.H.U_HI), float))
        self.active = list(plan["fingers"])
        self.touched, self.q_touch = {f: None for f in self.active}, {}
        self.target = self.u_pre.copy()

    def step(self, t, k):
        d, I = self.w.d, self.w.I
        q = d.qpos[I["hand_q"]]
        if self.mode == "close":
            cont = self.w.contacts(self.obj)[0] if k % 2 == 0 else None
            T_close = BS._T["close"][1] - BS._T["close"][0]
            s = BS._mj((t - self.t0) / T_close)
            for f in FINGERS:
                jx = BS.ACT[f]
                if f not in self.active:
                    self.target[jx], self.lim[jx] = self.u_pre[jx], BS.TLIM
                    continue
                if self.touched[f] is None and cont is not None and f in cont:
                    self.touched[f], self.q_touch[f] = t, q[jx]
                if self.touched[f] is None:
                    if t - self.t0 <= T_close:
                        self.target[jx] = min(self.u_cap[jx], self.u_pre[jx] + s * (self.u_c[jx] - self.u_pre[jx]))
                    else:
                        self.target[jx] = min(self.u_cap[jx], self.target[jx] + 0.5 * DT)
                    self.lim[jx] = BS.TLIM
                else:
                    self.target[jx] = min(self.u_cap[jx], self.q_touch[f] + 0.4)
                    self.lim[jx] = max(0.02, self.tau[jx] * min(1.0, (t - self.touched[f]) / BS.SQUEEZE_RAMP))
            self.target[5], self.lim[5] = self.u_pre[5], BS.TLIM
        d.ctrl[I["hand_act"]] = np.clip(BS.KP * (self.target - q), -self.lim, self.lim)


# ------------------------------------------------------------------------------------- planner
class Brain(threading.Thread):
    """Everything cuRobo, in its own thread: requests in `req`, results in `res`."""

    def __init__(self, app):
        super().__init__(daemon=True)
        self.app = app
        self.objs, self.banks = app.objs, app.banks
        self.req, self.res = queue.Queue(), queue.Queue()
        self.ready, self.fatal, self.maps = False, None, {}

    def say(self, s):
        self.app.status = s
        print("  [cuRobo]", s, flush=True)

    def run(self):
        try:
            self._init()
        except Exception as e:                                   # noqa: BLE001
            traceback.print_exc()
            self.fatal = f"Khởi động cuRobo lỗi: {e}"
            return
        self.ready = True
        while True:
            kind, a = self.req.get()
            t0 = time.time()
            try:
                out = self._pick(a) if kind == "pick" else self._home(a)
            except Exception as e:                               # noqa: BLE001
                traceback.print_exc()
                out = dict(ok=False, why=f"lỗi khi tính: {e}")
            self._clean()
            out.update(kind=kind, req_id=a["id"], t_plan=time.time() - t0)
            self.res.put(out)

    # ---------------------------------------------------------------- start-up
    def _init(self):
        import torch
        import yaml
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.scene import Mesh
        from curobo.types import GoalToolPose, JointState, Pose
        self.torch, self.JS, self.Pose, self.GTP = torch, JointState, Pose, GoalToolPose
        w = self.app.w
        self.pel = w.pel
        t0 = time.time()
        self.say("Đang khởi động cuRobo (làm nóng GPU, chỉ lúc mở chương trình, ~30–60 s)…")
        with open(MC.OUT_YML) as f:
            robot = yaml.safe_load(f)
        self.hand_links = [n for n in robot["robot_cfg"]["kinematics"]["collision_link_names"] if n.startswith("R_")]
        tc = np.array([(TABLE_X[0] + TABLE_X[1]) / 2, (TABLE_Y[0] + TABLE_Y[1]) / 2, TABLE_TOP / 2]) - self.pel
        table = {"dims": [TABLE_X[1] - TABLE_X[0], TABLE_Y[1] - TABLE_Y[0], TABLE_TOP], "pose": tc.tolist() + [1, 0, 0, 0]}
        cub = {"table": table}
        self.box_c = []
        for k, o in enumerate(self.objs):
            lo, hi = o.hull_pts.min(0), o.hull_pts.max(0)
            self.box_c.append((lo + hi) / 2)
            R0, p0 = w.pose("obj", k)
            cub[f"obj{k}"] = {"dims": (hi - lo).tolist(), "pose": self._pose7(R0, p0 + R0 @ self.box_c[k])}
        self.pl = MotionPlanner(MotionPlannerCfg.create(robot=robot, scene_model={"cuboid": cub}, max_goalset=G,
                                                        collision_cache={"cuboid": len(cub) + 1}))
        self.pl.warmup(enable_graph=True, num_warmup_iterations=3)
        self.cc = self.pl.scene_collision_checker
        self.ik = RB.IK(robot, {"cuboid": {"table": table}}, G)
        self.spheres = [self.pl.attachment_manager.fit_spheres(
            [Mesh(name=f"obj{k}", file_path=os.path.join(o.folder, "model.obj"), pose=[0, 0, 0, 1, 0, 0, 0])],
            num_spheres=24) for k, o in enumerate(self.objs)]
        self.q_side = np.array([SIDE[j] for j in HI.RIGHT_ARM])
        self._warm_paths()
        print(f"  [cuRobo] khởi động xong sau {time.time() - t0:.0f} s", flush=True)
        for k in range(len(self.objs)):
            self.maps[k] = self._reach_map(k)
        self._dry_runs()
        self.say(READY_TEXT)

    def _dry_runs(self):
        """One real job per object (its start place -> its ghost's start place), result thrown away:
        the first real job otherwise takes several seconds more (cuRobo's first runs on such data)."""
        t0, w = time.time(), self.app.w
        self.say("Chạy thử một lần cho mỗi vật (chỉ lúc mở chương trình)…")
        for k, o in enumerate(self.objs):
            R, p = w.pose("obj", k)
            Rg, pg = w.pose("ghost", k)
            i = pose_class(o, R, p + R @ o.com)
            j = pose_class(o, Rg, pg + Rg @ o.com)
            if i is None or j is None:
                continue
            a = dict(k=k, R=R, p=p, pose=i, goal=dict(pose=j, R=Rg, com=pg + Rg @ o.com),
                     start_q=self.q_side, all=[w.pose("obj", m) for m in range(len(self.objs))])
            try:
                self._pick(a)
            finally:
                self._clean()
        print(f"  [cuRobo] chạy thử xong sau {time.time() - t0:.1f} s", flush=True)

    def _warm_paths(self):
        """First call of each planning path compiles / captures CUDA graphs: do it now."""
        pl = self.pl
        q = self.torch.tensor([[-0.6, -0.2, 0.0, 0.3, 0.0, 0.0, 0.0]], device="cuda", dtype=self.torch.float32)
        tp = pl.compute_kinematics(self.JS.from_position(q, joint_names=pl.joint_names)).tool_poses.get_link_pose(MC.TOOL)
        R, p = mat(tp.quaternion.reshape(4).cpu().numpy()), tp.position.reshape(3).cpu().numpy() + self.pel
        r = pl.plan_pose(self._goal(R, p), self._js(self.q_side), max_attempts=2)
        q1 = self._end(r) if self._ok(r) else q.cpu().numpy()[0]
        pl.plan_pose_waypoints(self._goal(R, p - [0, 0, 0.05]), self._js(q1), path_tolerance=(0.01, math.radians(5)),
                               final_tolerance=(0.003, 0.05), max_attempts=2)
        pl.plan_cspace(self._js(self.q_side), self._js(q1), max_attempts=2)
        pl.plan_pose(self._goalset([(R, p)] * G), self._js(self.q_side), max_attempts=2)
        for c in range(5):                         # batched IK (the reach map may come from the cache)
            self.ik_sets([[(R, p + [0.01 * c, 0.002 * g, 0]) for g in range(G)]] * (3 + 20 * c))
        for k in range(len(self.objs)):            # carrying: the object attached as spheres
            pl.attachment_manager.update(self.spheres[k], self._js(q1), "attached_object",
                                         world_objects_pose_offset=self._pose(R, p - [0, 0, 0.1]))
            pl.plan_pose(self._goal(R, p + [0, 0, 0.03]), self._js(q1), max_attempts=2)
            pl.attachment_manager.detach("attached_object")

    # ---------------------------------------------------------------- reach map
    def _map_yaws(self, o, down):
        """Turns about the vertical for the map, one per physically different pose."""
        out = []
        for a in np.arange(MAP_YAWS) * 2 * math.pi / MAP_YAWS:
            R = rest_place(o, down, 0, 0, a)[0]
            if not any(sym_residual(o, R, rest_place(o, down, 0, 0, b)[0]) < 1e-3 for b in out):
                out.append(a)
        return np.array(out)

    def _reach_map(self, k):
        """Per resting pose: is any grasp's hand pose (of the transitions from or to that pose)
        reachable with the object resting at (x, y, turn)?  Used for the object and its ghost."""
        o, B = self.objs[k], self.banks[k]
        with open(os.path.join(ROOT, "grasp_bank", "bank", o.name, "bank.json"), "rb") as f:
            hsh = hashlib.sha1(f.read())
        with open(MC.OUT_YML, "rb") as f:
            hsh.update(f.read())
        hsh.update(json.dumps(["v2", TABLE_TOP, TABLE_X, TABLE_Y, MAP_STEP, MAP_YAWS, MAP_RADIUS, MAP_COPIES,
                               [np.asarray(p["down"], float).round(6).tolist() for p in o.poses]]).encode())
        path = os.path.join(CACHE, f"reach_{o.name}_{hsh.hexdigest()[:12]}.npz")
        xs = np.arange(TABLE_X[0] + 0.02, TABLE_X[1] - 0.01, MAP_STEP)
        ys = np.arange(TABLE_Y[0] + 0.02, TABLE_Y[1] - 0.01, MAP_STEP)
        if os.path.exists(path):
            z = np.load(path)
            print(f"  [cuRobo] bản đồ tầm với {o.name}:", os.path.relpath(path, ROOT), flush=True)
            return dict(xs=xs, ys=ys, reach={int(n[1:]): z[n] for n in z.files if n.startswith("p")},
                        yaws={int(n[1:]): z[n] for n in z.files if n.startswith("y")})
        m, d = self.app.w.m, self.app.w.d
        sh = d.xpos[m.body("right_shoulder_pitch_link").id][:2]
        sets, refs, yaws = [], [], {}
        for p in o.poses:
            i = p["id"]
            gids = grasps_with_pose(B, i)
            if not gids:
                continue
            down = np.asarray(p["down"], float)
            yaws[i] = self._map_yaws(o, down)
            for iy, y in enumerate(ys):
                for ix, x in enumerate(xs):
                    if np.hypot(x - sh[0], y - sh[1]) > MAP_RADIUS:
                        continue
                    for ia, a in enumerate(yaws[i]):
                        R_w, p_w = rest_place(o, down, x, y, a)
                        goals = []
                        for gid in gids:
                            t = self.pick_targets(k, B["grasps"][gid], i, R_w, p_w)
                            if len(t) > MAP_COPIES:
                                t = t[::int(math.ceil(len(t) / MAP_COPIES))]
                            goals += [(x_["R"], x_["p"]) for x_ in t]
                        for c in range(0, len(goals), G):
                            sets.append(goals[c:c + G])
                            refs.append((i, iy, ix, ia))
        t0 = time.time()
        shown = [-1]

        def prog(f):
            self.app.status = (f"Đang tạo bản đồ tầm với cho {o.name} (chỉ lần đầu, {len(sets)} bài IK): {f * 100:.0f}% "
                               f"— còn ~{(time.time() - t0) / max(f, 1e-3) * (1 - f):.0f} s")
            if int(f * 10) != shown[0]:
                shown[0] = int(f * 10)
                print("  [cuRobo]", self.app.status, flush=True)
        ok, _, _ = self.ik_sets(sets, prog) if sets else ([], None, None)
        reach = {i: np.zeros((len(ys), len(xs), len(yaws[i])), bool) for i in yaws}
        for c, (i, iy, ix, ia) in enumerate(refs):
            reach[i][iy, ix, ia] |= bool(ok[c])
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path, **{f"p{i}": v for i, v in reach.items()}, **{f"y{i}": v for i, v in yaws.items()})
        print(f"  [cuRobo] bản đồ tầm với {o.name}: {len(sets)} bài IK trong {time.time() - t0:.0f} s → "
              f"{os.path.relpath(path, ROOT)}", flush=True)
        return dict(xs=xs, ys=ys, reach=reach, yaws=yaws)

    def reachable(self, k, i, R, com):
        """Map lookup (main thread, no GPU): the nearest cell and turn."""
        mp, o = self.maps.get(k), self.objs[k]
        if mp is None or i not in mp["reach"]:
            return False
        ix = int(round((com[0] - mp["xs"][0]) / MAP_STEP))
        iy = int(round((com[1] - mp["ys"][0]) / MAP_STEP))
        if not (0 <= ix < len(mp["xs"]) and 0 <= iy < len(mp["ys"])):
            return False
        ys = mp["yaws"][i]
        down = next(p for p in o.poses if p["id"] == i)["down"]
        ia = 0 if len(ys) == 1 else int(np.argmin([sym_residual(o, R, rest_place(o, down, 0, 0, a)[0]) for a in ys]))
        return bool(mp["reach"][i][iy, ix, ia])

    # ---------------------------------------------------------------- targets
    def pick_targets(self, k, plan, i, R_w, p_w):
        """The grasp's symmetric copies valid for the object at (R_w, p_w) (reachability.py)."""
        o = self.objs[k]
        down_i = np.asarray(plan["poses"][str(i)]["down"], float)
        d = R_w.T @ np.array([0.0, 0.0, -1.0])
        Rh, th = np.asarray(plan["R"], float), np.asarray(plan["t"], float)
        out = []
        for S in RB.symmetry_maps(o, d, down_i):
            Rc, tc = S.T @ Rh, S.T @ (th - o.com) + o.com
            out.append(dict(S=S, Rc=Rc, tc=tc, R=R_w @ Rc, p=R_w @ tc + p_w))
        return out

    def place_targets(self, k, plan, j, S, Rc, tc, goal, dz=0.0):
        """Hand poses with the object (held as Rc, tc) resting like its ghost (goal: R, com), in pose j
        as the grasp was tested; every symmetric copy of the ghost's pose; raised by dz."""
        o = self.objs[k]
        dj = S.T @ np.asarray(plan["poses"][str(j)]["down"], float)
        Rg, cg = goal["R"], goal["com"]
        dg = Rg.T @ np.array([0.0, 0.0, -1.0])
        out = []
        for h in RB.symmetry_maps(o, dj, dg, tol_deg=8.0):          # h dj = dg: Rg h is the same pose
            M = (Rg @ h) @ ob.rest_rotation(dj).T                   # = a turn about the vertical
            Ro, po = rest_place(o, dj, cg[0], cg[1], math.atan2(M[1, 0], M[0, 0]))
            out.append(dict(Ro=Ro, po=po, R=Ro @ Rc, p=Ro @ tc + po + np.array([0, 0, dz])))
        return out[:G]

    def ik_sets(self, sets, progress=None):
        n = len(sets)
        P, Q = np.zeros((n, G, 3)), np.zeros((n, G, 4))
        for c, s in enumerate(sets):
            for gi in range(G):
                R, p = s[gi % len(s)]
                P[c, gi], Q[c, gi] = p - self.pel, quat(R)
        ok, js, gi = self.ik.solve(P, Q, progress)
        return ok, js, np.array([gi[c] % len(sets[c]) for c in range(n)])

    # ---------------------------------------------------------------- cuRobo plumbing
    def _pose7(self, R, p):
        return (np.asarray(p) - self.pel).tolist() + quat(R).tolist()

    def _pose(self, R, p):
        t = self.torch
        return self.Pose(position=t.tensor(np.array([np.asarray(p) - self.pel]), device="cuda", dtype=t.float32),
                         quaternion=t.tensor(np.array([quat(R)]), device="cuda", dtype=t.float32))

    def _goal(self, R, p):
        return self.GTP.from_poses({MC.TOOL: self._pose(R, p)})

    def _goalset(self, poses):
        t = self.torch
        P = t.tensor(np.array([p - self.pel for _, p in poses]), device="cuda", dtype=t.float32)
        Q = t.tensor(np.array([quat(R) for R, _ in poses]), device="cuda", dtype=t.float32)
        return self.GTP.from_poses({MC.TOOL: self.Pose(position=P, quaternion=Q)}, num_goalset=len(poses))

    def _js(self, q):
        t = self.torch
        return self.JS.from_position(t.tensor(np.array([np.asarray(q, float)]), device="cuda", dtype=t.float32),
                                     joint_names=self.pl.joint_names)

    @staticmethod
    def _ok(r):
        return r is not None and bool(r.success.reshape(-1)[0])

    def _traj(self, r):
        tr = r.get_interpolated_plan()
        names = list(tr.joint_names)
        pos = tr.position.reshape(-1, len(names))
        n = int(r.interpolated_last_tstep.reshape(-1)[0]) if getattr(r, "interpolated_last_tstep", None) is not None else len(pos)
        q = pos[:max(n, 2), [names.index(j) for j in HI.RIGHT_ARM]].cpu().numpy()
        dt = float(tr.dt.reshape(-1)[0]) if tr.dt is not None else 0.025
        return q, dt

    def _end(self, r):
        return self._traj(r)[0][-1]

    def _fk(self, q):
        t = self.torch
        st = self.pl.compute_kinematics(self.JS.from_position(t.tensor(np.atleast_2d(q), device="cuda", dtype=t.float32),
                                                              joint_names=self.pl.joint_names))
        tp = st.tool_poses.get_link_pose(MC.TOOL)
        P = tp.position.reshape(-1, 3).cpu().numpy() + self.pel
        Rs = np.array([mat(x) for x in tp.quaternion.reshape(-1, 4).cpu().numpy()])
        return Rs, P

    def _seg(self, r, name, min_T=0.0, com_H=None, **kw):
        """Joint trajectory segment, slowed down (TIME_SCALE, MIN_T, and while carrying: the object's
        centre of mass accelerates at most A_MAX)."""
        q, dt = self._traj(r)
        T = (len(q) - 1) * dt
        k = TIME_SCALE
        if com_H is not None and len(q) > 2:
            Rs, P = self._fk(q)
            C = P + np.einsum("nij,j->ni", Rs, com_H)
            a = np.linalg.norm(C[2:] - 2 * C[1:-1] + C[:-2], axis=1).max() / dt ** 2
            k = max(k, math.sqrt(a / A_MAX))
        if T > 0:
            k = max(k, min_T / T)
        return dict(kind="arm", name=name, q=q, dt=dt * k, **kw)

    def _object(self, k, R, p, enable):
        self.cc.update_obstacle_pose(f"obj{k}", self._pose(R, p + R @ self.box_c[k]))
        self.cc.enable_obstacle(f"obj{k}", enable)

    def _scene(self, a):
        """Every object where MuJoCo has it now, as an obstacle."""
        for k, (R, p) in enumerate(a["all"]):
            self._object(k, R, p, True)

    def _hand_links(self, enable):
        (self.pl.enable_link_collision if enable else self.pl.disable_link_collision)(self.hand_links)

    def _clean(self):
        if not self.ready:
            return
        self._hand_links(True)
        self.pl.attachment_manager.detach("attached_object")
        for k in range(len(self.objs)):
            self.cc.enable_obstacle(f"obj{k}", True)

    # ---------------------------------------------------------------- requests
    def _pick(self, a):
        k, i, j, goal = a["k"], a["pose"], a["goal"]["pose"], a["goal"]
        o, B = self.objs[k], self.banks[k]
        R_w, p_w = a["R"], a["p"]
        name_i, name_j = (next(p for p in o.poses if p["id"] == x)["name"] for x in (i, j))
        gids = candidates(B, i, j)
        if not gids:
            return dict(ok=False, why=f"ngân hàng {o.name} không có cách cầm {name_i} → {name_j}")
        # 1. which grasps reach the object (goal set = the grasp's symmetric copies)
        picks = [(g, self.pick_targets(k, B["grasps"][g], i, R_w, p_w)) for g in gids]
        picks = [(g, t) for g, t in picks if t]
        if not picks:
            return dict(ok=False, why=f"không khớp cách cầm nào của ngân hàng với tư thế {name_i}")
        t_ik = time.time()
        ok, _, idx = self.ik_sets([[(x["R"], x["p"]) for x in t] for _, t in picks])
        stage1 = [(g, t[idx[c]]) for c, (g, t) in enumerate(picks) if ok[c]]
        if not stage1:
            return dict(ok=False, why=f"không cách cầm nào của ngân hàng với tới {o.name} ở chỗ này")
        # 2. a pre-grasp pose along an allowed approach direction, the lift, the put-down pose (a
        #    symmetric copy of the ghost's pose: IK picks), then above that put-down pose
        sets, refs = [], []
        for g, c in stage1:
            plan = B["grasps"][g]
            for n in [n for n in BS.APPROACH_PREF if n in plan["poses"][str(i)]["approach"]][:2]:
                sets.append([(c["R"], c["p"] - c["R"] @ V_APP[n] * APPROACH_LEN)])
                refs.append((g, n))
            sets.append([(c["R"], c["p"] + [0, 0, LIFT])])
            refs.append((g, "lift"))
            c["put"] = self.place_targets(k, plan, j, c["S"], c["Rc"], c["tc"], goal, DROP)
            if c["put"]:
                sets.append([(x["R"], x["p"]) for x in c["put"]])
                refs.append((g, "put"))
        ok2, _, idx2 = self.ik_sets(sets)
        res2 = {r: (bool(ok2[c]), int(idx2[c])) for c, r in enumerate(refs)}
        stage2 = []
        for g, c in stage1:
            dirs = [r[1] for r in refs if r[0] == g and r[1] not in ("lift", "put") and res2[r][0]]
            if dirs and res2[(g, "lift")][0] and res2.get((g, "put"), (False,))[0]:
                c["x"] = c["put"][res2[(g, "put")][1]]
                stage2.append((g, c, dirs))
        ok3 = self.ik_sets([[(c["x"]["R"], c["x"]["p"] + [0, 0, ABOVE - DROP])] for _, c, _ in stage2])[0] \
            if stage2 else []
        options = [o_ for c, o_ in enumerate(stage2) if ok3[c]]
        if not options:
            return dict(ok=False, why=f"với tới {o.name} nhưng không có đường vào, nhấc lên hoặc đặt đúng như bóng")
        # 3. trajectories for the best grasp that works
        why, t0 = "", time.time()
        if os.environ.get("PP_DEBUG"):
            print(f"  [cuRobo] lọc IK {t0 - t_ik:.2f} s", flush=True)
        for g, c, dirs in options:
            for n in dirs:
                r = self._full(a, g, c, n)
                if r["ok"]:
                    r.update(grasp=g, approach=n, n_options=len(options))
                    return r
                why = r["why"]
            if time.time() - t0 > 6.0:
                break
        return dict(ok=False, why=f"không lập được quỹ đạo cho {o.name} ({why})")

    def _full(self, a, g, c, app_dir):
        pl = self.pl
        k, i, j = a["k"], a["pose"], a["goal"]["pose"]
        o, plan = self.objs[k], self.banks[k]["grasps"][g]
        R_w, p_w = a["R"], a["p"]
        wp = dict(path_tolerance=(0.01, math.radians(5)), final_tolerance=(0.003, 0.05), max_attempts=4)
        self._hand_links(True)
        self._scene(a)
        # A. to the pre-grasp pose (every object is an obstacle)
        pre_p = c["p"] - c["R"] @ V_APP[app_dir] * APPROACH_LEN
        r = pl.plan_pose(self._goal(c["R"], pre_p), self._js(a["start_q"]), max_attempts=4)
        if not self._ok(r):
            return dict(ok=False, why="không tới được điểm chờ")
        self._dbg('sA')
        sA = self._seg(r, "Đi tới điểm chờ trước vật", watch=True)
        # B. straight in: the hand goes around the object (bank checked hand vs object and table)
        self._object(k, R_w, p_w, False)
        self._hand_links(False)
        r = pl.plan_pose_waypoints(self._goal(c["R"], c["p"]), self._js(sA["q"][-1]), **wp)
        if not self._ok(r):
            return dict(ok=False, why="không đi thẳng vào được")
        self._dbg('sB')
        sB = self._seg(r, "Tiếp cận", MIN_T["approach"], watch=True, settle=0.3)
        # C. straight up
        r = pl.plan_pose_waypoints(self._goal(c["R"], c["p"] + [0, 0, LIFT]), self._js(sB["q"][-1]), **wp)
        if not self._ok(r):
            return dict(ok=False, why="không nhấc thẳng lên được")
        self._dbg('sC')
        sC = self._seg(r, "Nhấc lên", MIN_T["lift"], hold=True)
        # D. carry to above the put-down pose: the object attached to the hand as spheres
        self._hand_links(True)
        pl.attachment_manager.update(self.spheres[k], self._js(sC["q"][-1]), "attached_object",
                                     world_objects_pose_offset=self._pose(R_w, p_w + [0, 0, LIFT]))
        x = c["x"]
        put_p = x["p"]
        r = pl.plan_pose(self._goal(x["R"], put_p + [0, 0, ABOVE - DROP]), self._js(sC["q"][-1]), max_attempts=4)
        pl.attachment_manager.detach("attached_object")
        if not self._ok(r):
            return dict(ok=False, why="không mang tới đích được")
        com_H = c["Rc"].T @ (o.com - c["tc"])
        self._dbg('sD')
        sD = self._seg(r, "Mang tới đích", com_H=com_H, hold=True)
        # E. straight down (stops when the object touches the table)
        self._hand_links(False)
        r = pl.plan_pose_waypoints(self._goal(x["R"], put_p), self._js(sD["q"][-1]), **wp)
        if not self._ok(r):
            return dict(ok=False, why="không hạ thẳng xuống được")
        self._dbg('sE')
        sE = self._seg(r, "Hạ xuống", MIN_T["lower"], hold=True, guard=True)
        # F. straight out along an allowed direction of the goal pose
        sF = None
        for n in [n for n in BS.APPROACH_PREF if n in plan["poses"][str(j)]["approach"]]:
            r = pl.plan_pose_waypoints(self._goal(x["R"], put_p - x["R"] @ V_APP[n] * APPROACH_LEN),
                                       self._js(sE["q"][-1]), **wp)
            if self._ok(r):
                sF = self._seg(r, "Rút tay", MIN_T["retreat"])
                break
        if sF is None:
            return dict(ok=False, why="không rút tay ra được")
        # G. back to the side pose (the object now rests at its goal)
        self._hand_links(True)
        self._object(k, x["Ro"], x["po"], True)
        r = pl.plan_cspace(self._js(self.q_side), self._js(sF["q"][-1]), max_attempts=4)
        if not self._ok(r):
            return dict(ok=False, why="không về được điểm nghỉ")
        self._dbg('sG')
        sG = self._seg(r, "Về điểm nghỉ")
        segs = [sA, sB, dict(kind="hand", name="Khép ngón, siết", action="close",
                             T=BS._T["squeeze"][1] - BS._T["close"][0] + 0.1),
                sC, sD, sE, dict(kind="hand", name="Mở tay", action="open", T=0.5), sF, sG]
        return dict(ok=True, segs=segs, pose=i, place=x)

    def _dbg(self, what):
        if os.environ.get("PP_DEBUG"):
            now = time.time()
            print(f"  [cuRobo]   {what} {now - getattr(self, '_t_dbg', now):.2f} s", flush=True)
            self._t_dbg = now

    def _home(self, a):
        """Back to the side pose from wherever the arm is (after an abort)."""
        self._hand_links(True)
        self._scene(a)
        self._object(a["k"], a["R"], a["p"], False)
        r = self.pl.plan_cspace(self._js(self.q_side), self._js(a["start_q"]), max_attempts=6)
        if not self._ok(r):
            return dict(ok=False, why="không tìm được đường về điểm nghỉ")
        return dict(ok=True, segs=[self._seg(r, "Quay về điểm nghỉ")])


# ------------------------------------------------------------------------------------- app
def fixed_move(q0, q1, name, T=1.0):
    n = int(T / 0.02) + 1
    u = np.linspace(0, 1, n)
    s = (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)[:, None]
    return dict(kind="arm", name=name, q=np.asarray(q0) + s * (np.asarray(q1) - np.asarray(q0)), dt=0.02)


class App:
    """State machine: boot -> idle (watch objects and ghosts) -> planning -> run (segments) -> idle."""

    def __init__(self, names):
        self.objs, self.banks = [], []
        for n in names:
            bank = os.path.join(ROOT, "grasp_bank", "bank", n, "bank.json")
            if not os.path.isdir(os.path.join(ROOT, "grasp_bank", "objects", n)):
                sys.exit(f"không có vật '{n}' trong grasp_bank/objects/ (python grasp_bank/add_object.py …)")
            if not os.path.exists(bank):
                sys.exit(f"'{n}' chưa có ngân hàng cách cầm: chạy  python grasp_bank/build_bank.py {n}")
            self.objs.append(ob.load(n))
            with open(bank) as f:
                self.banks.append(json.load(f))
        self.w = World(self.objs)
        self.fingers = Fingers(self.w)
        self.status, self.errors = "Đang dựng cảnh…", {}
        self.q_hang = np.array([HI.HANG[j] for j in HI.RIGHT_ARM])
        self.q_side = np.array([SIDE[j] for j in HI.RIGHT_ARM])
        self.arm_cmd = self.q_hang.copy()
        self.state, self.k = "boot", 0
        self.segs, self.seg, self.seg_t0, self.n_seg = [], None, 0.0, 0
        self.req_id, self.pending, self.job = 0, None, None
        self.dragged, self.pert, self._sel = None, None, None
        self.events = []                        # (sim time, kind, text) for --test
        # per object: when it (and its ghost) started lying still, what the robot last looked at
        self.watch = [dict(still=None, last=self._seen(k)) for k in range(len(self.objs))]   # start: nothing to do
        self.brain = Brain(self)
        self.brain.start()

    def event(self, kind, text):
        self.events.append((self.w.d.time, kind, text))
        print(f"  [{self.w.d.time:7.2f} s] {text}", flush=True)

    @property
    def error(self):
        return " · ".join(self.errors.values())

    def name(self, k, pid=None):
        o = self.objs[k]
        return o.name if pid is None else next(p for p in o.poses if p["id"] == pid)["name"]

    # ---------------------------------------------------------------- one physics step
    def step(self):
        w, d = self.w, self.w.d
        t = d.time
        if self.state == "boot":
            if self.brain.fatal:
                self.errors, self.state = {"cuRobo": self.brain.fatal}, "dead"
            elif self.brain.ready:
                self.state = "idle"
        elif self.state == "idle":
            self._idle(t)
        elif self.state == "planning":
            self._planning(t)
        elif self.state == "run":
            self._run(t)
        self.fingers.step(t, self.k)
        d.ctrl[w.I["arm_act"]] = self.arm_cmd
        d.xfrc_applied[:] = 0
        pert = self.pert
        if pert is not None:
            self._selection(pert)
            if pert.active and pert.select > 0:
                mujoco.mjv_applyPerturbForce(w.m, d, pert)
        self.dragged = w.who.get(int(pert.select)) if pert is not None and pert.active else None
        mujoco.mj_step(w.m, d)
        self.k += 1

    def _selection(self, pert):
        """An object lying inside its ghost: a double-click there hits the ghost first.  The first
        double-click then selects the object, the next one the ghost."""
        sel = (int(pert.select), tuple(np.round(pert.localpos, 9)))
        if sel == self._sel:
            return
        prev, self._sel = self._sel, sel
        who = self.w.who.get(sel[0])
        if who is None or who[0] != "ghost" or pert.active:
            return
        k = who[1]
        ob_b = self.w.body["obj", k]
        if np.linalg.norm(self.w.com("obj", k) - self.w.com("ghost", k)) > 0.04 or (prev and prev[0] == ob_b):
            return
        Rg, pg = self.w.pose("ghost", k)
        Ro, po = self.w.pose("obj", k)
        pert.select = ob_b
        pert.localpos[:] = Ro.T @ (pg + Rg @ np.asarray(pert.localpos) - po)
        self._sel = (int(pert.select), tuple(np.round(pert.localpos, 9)))

    def _seen(self, k):
        w = self.w
        return (w.com("obj", k), w.pose("obj", k)[0], w.com("ghost", k), w.pose("ghost", k)[0])

    def _same(self, k, a, b):
        o = self.objs[k]
        return all(np.linalg.norm(a[c] - b[c]) < MOVED and sym_residual(o, a[c + 1], b[c + 1]) < TURNED for c in (0, 2))

    def _still(self, k):
        w = self.w
        for kind in ("obj", "ghost"):
            v, om = w.speed(kind, k)
            if v > 0.01 or om > 0.15 or self.dragged == (kind, k):
                return False
        return True

    def _idle(self, t):
        if self.k % 25:
            return
        for k in range(len(self.objs)):
            wt = self.watch[k]
            if not self._still(k):
                wt["still"] = None
                continue
            if wt["still"] is None:
                wt["still"] = t
            if t - wt["still"] < SETTLE_T:
                continue
            seen = self._seen(k)
            if wt["last"] is not None and self._same(k, wt["last"], seen):
                continue
            wt["last"] = seen
            if self._consider(k, seen):
                return

    def _err(self, k, text):
        self.errors[k] = text
        self.event("error", text)
        self.status = READY_TEXT

    def _consider(self, k, seen):
        """Object k or its ghost moved: error, nothing to do, or a planning request (True)."""
        o, n = self.objs[k], self.objs[k].name
        com, R, cg, Rg = seen
        self.errors.pop(k, None)
        i, j = pose_class(o, R, com), pose_class(o, Rg, cg)
        if i is None:
            self._err(k, f"{n}: chưa nằm yên trên bàn ở tư thế đã biết — không tính")
        elif j is None:
            self._err(k, f"Bóng của {n}: chưa nằm yên trên bàn ở tư thế đã biết — không tính")
        elif i == j and np.linalg.norm(com[:2] - cg[:2]) < AT_GOAL[0] and sym_residual(o, R, Rg) < AT_GOAL[1]:
            self.event("info", f"{n} đã ở đúng bóng của nó")
        elif not candidates(self.banks[k], i, j):
            self._err(k, f"{n}: ngân hàng không có cách cầm {self.name(k, i)} → {self.name(k, j)} — không tính")
        elif not self.brain.reachable(k, i, R, com):
            self._err(k, f"{n} nằm ngoài tầm với của tay phải robot — kéo lại gần hơn (phía trước, bên phải)")
        elif not self.brain.reachable(k, j, Rg, cg):
            self._err(k, f"Bóng của {n} nằm ngoài tầm với của tay phải robot — kéo bóng lại gần hơn")
        else:
            self.job = dict(k=k, pose=i, goal=dict(pose=j, R=Rg, com=cg))
            self._request("pick", k, self.q_side if self.arm_at_rest else self.arm_cmd)
            self.status = f"{n}: {self.name(k, i)} → {self.name(k, j)} ở bóng — đang tính quỹ đạo…"
            return True
        return False

    def _request(self, kind, k, start_q):
        w = self.w
        self.req_id += 1
        R, p = w.pose("obj", k)
        self.pending = dict(id=self.req_id, k=k, R=R, p=p, pose=self.job["pose"], goal=self.job["goal"],
                            start_q=np.asarray(start_q, float), seen=self._seen(k), stale=False,
                            all=[w.pose("obj", m) for m in range(len(self.objs))])
        self.brain.req.put((kind, self.pending))
        self.state = "planning"

    def _planning(self, t):
        k = self.pending["k"]
        if self.arm_at_rest and not self._same(k, self.pending["seen"], self._seen(k)):
            self.pending["stale"] = True
        try:
            res = self.brain.res.get_nowait()
        except queue.Empty:
            return
        if res["req_id"] != self.pending["id"]:
            return
        if res["kind"] == "pick" and self.pending["stale"]:
            self.state, self.watch[k]["last"] = "idle", None
            self.status = f"{self.name(k)} hoặc bóng bị dời trong lúc tính — chờ nằm yên"
            return
        if not res["ok"]:
            self._err(k, f"{res['why'][0].upper()}{res['why'][1:]} (tính {res['t_plan']:.1f} s)")
            self.state = "idle"
            return
        if res["kind"] == "pick":
            g = self.banks[k]["grasps"][res["grasp"]]
            self.grasp = (k, g, res["pose"], self.job["goal"]["pose"])
            segs = ([fixed_move(self.q_hang, self.q_side, "Đưa tay ra")] if self.arm_at_rest else []) + \
                [dict(kind="hand", name="Mở bàn tay chữ C", action="pre", T=0.5)] + res["segs"]
            self.info = f"{self.name(k)} · tính {res['t_plan']:.2f} s · cách cầm {res['grasp']} · tiếp cận {res['approach']}"
            self.event("plan", f"quỹ đạo xong: {self.info} ({res['n_options']} cách cầm khả thi)")
        else:
            segs = res["segs"]
            self.info = f"tính {res['t_plan']:.2f} s"
        segs += [dict(kind="hand", name="Thả lỏng tay", action="relax", T=0.4),
                 fixed_move(self.q_side, self.q_hang, "Buông tay về tư thế nghỉ")]
        self.segs, self.n_seg, self.kind = segs, len(segs), res["kind"]
        self.state, self.arm_at_rest = "run", False
        self._next(t)

    arm_at_rest = True

    def _next(self, t):
        self.seg = self.segs.pop(0)
        self.seg_t0 = t
        s = self.seg
        if s["kind"] == "hand":
            if s["action"] == "pre":
                self.fingers.preshape(self.grasp[1]["u_pre"] if self.kind == "pick" else self.fingers.u_pre)
            elif s["action"] == "open":           # flexions fully open (more room than the 'C' for the
                u = np.array(self.grasp[1]["u_pre"], float)   # retreat), thumb turn kept: it does not sweep
                u[:5] = 0.0
                self.fingers.preshape(u)
            elif s["action"] == "close":
                k, g, i, j = self.grasp
                self.fingers.close(t, k, g, i, j)
            elif s["action"] == "relax":
                self.fingers.relax()
        if s["kind"] == "hand" and s["action"] == "open":
            self.held = None
        done = self.n_seg - len(self.segs)
        self.status = f"[{done}/{self.n_seg}] {s['name']}  ·  {self.info}"
        self.event("phase", s["name"])

    def _run(self, t):
        s, w, k = self.seg, self.w, self.pending["k"]
        ts = t - self.seg_t0
        done = False
        if s["kind"] == "arm":
            q, dt = s["q"], s["dt"]
            T = (len(q) - 1) * dt
            if "frozen" not in s:
                x = min(ts / dt, len(q) - 1)
                k0 = int(x)
                self.arm_cmd = q[k0] + (x - k0) * (q[min(k0 + 1, len(q) - 1)] - q[k0])
            if s.get("guard") and "frozen" not in s and ts > 0.1 and self.k % 5 == 0 and w.contacts(k)[1]:
                s["frozen"] = ts                         # the object touches the table: stop lowering
            if s.get("watch") and self.k % 25 == 0 and (
                    self.dragged == ("obj", k) or np.linalg.norm(w.com("obj", k) - self.pending["seen"][0]) > MOVED):
                return self._abort(f"{self.name(k)} bị dời trong lúc robot tiếp cận — quay về rồi tính lại")
            if s.get("hold") and self.k % 25 == 0 and self._dropped(k):
                return self._abort(f"{self.name(k)} tuột khỏi tay — quay về")
            done = ts >= (s["frozen"] + 0.2 if "frozen" in s else T + s.get("settle", 0.15))
        else:
            if s["action"] == "close" and ts >= s["T"]:
                Rh, ph = w.hand_frame()
                self.held = Rh.T @ (w.com("obj", k) - ph)        # the object's centre in the hand when held
            done = ts >= s["T"]
        if done:
            if self.segs:
                self._next(t)
            else:
                self._finish(t)

    def _dropped(self, k):
        if getattr(self, "held", None) is None:
            return False
        Rh, ph = self.w.hand_frame()
        return np.linalg.norm(Rh.T @ (self.w.com("obj", k) - ph) - self.held) > 0.03

    def _abort(self, why):
        k = self.pending["k"]
        self.errors[k] = why
        self.event("error", why)
        self.held = None
        self.fingers.preshape(self.fingers.u_pre)
        self.kind = "home"
        self._request("home", k, self.arm_cmd)
        self.status = "Đang tính đường quay về…"

    def _finish(self, t):
        w = self.w
        k = self.pending["k"]
        o = self.objs[k]
        self.state, self.arm_at_rest = "idle", True
        for wt in self.watch:
            wt["still"] = None
        if self.kind == "pick":
            goal = self.pending["goal"]
            com, R = w.com("obj", k), w.pose("obj", k)[0]
            err = np.linalg.norm(com[:2] - goal["com"][:2]) * 1000
            turn = math.degrees(sym_residual(o, R, goal["R"]))
            i = pose_class(o, R, com)
            if i == goal["pose"] and err < DONE_OK[0] * 1000 and math.radians(turn) < DONE_OK[1]:
                self.errors.pop(k, None)
                self.status = (f"Xong: {o.name} {self.name(k, i)} ở bóng, lệch {err:.0f} mm, {turn:.0f}° ({self.info}). "
                               f"Kéo vật hoặc bóng để chạy tiếp")
                self.event("done", f"xong: lệch {err:.0f} mm, {turn:.0f}°")
            else:
                bad = f"không ở tư thế {self.name(k, goal['pose'])}, " if i != goal["pose"] else ""
                self._err(k, f"Đặt chưa đúng: {o.name} {bad}lệch {err:.0f} mm, {turn:.0f}° so với bóng")
            self.watch[k]["last"] = self._seen(k)
        else:
            self.status = READY_TEXT
            self.watch[k]["last"] = None                # look at the object again
            self.event("done", "đã về tư thế nghỉ")

    # ---------------------------------------------------------------- overlay
    def panel(self, max_w):
        from PIL import Image, ImageDraw, ImageFont
        font = ImageFont.truetype(FONT, 20)
        lines = [(e, (255, 80, 70)) for e in self.errors.values()] + [(self.status, (235, 235, 235))]
        dr = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        wd = min(max_w, max(int(dr.textlength(t, font=font)) for t, _ in lines) + 24)
        img = Image.new("RGB", (wd, 12 + 28 * len(lines)), (22, 22, 28))
        dr = ImageDraw.Draw(img)
        for k, (t, c) in enumerate(lines):
            dr.text((12, 7 + 28 * k), t, font=font, fill=c)
        return np.asarray(img)


# ------------------------------------------------------------------------------------- runners
def run_viewer(app):
    import mujoco.viewer
    w = app.w
    with mujoco.viewer.launch_passive(w.m, w.d, show_left_ui=False, show_right_ui=False) as v:
        v.cam.lookat[:] = [0.30, -0.15, 1.05]
        v.cam.distance, v.cam.azimuth, v.cam.elevation = 2.0, 205.0, -28.0
        app.pert = v.perturb
        wall0, sim0, shown = time.perf_counter(), w.d.time, None
        while v.is_running():
            f0 = time.perf_counter()
            target = sim0 + (f0 - wall0)
            n = 0
            while w.d.time < target and n < 60:
                app.step()
                n += 1
            if w.d.time < target - 0.25:                         # cannot keep up: do not try to catch up
                wall0, sim0 = time.perf_counter(), w.d.time
            vp = v.viewport
            key = (app.error, app.status, None if vp is None else (vp.width, vp.height))
            if vp is not None and key != shown and vp.width > 50:
                img = app.panel(vp.width - 20)
                v.set_images((mujoco.MjrRect(10, vp.height - img.shape[0] - 10, img.shape[1], img.shape[0]), img))
                shown = key
            v.sync()
            time.sleep(max(0.0, 1 / 60 - (time.perf_counter() - f0)))


def run_test(app, out_dir=None):
    """Scripted placements without a viewer: wait for cuRobo, then put objects and ghosts somewhere,
    let the robot work, check the result."""
    w = app.w
    print("== chờ cuRobo khởi động …", flush=True)
    while app.state == "boot":
        time.sleep(0.2)
        app.step()
    if app.state == "dead":
        print("cuRobo lỗi:", app.error)
        return

    def pid(k, name):
        o = app.objs[k]
        return next((p["id"] for p in o.poses if p["name"] == name), o.poses[-1 if name == "đứng" else 0]["id"])
    # (title, [(kind, k, pose, x, y, yaw deg)], moved during the approach)
    script = [("vật nằm giữa bàn → bóng đứng ở góc phải",
               [("ghost", 0, pid(0, "đứng"), 0.30, -0.45, 0), ("obj", 0, pid(0, "nằm"), 0.40, -0.20, 30)], None),
              ("bóng dời sang chỗ khác, nằm, xoay 90°", [("ghost", 0, pid(0, "nằm"), 0.36, -0.05, 90)], None),
              ("bóng ngoài tầm với (phải báo lỗi)", [("ghost", 0, pid(0, "đứng"), 0.80, 0.35, 0)], None),
              ("vật bị dời khi robot đang tiếp cận",
               [("ghost", 0, pid(0, "đứng"), 0.32, -0.40, 0), ("obj", 0, pid(0, "nằm"), 0.42, -0.10, 60)],
               ("obj", 0, pid(0, "đứng"), 0.36, -0.22, 0))]
    def spot(k, i, xs, ys):                               # a place the reach map says is reachable
        o = app.objs[k]
        for x in xs:
            for y in ys:
                for yaw in range(0, 360, 45):
                    R, p = rest_place(o, next(q for q in o.poses if q["id"] == i)["down"], x, y, math.radians(yaw))
                    if app.brain.reachable(k, i, R, p + R @ o.com):
                        return x, y, yaw
        return xs[0], ys[0], 0
    for k in range(1, len(app.objs)):                    # the bank's best covered transition
        i, j = map(int, max(app.banks[k]["transitions"].items(), key=lambda e: len(e[1]))[0].split(">"))
        script.append((f"{app.objs[k].name}: {app.name(k, i)} → bóng {app.name(k, j)}",
                       [("ghost", k, j, *spot(k, j, (0.32, 0.36, 0.40), (-0.45, -0.40))),
                        ("obj", k, i, *spot(k, i, (0.44, 0.40, 0.48), (-0.08, -0.04, 0.0)))], None))
    # the other objects wait on the left of the table, out of the way of the first one
    for k in range(1, len(app.objs)):
        o = app.objs[k]
        for kind, x in (("obj", 0.55), ("ghost", 0.70)):
            R, p = rest_place(o, o.poses[0]["down"], x, 0.12 + 0.15 * (k - 1), 0.0)
            w.set_pose(kind, k, R, p + [0, 0, 0.002])
    for _ in range(500):
        app.step()
    renderer = mujoco.Renderer(w.m, 360, 480) if out_dir else None
    for n_sc, (title, places, move) in enumerate(script):
        print(f"\n== {title}", flush=True)
        for kind, k, i, x, y, yaw in places:
            o = app.objs[k]
            R, p = rest_place(o, next(q for q in o.poses if q["id"] == i)["down"], x, y, math.radians(yaw))
            w.set_pose(kind, k, R, p + [0, 0, 0.002])
        n0 = len(app.events)
        wall0, sim0 = time.time(), w.d.time
        frames, last_phase = [], None
        while w.d.time - sim0 < 60:
            app.step()
            if app.state == "planning":
                time.sleep(0.0005)
            new = app.events[n0:]
            if app.state == "run" and app.k % 10 == 0:          # what touches the object being moved
                kk = app.pending["k"]
                bk = w.body["obj", kk]
                for c in range(w.d.ncon):
                    b1, b2 = w.m.geom_bodyid[w.d.contact[c].geom1], w.m.geom_bodyid[w.d.contact[c].geom2]
                    other = b2 if b1 == bk else b1 if b2 == bk else None
                    if other is not None and w.m.geom_bodyid[w.table] != other and app.seg["kind"] == "arm" \
                            and not app.seg.get("hold") and app.seg["name"] not in ("Tiếp cận",):
                        print(f"   chạm {w.m.body(other).name} lúc '{app.seg['name']}'", flush=True)
            if renderer is not None and new and new[-1][2] != last_phase:
                last_phase = new[-1][2]
                cam = mujoco.MjvCamera()
                cam.lookat[:] = [0.34, -0.20, 1.08]
                cam.distance, cam.azimuth, cam.elevation = 1.5, 205, -25
                renderer.update_scene(w.d, cam)
                frames.append((renderer.render().copy(), last_phase))
            if move is not None and new and new[-1][2] == "Tiếp cận":
                kind, k, i, x, y, yaw = move
                o = app.objs[k]
                R2, p2 = rest_place(o, next(q for q in o.poses if q["id"] == i)["down"], x, y, math.radians(yaw))
                w.set_pose(kind, k, R2, p2 + [0, 0, 0.002])
                print("   (dời vật sang chỗ khác)", flush=True)
                move = None
            ev = [e for e in new if e[1] == "done" and "xong" in e[2] or e[1] == "error" and "dời" not in e[2]
                  or e[1] == "info"]
            if ev and app.state == "idle":
                break
        print(f"   {w.d.time - sim0:.1f} s mô phỏng trong {time.time() - wall0:.1f} s thật", flush=True)
        if renderer is not None and frames:
            from core import render as rd
            tiles = [rd.caption(f, [c[:60]]) for f, c in frames]
            os.makedirs(out_dir, exist_ok=True)
            path = os.path.join(out_dir, f"test_{n_sc}.png")
            rd.sheet(tiles, 4, title).save(path)
            print("   ảnh:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--object", nargs="+", default=OBJECTS, help="objects, e.g. --object coca_can + rubik")
    ap.add_argument("--test", action="store_true", help="no viewer: scripted placements")
    ap.add_argument("--frames", help="--test: save a picture sheet per placement into this folder")
    a = ap.parse_args()
    app = App(parse_objects(a.object))
    if a.test:
        run_test(app, a.frames)
    else:
        run_viewer(app)


if __name__ == "__main__":
    main()
