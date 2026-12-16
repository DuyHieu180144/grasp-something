"""Inspire right hand for the grasp bank: frames, the hand model and the natural-wrist rule.

Hand frame H (the frame of body "base" of hands/inspire/inspire_hand_right.xml, as in grasp_opt):
  x   palm normal, out of the palm (towards what the palm holds)
  y   thumb side of the PALM: from the little-finger edge to the index-finger edge.  It is fixed to
      the palm and does not move when the thumb bends or turns
  z   along the fingers (wrist -> finger tips); the forearm continues the other way (-z)
Actuated vector u (6) = [index, middle, ring, pinky, thumb pitch, thumb yaw] (grasp_opt order); the
other 6 finger joints follow through the equality constraints of the MJCF.

Natural-wrist rule (right hand)
-------------------------------
Only the PALM frame is judged, never the finger joints: a thumb bent down under the palm to meet the
index finger is fine.  What is ruled out is the whole hand turned over about the forearm, e.g. a cup
held from the side with the little finger on top and the thumb underneath.

With "up" = the world vertical (known for every resting pose of the object, whatever its rotation
about the vertical):
  palm up        x . up  <= PALM_UP_MAX           (the palm is not turned to face the sky)
  forearm        (-z) . up >= -ELBOW_DOWN_MAX      (the elbow is not below the hand, i.e. in the table)
  roll           the turn of the hand about the finger axis, measured from "thumb side up":
                   0 = palm facing sideways, thumb side on top (a cup held normally)
                 -90 = palm facing down (pronation)    +90 = palm facing up (supination)
                 180 = turned over (little finger on top)
                 allowed: -PRONATION_MAX_DEG ... +SUPINATION_MAX_DEG.
                 Only defined while the fingers are not (nearly) vertical; with the fingers pointing
                 straight down the roll depends on where the robot stands, which the arm's own
                 inverse kinematics decides later (runtime), not the bank.
"""
from __future__ import annotations

import math
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "hands"))
from hand_models import INSPIRE  # noqa: E402

PALM_C = np.array([0.0196, 0.0, 0.09])      # palm surface centre in H
DRIVEN = ["index_proximal_joint", "middle_proximal_joint", "ring_proximal_joint",
          "pinky_proximal_joint", "thumb_proximal_pitch_joint", "thumb_proximal_yaw_joint"]
U_OPEN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

PALM_UP_MAX = 0.35
ELBOW_DOWN_MAX = 0.3
PRONATION_MAX_DEG = 120.0
SUPINATION_MAX_DEG = 90.0
ROLL_DEFINED_MIN = 0.3        # |up projected on the plane across the fingers|: below this the roll is not judged


def wrist_roll(R, up):
    """Roll [deg] of hand frame(s) R (3,3) or (N,3,3) about the finger axis (see module doc), and
    the weight |up_perp| (0 = fingers vertical).  NaN where the roll is not defined."""
    R = np.asarray(R, float)
    x, y, z = R[..., :, 0], R[..., :, 1], R[..., :, 2]
    up = np.asarray(up, float)
    u = up - (z @ up)[..., None] * z
    n = np.linalg.norm(u, axis=-1)
    u = u / np.maximum(n, 1e-12)[..., None]
    roll = np.degrees(np.arctan2(np.einsum("...i,...i->...", y, np.cross(z, u)), np.einsum("...i,...i->...", y, u)))
    return np.where(n >= ROLL_DEFINED_MIN, roll, np.nan), n


def wrist_check(R, up):
    """Natural-wrist rule for hand frame(s) R in the frame where `up` is given (object frame of a
    resting pose).  Returns dict of arrays: ok, roll (deg, NaN = not judged), palm_up, forearm_up,
    and per rule the boolean `bad_palm`, `bad_forearm`, `bad_roll`."""
    R = np.asarray(R, float)
    up = np.asarray(up, float)
    palm_up = R[..., :, 0] @ up
    forearm_up = -(R[..., :, 2] @ up)
    roll, _ = wrist_roll(R, up)
    bad_palm = palm_up > PALM_UP_MAX
    bad_forearm = forearm_up < -ELBOW_DOWN_MAX
    bad_roll = ~np.isnan(roll) & ((roll < -PRONATION_MAX_DEG) | (roll > SUPINATION_MAX_DEG))
    return dict(ok=~(bad_palm | bad_forearm | bad_roll), roll=roll, palm_up=palm_up, forearm_up=forearm_up,
                bad_palm=bad_palm, bad_forearm=bad_forearm, bad_roll=bad_roll)


def hand_spec():
    """MjSpec of the Inspire right hand (floating root body "base" with a free joint), without the
    scene that comes with the hand file.  Its 12 motors are dropped: callers add their own."""
    spec = INSPIRE.spec("Right")
    for a in list(spec.actuators):
        spec.delete(a)
    return spec


U_HI = np.array([1.47, 1.47, 1.47, 1.47, 0.6, 1.308])     # upper limits of u (MJCF joint ranges)
PALM_GAP_MIN = 0.003          # the palm never comes closer than this to the object (pinch-only grasps)


def hand_model():
    """The hand alone, base body at the origin with identity orientation (base frame = H)."""
    spec = hand_spec()
    r = spec.body("base")
    r.pos, r.quat = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]
    return spec.compile()


def sync_coupled(m, d):
    """Put every coupled finger joint where its joint equality wants it (q1 = poly(q2))."""
    for e in range(m.neq):
        if m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT:
            a1, a2 = m.jnt_qposadr[m.eq_obj1id[e]], m.jnt_qposadr[m.eq_obj2id[e]]
            c, q2 = m.eq_data[e, :5], d.qpos[a2]
            d.qpos[a1] = c[0] + c[1] * q2 + c[2] * q2 ** 2 + c[3] * q2 ** 3 + c[4] * q2 ** 4


def frame_from(x, y_hint):
    """Hand frame with palm normal x and thumb side as close as possible to y_hint (z = x cross y)."""
    x = np.asarray(x, float) / np.linalg.norm(x)
    y = np.asarray(y_hint, float) - (np.asarray(y_hint, float) @ x) * x
    y /= np.linalg.norm(y)
    return np.column_stack([x, y, np.cross(x, y)])
