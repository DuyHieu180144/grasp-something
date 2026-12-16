"""Human-likeness of a grasp (0..1): orders the expensive checks (human-like grasps are tried first)
and breaks ties between grasps that are equally firm.  Hand-made rules for now; a later pipeline
from videos of a human hand may replace them (README: "để sau").

Components (each 0..1) and weights:
  kind       which fingers hold it: 5 fingers 1.0, thumb + 3 0.8, tripod 0.55, thumb + 1 0.3
  thumb      thumb pushing against the fingers: opposition of the contact normals once the
             fingers are closed (180 deg = 1, 90 deg = 0); before that, the thumb yaw preset
  align      the row of fingers runs along the object's long axis (fingers wrap the narrow width,
             like a can, a bottle, a handle); counts in proportion to how elongated the object is
  centre     held near the centre of mass: distance from the centre of mass to the squeeze line
             (thumb contact -> the other fingers' contacts) once the fingers are closed (before that,
             the palm centre along the long axis), relative to half the object's length.  Not only human: the further from the centre of
             mass, the larger the turning moment of weight and inertia about the grasp, so the easier
             the object swings out when the arm moves fast
  wrist      wrist roll near the relaxed range (0 .. -45 deg) in that resting pose
  approach   from the side or obliquely from above rather than straight down
  palm       palm close to the object (a few mm), not only finger tips from far away
"""
from __future__ import annotations

import numpy as np

KIND_NAMES = ["5 ngón", "4 ngón", "nhón 3", "nhón 2", "khác"]
KIND_SCORE = np.array([1.0, 0.8, 0.55, 0.3, 0.1])
W = dict(kind=0.15, thumb=0.20, align=0.15, centre=0.20, wrist=0.15, approach=0.10, palm=0.05)


def kind_of(reach):
    """reach (N,5) bool over [thumb, index, middle, ring, pinky] -> kind index (KIND_NAMES)."""
    th, i, m, r, p = (reach[:, k] for k in range(5))
    n_other = i.astype(int) + m + r + p
    k = np.full(len(reach), 4)
    k[th & i & (n_other == 1)] = 3
    k[th & m & ~i & (n_other == 1)] = 3
    k[th & i & m & (n_other == 2)] = 2
    k[th & (n_other == 3) & (i | m)] = 1
    k[th & (n_other == 4)] = 0
    return k


def wrist_score(roll):
    """1 for roll in [-45, 0] deg, falling linearly to 0 at -120 and +60; NaN (not judged) -> 0.6."""
    r = np.asarray(roll, float)
    s = np.where(r > 0, 1 - r / 60.0, np.where(r < -45, 1 - (-45 - r) / 75.0, 1.0))
    return np.where(np.isnan(r), 0.6, np.clip(s, 0, 1))


def score(kind, yaw, y_axis, palm_centre, gap, roll, w_up, obj, opp=None, lever=None):
    """Vectorised human-likeness.  kind (N,), yaw (N,) thumb yaw preset, y_axis (N,3) thumb side of
    the palm, palm_centre (N,3) object frame, gap (N,), roll (N,) deg in the resting pose,
    w_up (N,) = (object -> hand direction) . up.  obj: dict long (3,), elong (0..1), com, half_len.
    opp (N,) thumb opposition [deg] once the fingers have been closed (180 = squeezing straight
    against the fingers): replaces the yaw preset as the thumb component.
    lever (N,) [m] distance centre of mass -> squeeze line: replaces the palm centre estimate."""
    c = {}
    c["kind"] = KIND_SCORE[kind]
    c["thumb"] = np.clip((yaw - 0.6) / 0.7, 0, 1)
    if opp is not None:
        c["thumb"] = np.where(np.isnan(opp), 0.0, np.clip((np.nan_to_num(opp) - 90.0) / 90.0, 0, 1))
    c["align"] = 1 - obj["elong"] * (1 - np.abs(y_axis @ obj["long"]))
    off = np.abs((palm_centre - obj["com"]) @ obj["long"]) / max(obj["half_len"], 1e-3)
    if lever is not None:
        off = np.nan_to_num(np.asarray(lever, float), nan=obj["half_len"]) / max(obj["half_len"], 1e-3)
    c["centre"] = np.clip(1 - off, 0, 1)
    c["wrist"] = wrist_score(roll)
    c["approach"] = 1 - 0.4 * np.clip(w_up, 0, 1)
    c["palm"] = np.clip(1 - (gap - 0.005) / 0.025, 0.2, 1)
    total = sum(W[k] * v for k, v in c.items())
    return total, c
