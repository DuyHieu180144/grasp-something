"""Random cardboard boxes with a white code label.

A box has three random sides (each BOX_MIN..BOX_MAX), sorted S <= M <= L.  Its own frame: x along M,
y along L, z along S, so the two largest faces (L x M) are the +-z faces.  The code label is a white
patch on one of them (random sign) covering LABEL_FRACTION of that face, of random aspect, at a random
place at least LABEL_MARGIN from the edges.  If the face is too small for that (a 5 x 6 cm face has only
3 x 4 cm inside the margin), the label fills the whole area inside the margin.

Mass: cardboard plus contents, density DENSITY_RANGE, between MASS_MIN and MASS_MAX (3 kg).

The box is a free body: a box geom (cardboard: wood colour, friction 0.4, slightly soft contact so a
hand can press into it a few mm) and a thin label geom (visual only).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

import star1

BOX_MIN, BOX_MAX = 0.10, 0.50          # m, each side (user 2026-11-27: was 0.05..0.70)
LABEL_FRACTION = 0.5
LABEL_MARGIN = 0.01                    # m
DENSITY_RANGE = (80.0, 400.0)          # kg / m^3
MASS_MIN, MASS_MAX = 0.05, 3.0         # kg
BOX_FRICTION = 0.4
BOX_SOLREF = [0.01, 1.0]               # a little soft: cardboard gives a few mm under a hand
BOX_SOLIMP = [0.85, 0.95, 0.004, 0.5, 2.0]
CARDBOARD = [0.71, 0.55, 0.36, 1.0]
LABEL_RGBA = [0.97, 0.97, 0.97, 1.0]
LABEL_THICK = 0.0006


@dataclass
class Box:
    size: np.ndarray            # (M, L, S): full extents along the box's x, y, z
    mass: float
    label_sign: int             # +1: label on the +z face, -1: on the -z face
    label_size: np.ndarray      # (along x, along y)
    label_pos: np.ndarray       # centre on the face (x, y)
    name: str = "box"
    note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def label_normal_local(self):
        return np.array([0.0, 0.0, float(self.label_sign)])


def random_box(rng, name="box"):
    S, M, L = np.sort(rng.uniform(BOX_MIN, BOX_MAX, 3))
    vol = S * M * L
    mass = float(np.clip(rng.uniform(*DENSITY_RANGE) * vol, MASS_MIN, MASS_MAX))
    # label on the M x L face: area = LABEL_FRACTION * M * L, inside the margin
    im, il = M - 2 * LABEL_MARGIN, L - 2 * LABEL_MARGIN
    area = LABEL_FRACTION * M * L
    note = ""
    if area > im * il:
        lm, ll = im, il
        note = f"face too small for a {LABEL_FRACTION:.0%} label inside a {LABEL_MARGIN * 100:.0f} cm margin: label = whole inner area"
    else:
        # random aspect: the side along M between area / il and im
        lm = rng.uniform(area / il, im)
        ll = area / lm
    cx = rng.uniform(-(im - lm) / 2, (im - lm) / 2)
    cy = rng.uniform(-(il - ll) / 2, (il - ll) / 2)
    return Box(size=np.array([M, L, S]), mass=mass, label_sign=int(rng.choice([-1, 1])),
               label_size=np.array([lm, ll]), label_pos=np.array([cx, cy]), name=name, note=note)


def add_to_spec(spec, box, pos, quat):
    """Free body named box.name at pos / quat (wxyz)."""
    b = spec.worldbody.add_body(name=box.name, pos=list(pos), quat=list(quat))
    b.add_freejoint(name=box.name + "_free")
    hx, hy, hz = box.size / 2
    b.add_geom(name=box.name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hx, hy, hz], mass=box.mass,
               rgba=CARDBOARD, friction=[BOX_FRICTION, 0.005, 0.0001], solref=BOX_SOLREF, solimp=BOX_SOLIMP,
               contype=star1.ENV_CONTYPE, conaffinity=star1.ENV_CONAFF)
    lz = box.label_sign * (hz + LABEL_THICK / 2)
    b.add_geom(name=box.name + "_label", type=mujoco.mjtGeom.mjGEOM_BOX,
               size=[box.label_size[0] / 2, box.label_size[1] / 2, LABEL_THICK / 2],
               pos=[box.label_pos[0], box.label_pos[1], lz], rgba=LABEL_RGBA, contype=0, conaffinity=0,
               mass=0.0, density=0.0)
    return b


def label_normal_world(m, d, box):
    R = d.xmat[m.body(box.name).id].reshape(3, 3)
    return R @ box.label_normal_local


def label_up_error_deg(m, d, box):
    n = label_normal_world(m, d, box)
    return float(np.degrees(np.arccos(np.clip(n[2], -1.0, 1.0))))
