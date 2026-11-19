"""Robot hand models for the grasp planner (standalone, no dex-retargeting needed).

Extracted from dex-retargeting/mujoco_models/inspire_hand/hand_models.py: only the part the
grasp planner uses, i.e. the MJCF of the hand as an MjSpec with the test scene stripped.

  INSPIRE.spec("Right") -> MjSpec of the Inspire right hand; body `INSPIRE.root_body` ("base")
                           is the floating root.  Frame: x palm normal, y thumb side, z fingers.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import mujoco

HERE = Path(__file__).resolve().parent
INSPIRE_XML = HERE / "inspire" / "inspire_hand_right.xml"


@dataclass
class HandModel:
    name: str
    root_body: str
    controlled_joints: List[str]
    spec: Callable[[str], mujoco.MjSpec]


INSPIRE_JOINTS = [
    "pinky_proximal_joint",
    "ring_proximal_joint",
    "middle_proximal_joint",
    "index_proximal_joint",
    "thumb_proximal_pitch_joint",
    "thumb_proximal_yaw_joint",
]


def _strip_scene(spec: mujoco.MjSpec) -> mujoco.MjSpec:
    """Keep only the hand: drop the floor, light, test ball, ground texture/material and
    skybox that come with the hand file (the grasp scene provides its own)."""
    for b in list(spec.bodies):
        if b.name == "ball":
            spec.delete(b)
    for g in list(spec.worldbody.geoms):
        spec.delete(g)
    for light in list(spec.worldbody.lights):
        spec.delete(light)
    for mat in list(spec.materials):
        if mat.name == "groundplane":
            spec.delete(mat)
    for tex in list(spec.textures):
        spec.delete(tex)
    return spec


def _inspire_spec(side: str) -> mujoco.MjSpec:
    if side != "Right":
        raise NotImplementedError("only the right Inspire hand is available in grasp-something")
    return _strip_scene(mujoco.MjSpec.from_file(str(INSPIRE_XML)))


INSPIRE = HandModel(
    name="inspire",
    root_body="base",
    controlled_joints=INSPIRE_JOINTS,
    spec=_inspire_spec,
)

MODELS = {"inspire": INSPIRE}
