"""Review pictures: the object resting on a table, optionally with the Inspire hand, and contact
sheets with captions.  Rendering only (no physics is stepped)."""
from __future__ import annotations

import os

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import hand as H

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GREEN, RED, GREY, WHITE = (40, 160, 70), (200, 50, 40), (110, 110, 110), (255, 255, 255)


class Scene:
    """Table (z = 0), the object (mocap body), the hand (mocap body).  set_object / set_hand take
    world poses; render() returns an RGB image."""

    def __init__(self, obj, with_hand=True, width=640, height=480):
        spec = mujoco.MjSpec()
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST      # as in the hand file
        spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                         rgb1=[0.93, 0.95, 0.98], rgb2=[0.62, 0.70, 0.80], width=256, height=256)
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                         rgb1=[0.72, 0.62, 0.50], rgb2=[0.66, 0.56, 0.44], width=300, height=300)
        mat = spec.add_material(name="table", texrepeat=[20, 20], reflectance=0.05)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        w = spec.worldbody
        for p, dvec in (([0.4, -0.4, 1.2], [-0.4, 0.4, -1]), ([-0.4, 0.4, 1.2], [0.4, -0.4, -1])):
            w.add_light(pos=p, dir=dvec, type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, diffuse=[0.55, 0.55, 0.55])
        w.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 0.01], material="table")
        ob = w.add_body(name="obj", mocap=True)
        rgba = obj.info.get("rgba", [0.8, 0.8, 0.85, 1.0])
        spec.add_mesh(name="obj", file=os.path.join(obj.folder, "model.obj"))
        ob.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="obj", rgba=rgba, contype=0, conaffinity=0)
        ob.add_site(name="com", pos=obj.com, size=[0.004, 0, 0], rgba=[1, 0, 1, 1])
        self.with_hand = with_hand
        if with_hand:
            hs = H.hand_spec()
            root = hs.body("base")
            for j in list(root.joints):
                hs.delete(j)
            root.pos, root.quat = [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]   # base frame = hand frame H
            hb = w.add_body(name="hand", mocap=True)
            hb.add_frame().attach_body(root, "h_", "")
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        self.obj_mocap = self.m.body("obj").mocapid[0]
        if with_hand:
            self.hand_mocap = self.m.body("hand").mocapid[0]
            self.qadr = [self.m.jnt_qposadr[self.m.joint("h_" + j).id] for j in H.DRIVEN]
            self.set_hand(np.eye(3), np.array([0, 0, -5.0]))
        self.r = mujoco.Renderer(self.m, height, width)

    @staticmethod
    def _quat(R):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, np.asarray(R, float).flatten())
        return q

    def set_object(self, R, p):
        self.d.mocap_pos[self.obj_mocap] = p
        self.d.mocap_quat[self.obj_mocap] = self._quat(R)

    def set_hand(self, R, t, u=H.U_OPEN):
        self.d.mocap_pos[self.hand_mocap] = t
        self.d.mocap_quat[self.hand_mocap] = self._quat(R)
        self.d.qpos[self.qadr] = u
        H.sync_coupled(self.m, self.d)

    def render(self, lookat, dist=0.45, az=135.0, el=-25.0, markers=()):
        """markers: [(world point, rgba, radius)] drawn as spheres on top of the scene."""
        mujoco.mj_forward(self.m, self.d)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance, cam.azimuth, cam.elevation = dist, az, el
        self.r.update_scene(self.d, cam)
        scn = self.r.scene
        for p, rgba, rad in markers:
            if scn.ngeom >= scn.maxgeom:
                break
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0, 0]),
                                np.asarray(p, float), np.eye(3).flatten(), np.asarray(rgba, np.float32))
            scn.ngeom += 1
        return self.r.render()


def caption(img, lines, color=WHITE, size=17):
    """Image with a caption bar under it: lines = [str] or [(str, rgb)]."""
    font = ImageFont.truetype(FONT, size)
    lines = [(t, color) if isinstance(t, str) else t for t in lines]
    h = 8 + (size + 6) * len(lines)
    im = Image.new("RGB", (img.shape[1], img.shape[0] + h), (30, 30, 34))
    im.paste(Image.fromarray(img), (0, 0))
    dr = ImageDraw.Draw(im)
    for k, (t, c) in enumerate(lines):
        dr.text((8, img.shape[0] + 4 + k * (size + 6)), t, fill=c, font=font)
    return im


def sheet(tiles, cols, title=None, size=22):
    """Grid of PIL images (same width), optional title on top."""
    w = max(t.width for t in tiles)
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    hs = [max(t.height for t in r) for r in rows]
    top = (size + 16) if title else 0
    out = Image.new("RGB", (w * cols, top + sum(hs)), (20, 20, 24))
    if title:
        ImageDraw.Draw(out).text((10, 8), title, fill=WHITE, font=ImageFont.truetype(FONT, size))
    y = top
    for r, hh in zip(rows, hs):
        for i, t in enumerate(r):
            out.paste(t, (i * w, y))
        y += hh
    return out
