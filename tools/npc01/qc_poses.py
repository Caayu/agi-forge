"""Garment/hair vs body interpenetration of an exported NPC-01 GLB, at rest and along its animation clips.

    uv run python tools/npc01/qc_poses.py <npc-01-ulfar.glb> [--frames 8] [--report out.json]

Skins every mesh of the GLB with its own JOINTS_0/WEIGHTS_0 and the sampled animation (linear blend skinning, the
engine's reference), then measures, for each non-body part, how many of its vertices lie inside the posed body
(signed distance along the nearest body vertex normal below -3 mm) and how deep. Rest is the bind pose.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pygltflib as g
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from finalize_glb import accessor, trs  # noqa: E402

TOL = 0.003


def quat_to_m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def vertex_normals(P, F):
    n = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    vn = np.zeros_like(P)
    for k in range(3):
        np.add.at(vn, F[:, k], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("glb")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--report")
    a = ap.parse_args()
    gl = g.GLTF2().load(a.glb)
    blob = gl.binary_blob()
    skin = gl.skins[0]
    J = len(skin.joints)
    ibm = accessor(gl, blob, skin.inverseBindMatrices).reshape(J, 4, 4).transpose(0, 2, 1)
    parent = {}
    for i, n in enumerate(gl.nodes):
        for c in n.children or []:
            parent[c] = i
    rest_local = {i: trs(n) for i, n in enumerate(gl.nodes)}
    parts = {}
    for n in gl.nodes:
        if n.mesh is None:
            continue
        P, Fs, Js, Ws = [], [], [], []
        off = 0
        for p in gl.meshes[n.mesh].primitives:
            pos = accessor(gl, blob, p.attributes.POSITION).astype(np.float64)
            idx = accessor(gl, blob, p.indices).astype(np.int64).reshape(-1, 3)
            P.append(pos)
            Fs.append(idx + off)
            Js.append(accessor(gl, blob, p.attributes.JOINTS_0).astype(np.int64))
            Ws.append(accessor(gl, blob, p.attributes.WEIGHTS_0).astype(np.float64))
            off += len(pos)
        parts[gl.meshes[n.mesh].name or n.name] = (np.concatenate(P), np.concatenate(Fs), np.concatenate(Js),
                                                   np.concatenate(Ws))
    body_key = next(k for k in parts if k.startswith("body"))

    def world_mats(local):
        world = {}

        def W(i):
            if i not in world:
                world[i] = (W(parent[i]) if i in parent else np.eye(4)) @ local[i]
            return world[i]
        return np.stack([W(j) @ ibm[k] for k, j in enumerate(skin.joints)])

    def skin_all(pal):
        out = {}
        for k, (P, F, Jn, Wt) in parts.items():
            M = np.einsum("vk,vkab->vab", Wt, pal[Jn])
            out[k] = np.einsum("vab,vb->va", M, np.c_[P, np.ones(len(P))])[:, :3]
        return out

    def measure(posed):
        B = posed[body_key]
        BF = parts[body_key][1]
        bn = vertex_normals(B, BF)
        tree = cKDTree(B)
        res = {}
        for k, Q in posed.items():
            if k == body_key or k.startswith("eye"):
                continue
            d, i = tree.query(Q, k=3)
            sd = ((Q[:, None] - B[i]) * bn[i]).sum(-1).max(1)
            near = d[:, 0] < 0.05
            inside = near & (sd < -TOL)
            res[k] = {"inside_frac": round(float(inside.mean()), 5), "inside_n": int(inside.sum()),
                      "max_depth_mm": round(float(-sd[near].min() * 1000), 2) if near.any() else 0.0}
        return res

    report = {"tolerance_mm": TOL * 1000, "rest": measure(skin_all(world_mats(rest_local)))}
    for an in gl.animations:
        chans = {}
        tmax = 0.0
        for ch in an.channels:
            s = an.samplers[ch.sampler]
            t = accessor(gl, blob, s.input).ravel()
            v = accessor(gl, blob, s.output)
            chans[(ch.target.node, ch.target.path)] = (t, v)
            tmax = max(tmax, t[-1])
        worst = {}
        for fi in range(a.frames):
            tt = tmax * fi / a.frames
            local = dict(rest_local)
            for node in {k[0] for k in chans}:
                n = gl.nodes[node]
                tr = np.array(n.translation or [0, 0, 0], float)
                rq = np.array(n.rotation or [0, 0, 0, 1], float)
                sc = np.array(n.scale or [1, 1, 1], float)
                for path in ("translation", "rotation", "scale"):
                    if (node, path) in chans:
                        t, v = chans[(node, path)]
                        k = np.searchsorted(t, tt).clip(1, len(t) - 1)
                        u = (tt - t[k - 1]) / max(t[k] - t[k - 1], 1e-9)
                        val = v[k - 1] * (1 - u) + v[k] * u
                        if path == "rotation":
                            val = val / np.linalg.norm(val)
                            rq = val
                        elif path == "translation":
                            tr = val
                        else:
                            sc = val
                m = np.eye(4)
                m[:3, :3] = quat_to_m(rq) * sc[None]
                m[:3, 3] = tr
                local[node] = m
            r = measure(skin_all(world_mats(local)))
            for k, v in r.items():
                w = worst.setdefault(k, {"inside_frac": 0.0, "max_depth_mm": 0.0})
                w["inside_frac"] = max(w["inside_frac"], v["inside_frac"])
                w["max_depth_mm"] = max(w["max_depth_mm"], v["max_depth_mm"])
        report[an.name] = worst
    print(json.dumps(report, indent=1))
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
