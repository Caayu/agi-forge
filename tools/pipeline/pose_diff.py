"""Vertex displacement between two skinned GLBs of the same character, along every frame of every clip.

    uv run python tools/pipeline/pose_diff.py <a.glb> <b.glb> [--report out.json]

Both GLBs are skinned with linear blend skinning (their own JOINTS_0/WEIGHTS_0, inverse binds and animation
samples, linearly interpolated at every keyframe time of the clip) and the posed positions of every mesh are
compared. Meant to measure what a numeric difference in the data does to the animated asset.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pygltflib as g

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge.character_lab.pipeline.finalize import accessor, trs  # noqa: E402


def quat_to_m(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class Skinned:
    def __init__(self, path):
        gl = self.gl = g.GLTF2().load(str(path))
        blob = gl.binary_blob()
        self.skin = gl.skins[0]
        J = len(self.skin.joints)
        self.ibm = accessor(gl, blob, self.skin.inverseBindMatrices).reshape(J, 4, 4).transpose(0, 2, 1)
        self.parent = {c: i for i, n in enumerate(gl.nodes) for c in (n.children or [])}
        self.rest = {i: trs(n) for i, n in enumerate(gl.nodes)}
        self.meshes = {}
        for n in gl.nodes:
            if n.mesh is None:
                continue
            m = gl.meshes[n.mesh]
            P, Jn, W = [], [], []
            for p in m.primitives:
                P.append(accessor(gl, blob, p.attributes.POSITION).astype(np.float64))
                Jn.append(accessor(gl, blob, p.attributes.JOINTS_0).astype(np.int64))
                W.append(accessor(gl, blob, p.attributes.WEIGHTS_0).astype(np.float64))
            self.meshes[m.name] = (np.concatenate(P), np.concatenate(Jn), np.concatenate(W))
        self.anims = {}
        for an in gl.animations:
            ch = {}
            for c in an.channels:
                s = an.samplers[c.sampler]
                ch[(c.target.node, c.target.path)] = (accessor(gl, blob, s.input).ravel(),
                                                      accessor(gl, blob, s.output).astype(np.float64))
            self.anims[an.name] = ch

    def times(self, clip):
        return np.unique(np.concatenate([t for t, _ in self.anims[clip].values()]))

    def palette(self, clip, tt):
        local = dict(self.rest)
        chans = self.anims[clip] if clip else {}
        for node in {k[0] for k in chans}:
            n = self.gl.nodes[node]
            tr, rq, sc = (np.array(n.translation or [0, 0, 0], float), np.array(n.rotation or [0, 0, 0, 1], float),
                          np.array(n.scale or [1, 1, 1], float))
            for path in ("translation", "rotation", "scale"):
                if (node, path) in chans:
                    t, v = chans[(node, path)]
                    k = int(np.searchsorted(t, tt).clip(1, len(t) - 1))
                    u = float(np.clip((tt - t[k - 1]) / max(t[k] - t[k - 1], 1e-9), 0, 1))
                    val = v[k - 1] * (1 - u) + v[k] * u
                    if path == "rotation":
                        rq = val / np.linalg.norm(val)
                    elif path == "translation":
                        tr = val
                    else:
                        sc = val
            m = np.eye(4)
            m[:3, :3] = quat_to_m(rq) * sc[None]
            m[:3, 3] = tr
            local[node] = m
        world = {}

        def W(i):
            if i not in world:
                world[i] = (W(self.parent[i]) if i in self.parent else np.eye(4)) @ local[i]
            return world[i]
        return np.stack([W(j) @ self.ibm[k] for k, j in enumerate(self.skin.joints)])

    def posed(self, pal, name):
        P, Jn, Wt = self.meshes[name]
        M = np.einsum("vk,vkab->vab", Wt, pal[Jn])
        return np.einsum("vab,vb->va", M, np.c_[P, np.ones(len(P))])[:, :3]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    A, B = Skinned(a.a), Skinned(a.b)
    assert list(A.meshes) == list(B.meshes) and list(A.anims) == list(B.anims)
    rep = {"a": a.a, "b": a.b, "clips": {}}
    for clip in [None] + list(A.anims):
        times = A.times(clip) if clip else np.array([0.0])
        worst = {}
        for tt in times:
            pa, pb = A.palette(clip, tt), B.palette(clip, tt)
            for name in A.meshes:
                d = float(np.linalg.norm(A.posed(pa, name) - B.posed(pb, name), axis=1).max())
                worst[name] = max(worst.get(name, 0.0), d)
        key = clip or "rest"
        rep["clips"][key] = {"frames": int(len(times)), "max_displacement_m": max(worst.values()),
                             "by_mesh_m": {k: v for k, v in worst.items() if v > 0}}
        print(f"{key:20s} {len(times):4d} frames  max displacement {max(worst.values()):.3e} m  "
              f"meshes moved: {sorted(k for k, v in worst.items() if v > 0)}")
    rep["max_displacement_m"] = max(c["max_displacement_m"] for c in rep["clips"].values())
    print(f"overall max displacement {rep['max_displacement_m']:.3e} m")
    if a.report:
        a.report.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
