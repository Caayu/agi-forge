"""Content digests of a character bundle and of its GLBs, for comparing builds by what they contain.

Byte hashes of GLBs, npz and PNG files change with containers and encoders (zip timestamps, PNG compression,
serializer field order) even when nothing visible changes, so the comparison works on decoded content:

- bundle: bundle.json / bundle_export.json (part list, materials, landmarks, rig; texture paths normalized to
  file names), every array of every part file (positions, faces, UVs, normals, construction and skin weights),
  and the decoded pixels of every referenced texture (authoring and export copies);
- GLB: per mesh primitive the decoded attributes (POSITION, NORMAL, TEXCOORD_0, JOINTS_0, WEIGHTS_0, ...) and
  indices, the skin (joint order and inverse binds), every node's name and TRS, the material JSON, the decoded
  pixels of every image, every animation channel (target, times, values) and asset.extras.

Two digests are equal when the decoded data are bit-identical. `compare_dirs` reports, for a mismatch, the size
of the numeric difference when both sides are available.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np

TEXTURE_KEYS = ("albedo", "engine_albedo", "normal", "roughness_map", "alpha")


def _h(*chunks) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c if isinstance(c, bytes) else str(c).encode())
    return h.hexdigest()


def array_digest(a: np.ndarray) -> str:
    a = np.ascontiguousarray(a)
    return _h(a.dtype.str, a.shape, a.tobytes())


def image_digest(data) -> dict:
    from PIL import Image

    im = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data)
    im.load()
    return {"mode": im.mode, "size": list(im.size), "pixels": _h(im.mode, im.size, im.tobytes())}


def _normalize_paths(materials: dict) -> dict:
    out = {}
    for name, spec in materials.items():
        out[name] = {k: (Path(v).name if k in TEXTURE_KEYS else v) for k, v in spec.items()}
    return out


def bundle_digest(d: Path) -> dict:
    d = Path(d)
    b = json.loads((d / "bundle.json").read_text(encoding="utf-8"))
    e = json.loads((d / "bundle_export.json").read_text(encoding="utf-8"))
    out = {"character_id": b["character_id"], "parts_list": b["parts"],
           "materials": _normalize_paths(b["materials"]), "export_materials": _normalize_paths(e["materials"]),
           "landmarks": _h(json.dumps(b["landmarks"], sort_keys=True)),
           "rig": {k: _h(json.dumps(v)) for k, v in b["rig"].items()}, "rig_bones": len(b["rig"]["names"]),
           "parts": {}, "textures": {}, "export_textures": {}}
    for p in b["parts"]:
        with np.load(d / p["file"]) as z:
            out["parts"][p["name"]] = {k: {"dtype": z[k].dtype.str, "shape": list(z[k].shape),
                                           "sha256": array_digest(z[k])} for k in sorted(z.files)}
    for mats, key in ((b["materials"], "textures"), (e["materials"], "export_textures")):
        for spec in mats.values():
            for k in TEXTURE_KEYS:
                if k in spec:
                    out[key][Path(spec[k]).name] = image_digest(d / spec[k])
    return out


def glb_digest(path: Path) -> dict:
    import pygltflib as g

    from agi_forge.character_lab.pipeline.finalize import accessor

    gl = g.GLTF2().load(str(path))
    blob = gl.binary_blob()
    acc = lambda i: array_digest(accessor(gl, blob, i))  # noqa: E731
    meshes = {}
    for m in gl.meshes:
        prims = []
        for p in m.primitives:
            attrs = {k: acc(v) for k, v in p.attributes.__dict__.items() if v is not None}
            prims.append({"attributes": attrs, "indices": acc(p.indices) if p.indices is not None else None,
                          "material": gl.materials[p.material].name if p.material is not None else None,
                          "mode": p.mode, "count": gl.accessors[p.attributes.POSITION].count})
        meshes[m.name] = prims
    nodes = [{"name": n.name, "mesh": gl.meshes[n.mesh].name if n.mesh is not None else None,
              "skin": n.skin, "children": n.children, "translation": n.translation, "rotation": n.rotation,
              "scale": n.scale, "matrix": n.matrix} for n in gl.nodes]
    skins = [{"joints": [gl.nodes[j].name for j in s.joints], "inverse_binds": acc(s.inverseBindMatrices)}
             for s in gl.skins]
    images = {}
    for im in gl.images or []:
        bv = gl.bufferViews[im.bufferView]
        data = blob[(bv.byteOffset or 0):(bv.byteOffset or 0) + bv.byteLength]
        images[im.name] = {"mimeType": im.mimeType, **image_digest(bytes(data))}
    materials = {m.name: json.loads(json.dumps(m.to_dict(), default=str)) for m in gl.materials}
    tex_image = [gl.images[t.source].name for t in (gl.textures or [])]
    anims = {}
    for an in gl.animations:
        chans = [{"node": gl.nodes[ch.target.node].name, "path": ch.target.path,
                  "input": acc(an.samplers[ch.sampler].input), "output": acc(an.samplers[ch.sampler].output),
                  "interpolation": an.samplers[ch.sampler].interpolation} for ch in an.channels]
        anims[an.name] = {"channels": len(chans), "digest": _h(json.dumps(chans, sort_keys=True))}
    return {"meshes": meshes, "nodes": nodes, "skins": skins, "materials": materials, "texture_images": tex_image,
            "images": images, "animations": anims, "asset_extras": gl.asset.extras,
            "generator": gl.asset.generator, "counts": {"meshes": len(gl.meshes), "nodes": len(gl.nodes),
                                                         "materials": len(gl.materials),
                                                         "images": len(gl.images or []),
                                                         "animations": len(gl.animations)}}


def diff(a, b, path: str = "", out: list | None = None, limit: int = 200) -> list[str]:
    """Paths where two digests differ (nested dicts/lists)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a:
                out.append(f"{path}/{k}: only in new")
            elif k not in b:
                out.append(f"{path}/{k}: only in reference")
            else:
                diff(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"{path}: {str(a)[:60]} != {str(b)[:60]}")
    return out


def numeric_part_diff(ref_dir: Path, new_dir: Path, part_file: str) -> dict:
    """Largest absolute difference per array of one part file (for reporting a mismatch)."""
    out = {}
    with np.load(Path(ref_dir) / part_file) as a, np.load(Path(new_dir) / part_file) as b:
        for k in sorted(set(a.files) | set(b.files)):
            if k not in a.files or k not in b.files:
                out[k] = "missing on one side"
            elif a[k].shape != b[k].shape:
                out[k] = f"shape {a[k].shape} vs {b[k].shape}"
            else:
                d = np.abs(a[k].astype(np.float64) - b[k].astype(np.float64))
                out[k] = float(d.max()) if d.size else 0.0
    return out
