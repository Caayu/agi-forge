"""NPC-01 Ulfar: reproducible build of the dressed, textured, rigged character (stages, one process).

    uv run python tools/npc01/build_ulfar.py [--out out/npc01/ulfar] [--size 4096] [--stages body,skin,...]

Stages (each writes into --out and records its inputs, seeds and hashes in build.json):
  body      spec -> body mesh (Anny, correctives, morphology, ancestry), game_engine rig, landmarks, eye fit
  skin      UV-space bake of the skin (albedo PBR + engine, normal, roughness), eyes texture
  hair      scalp hair, beard, moustache, eyebrows and eyelashes as alpha cards + strand atlas
  garments  linen shirt, wool trousers, leather apron, boots, belt with iron buckle + their bakes
  assemble  skin weights for every part, character bundle (npz + json) read by the Blender scripts
Rendering, retargeting and the GLB export run in Blender: tools/npc01/blender_ulfar.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from agi_forge import seeds  # noqa: E402
from agi_forge.character_lab.appearance import bake as BK  # noqa: E402
from agi_forge.character_lab.appearance import eyes as EY  # noqa: E402
from agi_forge.character_lab.appearance import face as FA  # noqa: E402
from agi_forge.character_lab.appearance.face import smoothstep as smooth  # noqa: E402

SPEC = REPO / "specs" / "npc" / "npc-01" / "npc-01.anatomy.json"
APPEARANCE = REPO / "specs" / "npc" / "npc-01" / "npc-01.appearance.json"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


class Build:
    def __init__(self, out: Path, size: int):
        self.out = out
        self.size = size
        out.mkdir(parents=True, exist_ok=True)
        self.record_path = out / "build.json"
        self.record = json.loads(self.record_path.read_text()) if self.record_path.exists() else {}
        self.appearance = json.loads(APPEARANCE.read_text(encoding="utf-8"))
        self.seed = seeds.parse_seed(self.appearance["seed"])

    def save_record(self):
        self.record_path.write_text(json.dumps(self.record, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ body
    def body(self):
        from agi_forge.character_lab.backends.anny_backend import AnnyBackend
        from agi_forge.character_lab.generate import morphology_plan
        from agi_forge.character_lab.spec import load_spec
        from agi_forge.character_lab.variation import apply_variation
        from agi_forge.character_lab import morphology_qc

        t0 = time.perf_counter()
        spec = load_spec(SPEC)
        body, _ = apply_variation(spec.seed, spec.body, spec.body_variation)
        plan = morphology_plan(spec)
        be = AnnyBackend()
        anc = spec.ancestry.normalized() if spec.ancestry is not None else None
        res = be.generate(spec.backend, body, "rest", corrective_profile=spec.corrective_profile,
                          morphology=plan.backend_parameters or None, ancestry=anc)
        integrity = morphology_qc.finish(res) if res.morphology_state is not None else None
        m = res.mesh
        pos = m.positions.astype(np.float64)
        rig = be.game_engine_rig(spec.backend, body, pos, ancestry=anc)
        model = be._model(spec.backend)
        groups = be._rig_files("mpfb2.game_engine")["groups"]
        bmi = model.base_mesh_vertex_indices.cpu().numpy()
        inv = {int(b): i for i, b in enumerate(bmi)}

        def group(name):
            vs = np.concatenate([np.arange(a, b + 1) for a, b in groups[name]])
            return np.array([inv[v] for v in vs if int(v) in inv], dtype=np.int64)

        eye_l, eye_r, tongue = group("helper-l-eye"), group("helper-r-eye"), group("helper-tongue")
        kp = res.landmarks["keypoints"]
        face = FA.measure(pos, eye_l, eye_r, kp)
        excl = np.concatenate([eye_l, eye_r, tongue])
        fits = {s: EY.fit_eye(pos, idx, excl) for s, idx in (("l", eye_l), ("r", eye_r))}
        np.savez_compressed(self.out / "body.npz", pos=m.positions, faces=m.indices, uv=m.texcoords,
                            uvi=m.texcoord_indices, eye_l=eye_l, eye_r=eye_r, tongue=tongue,
                            rig_heads=rig["heads"], rig_tails=rig["tails"], rig_rolls=rig["rolls"],
                            rig_parents=np.array(rig["parents"]), rig_names=np.array(rig["names"]),
                            rig_weights=rig["weights"].astype(np.float32))
        self.record["body"] = {
            "spec": str(SPEC.relative_to(REPO).as_posix()), "spec_sha256": sha(SPEC),
            "geometry_sha256": m.geometry_sha256(), "texcoord_sha256": m.texcoord_sha256(),
            "vertices": m.vertex_count, "triangles": m.triangle_count,
            "height_m": round(float(pos[:, 1].max()), 5),
            "ancestry": res.ancestry and {k: res.ancestry[k] for k in ("weights_normalized", "max_displacement_mm")},
            "ancestry_advisory": res.ancestry and res.ancestry.get("advisory_vs_default_ancestry"),
            "morphology_integrity": integrity,
            "rig": {"profile": rig["profile"], "bones": len(rig["names"]), "source_files_sha256": rig["source_files_sha256"],
                    "morphology_joint_shift_max_mm": rig["morphology_joint_shift_max_mm"],
                    "cross_side_weights_removed": rig["cross_side_weights_removed"], "license": rig["license"]},
            "landmarks": face.to_dict(),
            "eyes": {s: f.to_dict() for s, f in fits.items()},
            "seconds": round(time.perf_counter() - t0, 2),
        }
        self.save_record()
        log("body", m.vertex_count, "verts; eye radius mm", {s: round(f.radius * 1000, 2) for s, f in fits.items()},
            "helper penetration mm", {s: round(f.helper_penetration_mm, 2) for s, f in fits.items()})

    def load_body(self):
        d = np.load(self.out / "body.npz")
        rec = self.record["body"]
        lm = {k: (np.array(v) if isinstance(v, list) else v) for k, v in rec["landmarks"].items()}
        face = FA.Face(**lm)
        joints = {str(n): h for n, h in zip(d["rig_names"], d["rig_heads"])}
        return d, face, joints

    # ------------------------------------------------------------------ skin
    def skin(self):
        from agi_forge.character_lab.appearance.skin import Limbs, bake_skin

        t0 = time.perf_counter()
        d, face, joints = self.load_body()
        pos, faces = d["pos"].astype(np.float64), d["faces"].astype(np.int64)
        keep = np.ones(len(faces), bool)
        bake = BK.rasterize(pos, faces, d["uv"], d["uvi"], self.size)
        log("rasterized", len(bake.pos), "texels; face texel mm",
            float(np.median(bake.texel_mm[FA.head_weight(face, bake.pos.astype(np.float64)) > 0.9])))
        maps = bake_skin(bake, (self.seed, face, Limbs(joints), pos, faces))
        tex = self.out / "textures"
        tex.mkdir(exist_ok=True)
        BK.save_png(tex / "skin_albedo.png", bake.image(maps["albedo_srgb"]))
        BK.save_png(tex / "skin_albedo_engine.png", bake.image(maps["engine_albedo_srgb"]))
        BK.save_png(tex / "skin_normal.png", bake.image(BK.encode_normal(maps["normal"]), fill=0.5))
        BK.save_png(tex / "skin_roughness.png", bake.image(maps["roughness"], fill=0.5))
        BK.save_png(tex / "skin_cavity.png", bake.image(1 - maps["cavity"], fill=1.0))
        np.save(self.out / "skin_height_preview.npy", bake.image(maps["height"])[::4, ::4])
        # eyes
        el, rl, hl = EY.eye_texture(self.seed, 1024)
        BK.save_png(tex / "eye_albedo.png", el)
        BK.save_png(tex / "eye_roughness.png", rl)
        del keep, hl
        self.record["skin"] = {"size": self.size, "texels": int(len(bake.pos)),
                               "maps": {p.name: sha(p) for p in sorted(tex.glob("*.png"))},
                               "seed_streams": "appearance.skin.*, appearance.eyes.*",
                               "seconds": round(time.perf_counter() - t0, 1)}
        self.save_record()
        log("skin done", round(time.perf_counter() - t0, 1), "s")


    # ------------------------------------------------------------------ hair
    def hair(self):
        from agi_forge.character_lab.appearance import hair as HR
        from agi_forge.character_lab.appearance import groom_ulfar as GU

        t0 = time.perf_counter()
        d, face, joints = self.load_body()
        scar = (face.eye_l + np.array([0.004, 0.019, 0.012]), np.array([0.45, -0.89, 0.0]) / np.hypot(0.45, 0.89))
        groom = GU.groom_ulfar(self.seed, d["pos"], d["faces"], face, self.record["body"]["eyes"], scar=scar)
        tex = self.out / "textures"
        tex.mkdir(exist_ok=True)
        parts_dir = self.out / "parts"
        parts_dir.mkdir(exist_ok=True)
        atlases = {"hair": (GU.SCALP_STYLES, 256, 1024, "appearance.hair.atlas.scalp"),
                   "beard": (GU.BEARD_STYLES, 256, 512, "appearance.hair.atlas.beard"),
                   "fine": (GU.FINE_STYLES, 128, 256, "appearance.hair.atlas.fine")}
        for name, (styles, cw, h, stream) in atlases.items():
            img = HR.draw_atlas(self.seed, stream, styles, cell_w=cw, height=h)
            BK.save_png(tex / f"{name}_atlas.png", img)
            # engine copy: the AGI Engine alpha-tests at a fixed 0.5 (LitForward PSMainCutout); coverage 0.3 in the
            # blended atlas becomes the cut, so strands keep their width after mip-mapping
            eng = img.copy()
            eng[..., 3] = np.clip(eng[..., 3] / 0.6, 0, 1)
            BK.save_png(tex / f"{name}_atlas_engine.png", eng)
        groups = {"hair_scalp": ("scalp", "hair", len(GU.SCALP_STYLES)), "hair_tail": ("tail", "hair", len(GU.SCALP_STYLES)),
                  "beard": ("beard", "beard", len(GU.BEARD_STYLES)), "brows": ("brows", "fine", len(GU.FINE_STYLES)),
                  "lashes": ("lashes", "fine", len(GU.FINE_STYLES))}
        parts, counts = [], {}
        for part, (grp, mat, cols) in groups.items():
            P, N, UV, T, _ = HR.card_mesh(groom.groups[grp], cols)
            np.savez_compressed(parts_dir / f"{part}.npz", pos=P, faces=T, uv=UV, nrm=N)
            parts.append({"name": part, "file": f"parts/{part}.npz", "material": mat, "weights": "nearest_head",
                          "cards": len(groom.groups[grp])})
            counts[part] = {"cards": len(groom.groups[grp]), "vertices": int(len(P)), "triangles": int(len(T))}
        P, T, UV, N = groom.extras["hair_tie"]
        np.savez_compressed(parts_dir / "hair_tie.npz", pos=P.astype(np.float32), faces=T, uv=UV, nrm=N.astype(np.float32))
        parts.append({"name": "hair_tie", "file": "parts/hair_tie.npz", "material": "leather_tie", "weights": "nearest_head"})
        mats = {"hair": {"albedo": "textures/hair_atlas.png", "engine_albedo": "textures/hair_atlas_engine.png",
                         "alpha_from_albedo": True, "alpha_clip": 0.45,
                         "roughness": 0.42, "sheen": 0.3, "specular": 0.35},
                "beard": {"albedo": "textures/beard_atlas.png", "engine_albedo": "textures/beard_atlas_engine.png",
                          "alpha_from_albedo": True, "alpha_clip": 0.45,
                          "roughness": 0.5, "sheen": 0.3, "specular": 0.3},
                "fine": {"albedo": "textures/fine_atlas.png", "engine_albedo": "textures/fine_atlas_engine.png",
                         "alpha_from_albedo": True, "alpha_clip": 0.4,
                         "roughness": 0.45, "specular": 0.3},
                "leather_tie": {"color": [0.12, 0.075, 0.045], "roughness": 0.6}}
        (self.out / "parts_hair.json").write_text(json.dumps({"parts": parts, "materials": mats}, indent=1))
        self.record["hair"] = {"groom": groom.report, "parts": counts,
                               "atlases": {f"{n}_atlas.png": sha(tex / f"{n}_atlas.png") for n in atlases},
                               "seed_streams": "appearance.hair.*", "seconds": round(time.perf_counter() - t0, 1)}
        self.save_record()
        log("hair", counts, round(time.perf_counter() - t0, 1), "s")

    # ------------------------------------------------------------------ garments
    def garments(self):
        from agi_forge.character_lab.appearance import outfit_ulfar as OU

        t0 = time.perf_counter()
        d, face, joints = self.load_body()
        names = [str(n) for n in d["rig_names"]]
        parts = OU.build_outfit(self.seed, d["pos"], d["faces"], d["uv"], d["uvi"], d["rig_weights"], names, joints)
        parts_dir = self.out / "parts"
        parts_dir.mkdir(exist_ok=True)
        mat_of = {"shirt": "linen", "shirt_skirt": "linen_skirt", "cuff_l": "linen_cuff", "cuff_r": "linen_cuff",
                  "trousers": "wool", "boots": "boot_leather", "apron": "apron_leather", "apron_strap_l": "strap_leather",
                  "apron_strap_r": "strap_leather", "belt": "belt_leather", "belt_tongue": "strap_leather",
                  "buckle": "iron"}
        out, info = [], {}
        for name, p in parts.items():
            extra = {} if p.weights is None else {"weights": p.weights.astype(np.float32)}
            np.savez_compressed(parts_dir / f"{name}.npz", pos=p.pos.astype(np.float32), faces=p.faces, uv=p.uv,
                                uvi=p.uvi, **extra)
            mat = mat_of.get(name, "boot_band" if name.startswith("boot_band") else "linen")
            out.append({"name": name, "file": f"parts/{name}.npz", "material": mat,
                        "weights": "own" if p.weights is not None else "garment_rule", "subdivide": 1 if name in
                        ("shirt", "trousers", "boots", "apron", "shirt_skirt") else 0})
            info[name] = {**p.info, "vertices": int(len(p.pos)), "triangles": int(len(p.faces))}
        mats = self.garment_materials()
        (self.out / "parts_garments.json").write_text(json.dumps({"parts": out, "materials": mats}, indent=1))
        self.record["garments"] = {"parts": info, "seconds": round(time.perf_counter() - t0, 1)}
        self.save_record()
        log("garments", {k: v["vertices"] for k, v in info.items()}, round(time.perf_counter() - t0, 1), "s")

    def garment_materials(self):
        tex = self.out / "textures"
        def m(name, colour, rough, **kw):
            spec = {"color": colour, "roughness": rough, **kw}
            if (tex / f"{name}_albedo.png").exists():
                spec.update({"albedo": f"textures/{name}_albedo.png", "normal": f"textures/{name}_normal.png",
                             "roughness_map": f"textures/{name}_roughness.png"})
                if (tex / f"{name}_albedo_engine.png").exists():
                    spec["engine_albedo"] = f"textures/{name}_albedo_engine.png"
            return spec
        g = self.appearance["garments"]
        return {"linen": m("linen", g["shirt"]["colour_srgb"], 0.8, sheen=0.4),
                "linen_skirt": m("linen_skirt", g["shirt"]["colour_srgb"], 0.8, sheen=0.4),
                "linen_cuff": m("linen_cuff", g["shirt"]["colour_srgb"], 0.8, sheen=0.4),
                "wool": m("wool", g["trousers"]["colour_srgb"], 0.9, sheen=0.6),
                "boot_leather": m("boot_leather", g["boots"]["colour_srgb"], 0.55),
                "apron_leather": m("apron_leather", g["apron"]["colour_srgb"], 0.5),
                "strap_leather": m("strap_leather", g["belt"]["colour_srgb"], 0.55),
                "belt_leather": m("belt_leather", g["belt"]["colour_srgb"], 0.5),
                "boot_band": m("boot_band", [0.16, 0.10, 0.06], 0.6),
                "iron": {"color": [0.16, 0.155, 0.15], "roughness": 0.5, "metallic": 1.0}}

    # ------------------------------------------------------------------ garment textures
    def garment_textures(self):
        from agi_forge.character_lab.appearance import cloth as CL
        from agi_forge.character_lab.appearance import outfit_ulfar as OU

        t0 = time.perf_counter()
        d, face, joints = self.load_body()
        g = self.appearance["garments"]
        colours = {"linen": g["shirt"]["colour_srgb"], "wool": g["trousers"]["colour_srgb"],
                   "apron": g["apron"]["colour_srgb"], "boots": g["boots"]["colour_srgb"],
                   "belt": g["belt"]["colour_srgb"], "band": [0.16, 0.10, 0.06]}
        mats_args = (self.seed, {k: np.asarray(v) for k, v in joints.items()}, colours, OU.apron_edge_distance)
        tex = self.out / "textures"
        plan = {"shirt": ("linen", self.size), "shirt_skirt": ("linen_skirt", 2048), "cuff_l": ("linen_cuff", 1024),
                "cuff_r": ("linen_cuff", 1024), "trousers": ("wool", self.size), "boots": ("boot_leather", self.size),
                "apron": ("apron_leather", 2048), "belt": ("belt_leather", 1024)}
        done = {}
        for part, (material, size) in plan.items():
            z = np.load(self.out / "parts" / f"{part}.npz")
            bake = BK.rasterize(z["pos"], z["faces"], z["uv"], z["uvi"], size)
            maps = CL.bake_cloth(bake, mats_args, material)
            stem = f"{part}"
            BK.save_png(tex / f"{stem}_albedo.png", bake.image(maps["albedo_srgb"]))
            BK.save_png(tex / f"{stem}_albedo_engine.png", bake.image(maps["engine_albedo_srgb"]))
            BK.save_png(tex / f"{stem}_normal.png", bake.image(BK.encode_normal(maps["normal"]), fill=0.5))
            BK.save_png(tex / f"{stem}_roughness.png", bake.image(maps["roughness"], fill=0.8))
            done[part] = {"material": material, "size": size, "texels": int(len(bake.pos))}
            log("baked", part, size, len(bake.pos))
        self.record["garment_textures"] = {"parts": done, "maps": {p.name: sha(p) for p in sorted(tex.glob("*.png"))
                                                                    if p.name.split("_albedo")[0].split("_normal")[0].split("_roughness")[0] in plan},
                                           "seed_streams": "appearance.cloth.*", "seconds": round(time.perf_counter() - t0, 1)}
        self.save_record()
        # re-write the garment parts' materials now that the textures exist
        pj = json.loads((self.out / "parts_garments.json").read_text())
        for p_ in pj["parts"]:
            if p_["name"] in plan:
                p_["material"] = "tex_" + p_["name"]
                base = pj["materials"].get(plan[p_["name"]][0], {})
                pj["materials"]["tex_" + p_["name"]] = {**{k: v for k, v in base.items() if k not in ("albedo", "normal", "roughness_map", "engine_albedo")},
                                                       "albedo": f"textures/{p_['name']}_albedo.png",
                                                       "engine_albedo": f"textures/{p_['name']}_albedo_engine.png",
                                                       "normal": f"textures/{p_['name']}_normal.png",
                                                       "roughness_map": f"textures/{p_['name']}_roughness.png"}
        (self.out / "parts_garments.json").write_text(json.dumps(pj, indent=1))
        log("garment textures", round(time.perf_counter() - t0, 1), "s")

    # ------------------------------------------------------------------ weights
    def weights(self):
        """Dense skin weights of every part, stored in the part npz as `skin_weights` (by rule; see the docs).
        `weights` in a part npz is only the source written by a construction (shells inherit the body's)."""
        from agi_forge.character_lab import rig as R

        t0 = time.perf_counter()
        d, face, joints = self.load_body()
        names = [str(n) for n in d["rig_names"]]
        J = len(names)
        ix = {n: i for i, n in enumerate(names)}
        body_pos, body_faces, body_w = d["pos"].astype(float), d["faces"].astype(np.int64), d["rig_weights"].astype(float)
        bundle = json.loads((self.out / "bundle.json").read_text())
        side = np.array([1 if n.endswith("_l") else -1 if n.endswith("_r") else 0 for n in names])
        report = {}

        def onehot(n, rows):
            w = np.zeros((rows, J))
            w[:, ix[n]] = 1
            return w

        def restricted(points, allowed):
            w, dist = R.closest_point_weights(body_pos, body_faces, body_w, points)
            keep = np.zeros(J, bool)
            keep[[ix[a] for a in allowed]] = True
            w[:, ~keep] = 0
            bad = w.sum(1) <= 1e-9
            w[bad, ix[allowed[0]]] = 1
            return w / w.sum(1, keepdims=True), dist

        def laplacian_w(w, F_, it=6):
            from agi_forge.character_lab.appearance.garments import laplacian
            w = laplacian(w, F_, it, lam=0.5)
            return w / w.sum(1, keepdims=True)

        def blend(rows, spec):
            w = np.zeros((rows, J))
            for n, val in spec.items():
                w[:, ix[n]] += val
            return w / np.maximum(w.sum(1, keepdims=True), 1e-12)

        for part in bundle["parts"]:
            name = part["name"]
            f = self.out / part["file"]
            z = dict(np.load(f))
            P = z["pos"].astype(float)
            n = len(P)
            y, x = P[:, 1], P[:, 0]
            if name == "body":
                w = body_w
            elif "weights" in z:
                w = z["weights"].astype(float)
            elif name in ("eye_l", "eye_r", "hair_scalp", "brows", "lashes", "hair_tie"):
                w = onehot("head", n)
            elif name == "beard":
                # below the jaw the beard rests on the neck: blend toward neck_01 so a lowered head does not push
                # it into the throat
                s = smooth(face.menton[1] + 0.01, face.menton[1] - 0.04, y)
                w = blend(n, {"head": 1 - 0.55 * s, "neck_01": 0.55 * s})
            elif name == "hair_tail":
                ty = self.record["hair"]["groom"]["tie_point"][1]
                s = np.clip((ty - y) / 0.17, 0, 1)
                w = blend(n, {"head": np.clip(1 - 1.6 * s, 0, 1), "neck_01": 0.6 * s,
                              "spine_03": np.clip(1.2 * s - 0.4, 0, None)})
            elif name in ("shirt_skirt", "apron"):
                # closest skin point (pelvis, spine and legs only), smoothed along the garment so the part between
                # the legs takes both thighs, then blended with a hip-anchored rule toward the waist
                wc, _ = restricted(P, ["pelvis", "spine_01", "spine_02", "thigh_l", "thigh_r", "calf_l", "calf_r"])
                F_ = z["faces"].astype(np.int64)
                from agi_forge.character_lab.appearance.garments import laplacian
                wc = laplacian(wc, F_, 40, lam=0.5)
                wc /= wc.sum(1, keepdims=True)
                top = 1.0 if name == "shirt_skirt" else 1.06
                s = smooth(top, 0.80, y)
                wr = blend(n, {"pelvis": 1.0})
                w = wr * (1 - s[:, None]) + wc * s[:, None]
                if name == "apron":  # the bib follows the chest
                    up = smooth(1.04, 1.2, y)
                    wb = blend(n, {"spine_02": 0.5, "spine_03": 0.5})
                    w = w * (1 - up[:, None]) + wb * up[:, None]
            elif name == "belt":
                w, _ = restricted(P, ["pelvis", "spine_01", "spine_02"])
                w = laplacian_w(w, z["faces"].astype(np.int64))
            elif name in ("buckle", "belt_tongue"):
                front = np.array([[0.0, 1.015, P[:, 2].max()]])
                wf, _ = restricted(front, ["pelvis", "spine_01", "spine_02"])
                w = np.repeat(wf, n, 0)
            elif name.startswith("apron_strap"):
                w, _ = restricted(P, ["spine_03", "neck_01", "clavicle_l", "clavicle_r", "spine_02"])
            elif name.startswith("cuff_"):
                s_ = name[-1]
                w, _ = restricted(P, [f"lowerarm_{s_}", f"upperarm_{s_}", f"hand_{s_}"])
            elif name.startswith("boot_band_"):
                s_ = name[len("boot_band_")]
                w, _ = restricted(P, [f"calf_{s_}", f"foot_{s_}"])
            else:
                raise RuntimeError(f"no weight rule for part {name}")
            # no influence from the opposite side outside a 3 cm midline band; the skirt and the apron hang across
            # both legs by construction, so their blend of the two thighs is kept (smoothed, not cross-talk)
            spans_both = name in ("shirt_skirt", "apron")
            wrong = (np.abs(x)[:, None] > 0.03) & (np.sign(x)[:, None] * side[None, :] < 0) & (not spans_both)
            removed = int((w * wrong > 1e-6).any(1).sum())
            w = np.where(wrong, 0.0, w)
            bad = w.sum(1) <= 1e-9
            if bad.any():
                raise RuntimeError(f"{name}: {int(bad.sum())} vertices lost every influence")
            w = w / w.sum(1, keepdims=True)
            z["skin_weights"] = w.astype(np.float32)
            np.savez_compressed(f, **z)
            top = -np.sort(-w, axis=1)
            report[name] = {"vertices": n, "max_influences": int((w > 1e-4).sum(1).max()),
                            "dropped_by_top4_max": round(float(top[:, 4:].sum(1).max()) if J > 4 else 0.0, 5),
                            "cross_side_removed": removed}
        self.record["weights"] = {"parts": report, "seconds": round(time.perf_counter() - t0, 1)}
        self.save_record()
        log("weights", {k: v["max_influences"] for k, v in report.items()})

    # ------------------------------------------------------------------ assemble
    def assemble(self):
        """Bundle for Blender and the exporter: parts (npz), materials (json) and landmarks."""
        d, face, joints = self.load_body()
        parts_dir = self.out / "parts"
        parts_dir.mkdir(exist_ok=True)
        faces = d["faces"].astype(np.int64)
        eye_v = np.zeros(len(d["pos"]), bool)
        eye_v[d["eye_l"]] = True
        eye_v[d["eye_r"]] = True
        keep = ~eye_v[faces].all(1)  # the Anny eye helpers are replaced by fitted eyes
        parts, materials = [], {}
        np.savez_compressed(parts_dir / "body.npz", pos=d["pos"], faces=faces[keep], uv=d["uv"],
                            uvi=d["uvi"][keep])
        parts.append({"name": "body", "file": "parts/body.npz", "material": "skin", "subdivide": 1,
                      "weights": "body"})
        materials["skin"] = {"albedo": "textures/skin_albedo.png", "engine_albedo": "textures/skin_albedo_engine.png",
                             "normal": "textures/skin_normal.png", "roughness_map": "textures/skin_roughness.png",
                             "sss": 0.2, "sss_radius": [1.0, 0.4, 0.25], "sss_scale": 0.0035, "specular": 0.5}
        for s in ("l", "r"):
            ef = self.record["body"]["eyes"][s]
            fit = EY.EyeFit(np.array(ef["centre"]), ef["radius_mm"] / 1000, np.array(ef["gaze"]), ef["clearance_mm"],
                            0, 0, 0, 0)
            pts, nrm, uv, tris = EY.eyeball_mesh(fit)
            np.savez_compressed(parts_dir / f"eye_{s}.npz", pos=pts.astype(np.float32), faces=tris, uv=uv,
                                nrm=nrm.astype(np.float32))
            parts.append({"name": f"eye_{s}", "file": f"parts/eye_{s}.npz", "material": "eye", "weights": "head"})
        materials["eye"] = {"albedo": "textures/eye_albedo.png", "roughness": 0.08, "coat": 1.0,
                            "coat_roughness": 0.02, "sss": 0.05, "specular": 0.5}
        for extra in sorted(self.out.glob("parts_*.json")):  # hair, garments
            ex = json.loads(extra.read_text(encoding="utf-8"))
            parts += ex["parts"]
            materials.update(ex["materials"])
        from PIL import Image

        exp_dir = self.out / "textures" / "2k"
        exp_dir.mkdir(parents=True, exist_ok=True)
        export_materials = {}
        for mname, spec in materials.items():
            e = dict(spec)
            for key in ("albedo", "engine_albedo", "normal", "roughness_map", "alpha"):
                if key in spec:
                    src = self.out / spec[key]
                    dst = exp_dir / Path(spec[key]).name
                    if not dst.exists() or dst.stat().st_mtime < src.stat().st_mtime:
                        im = Image.open(src)
                        if max(im.size) > 2048:
                            k = 2048 / max(im.size)
                            im = im.resize((round(im.size[0] * k), round(im.size[1] * k)), Image.LANCZOS)
                        im.save(dst)
                    e[key] = "textures/2k/" + dst.name
            export_materials[mname] = e
        bundle = {"character_id": "npc-01-ulfar", "parts": parts, "materials": materials,
                  "landmarks": self.record["body"]["landmarks"],
                  "rig": {"names": [str(x) for x in d["rig_names"]], "parents": d["rig_parents"].tolist(),
                          "heads": d["rig_heads"].tolist(), "tails": d["rig_tails"].tolist(),
                          "rolls": d["rig_rolls"].tolist()}}
        (self.out / "bundle.json").write_text(json.dumps(bundle, indent=1), encoding="utf-8")
        (self.out / "bundle_export.json").write_text(json.dumps({**bundle, "materials": export_materials}, indent=1),
                                                     encoding="utf-8")
        log("bundle", [p["name"] for p in parts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "out" / "npc01" / "ulfar"))
    ap.add_argument("--size", type=int, default=4096)
    ap.add_argument("--stages", default="body,skin")
    a = ap.parse_args()
    b = Build(Path(a.out), a.size)
    for st in a.stages.split(","):
        log("stage", st)
        getattr(b, st)()


if __name__ == "__main__":
    main()
