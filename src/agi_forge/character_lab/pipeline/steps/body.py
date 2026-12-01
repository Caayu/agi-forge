"""Stage `body`: anatomy (Anny body, correctives, morphology, ancestry), landmarks and the rest rig with its
weights. Same calls as the approved NPC-01 build; the eye fit moved to the `eyes` stage."""

from __future__ import annotations

import numpy as np

from agi_forge.character_lab.pipeline.files import save_npz, sha256_file


def run(ctx) -> dict:
    from agi_forge.character_lab import morphology_qc
    from agi_forge.character_lab.appearance import face as FA
    from agi_forge.character_lab.backends.anny_backend import AnnyBackend
    from agi_forge.character_lab.generate import morphology_plan
    from agi_forge.character_lab.spec import load_spec
    from agi_forge.character_lab.variation import apply_variation

    spec = load_spec(ctx.build.anatomy_path)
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
    save_npz(ctx.out / "body.npz", pos=m.positions, faces=m.indices, uv=m.texcoords,
             uvi=m.texcoord_indices, eye_l=eye_l, eye_r=eye_r, tongue=tongue,
             rig_heads=rig["heads"], rig_tails=rig["tails"], rig_rolls=rig["rolls"],
             rig_parents=np.array(rig["parents"]), rig_names=np.array(rig["names"]),
             rig_weights=rig["weights"].astype(np.float32))
    # the render/export body part: faces of the Anny eye helpers removed (replaced by the fitted eyes)
    faces = m.indices.astype(np.int64)
    eye_v = np.zeros(len(m.positions), bool)
    eye_v[eye_l] = True
    eye_v[eye_r] = True
    keep = ~eye_v[faces].all(1)
    (ctx.out / "parts").mkdir()
    save_npz(ctx.out / "parts" / "body.npz", pos=m.positions, faces=faces[keep], uv=m.texcoords,
             uvi=m.texcoord_indices[keep])
    ctx.log(f"{m.vertex_count} vertices, {len(rig['names'])} bones, geometry {m.geometry_sha256()[:12]}")
    return {
        "anatomy_spec_sha256": sha256_file(ctx.build.anatomy_path),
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
    }
