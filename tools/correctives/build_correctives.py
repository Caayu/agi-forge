"""Build the data of the corrective profile agi-forge.correctives.v1 (v0.2B B1). Deterministic.

  uv run python tools/correctives/build_correctives.py [OUT_DIR]

Default OUT_DIR: src/agi_forge/character_lab/data/correctives/agi-forge.correctives.v1
Writes one `<id>.json` per corrective (`agi-forge.corrective-field` 1) and `manifest.json`.
No timestamps or timings are written, so a rebuild in the declared environment is
byte-identical (tests/test_correctives_data.py rebuilds and compares). The build log
(timings, per-body training results) goes to stdout.

Algorithm `agi-forge.corrective-generator.v2` (investigation §3, docs/CORRECTIVES_v0.2B_B1.md).
v2 (data r2) replaces v1 (data r1) after round 1: the toe region covers all toes, every adjacent
toe pair is separated in training and any pair left (e.g. inside toe 2) goes through the
pair-plane separation with Y fixed; training samples r2 (tools/correctives/samples.py).

1. Regions, from the model itself:
   - toes: vertices whose dominant skinning bone is toe1-* .. toe5-* (each foot); detection on
     the triangles of each foot (dominant bone foot.* or toe*-*);
   - mouth: body-component vertices moved > 0.1 mm by any `mouth-*` local change at +-1
     (male, 30 y, other controls 0.5); detection on the triangles inside it.
2. Per-body separation fields of the TRAINING bodies (tools/correctives/samples.py) on the
   production rest geometry:
   - toes: harmonic field on all toes; Dirichlet targets on vertices closer than 0.3 mm to (or
     behind) the surface of the adjacent toe, along that surface's normal, Y = 0; iterated; then
     pair-plane separation (Y fixed) for any pair the adjacency rule does not see;
   - lips: harmonic field on the mouth region; vertices behind the other triangle's plane pushed
     along its normal by half the pair depth plus 0.3 mm (`correctives.separate`); iterated.
3. Least squares per coordinate: D(b) = sum_k g_k(b) C_k with the backend's own gates
   (`anny_backend.corrective_gates`); support = vertices with a non-zero coefficient.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "probes"))
import morph_probe_lib as L  # noqa: E402
import samples as S  # noqa: E402

from agi_forge.character_lab import correctives as C  # noqa: E402
from agi_forge.character_lab.backends.anny_backend import (  # noqa: E402
    CORRECTIVE_GATE_MODELS,
    SUPPORTED_VERSION,
    AnnyBackend,
    corrective_gates,
)
from agi_forge.character_lab.morphology import CORRECTIVE_PROFILE_V1, CORRECTIVE_PROFILES  # noqa: E402

GENERATOR = "agi-forge.corrective-generator.v2"
DATA_REVISION = "r2"  # r1: commit 03cd8e9, failed CL-B04 in round 1 (artifacts/v0.2B/correctives/round1)
DEFAULT_OUT = L.REPO / "src/agi_forge/character_lab/data/correctives" / CORRECTIVE_PROFILE_V1
TOE_MARGIN = 3e-4
TOE_MAX_ITER = 12
LIP_MAX_ITER = 15
SIDES = ("L", "R")


def toe_separation(pm, pos, toe, toe_tris, toe_field):
    """Adjacent-toe field (generalizes defect_correctives.Toes.separate to toes 1-5), then the pair-plane
    separation with Y fixed for leftovers. Both feet."""
    total, cur = np.zeros_like(pos), pos.copy()
    lap = C.laplacian(pm.faces, pm.n)
    foot_tris = {s: toe_tris[("foot", s)] for s in SIDES}
    region = np.concatenate([toe[(s, k)] for s in SIDES for k in range(1, 6)])
    it = 0
    for it in range(1, TOE_MAX_ITER + 1):
        if it > 1 and all(len(C.region_pairs(cur, pm.faces, foot_tris[s])) == 0 for s in SIDES):
            it -= 1
            break
        vn = L.vertex_normals(cur, pm.faces)
        fixed = {}
        for s in SIDES:
            for a in range(1, 5):
                for x, y in ((a + 1, a), (a, a + 1)):
                    vid = toe[(s, x)]
                    sd, q, nrm = L.signed_distance_to_surface(cur[vid], cur, pm.faces, toe_tris[(s, y)], vn)
                    hit = (sd < TOE_MARGIN) & (np.linalg.norm(cur[vid] - q, axis=1) < 4e-3)
                    for i in np.flatnonzero(hit):
                        v = (TOE_MARGIN - sd[i]) * 0.5 * nrm[i] * 1.2
                        v[1] = 0.0
                        fixed[int(vid[i])] = fixed.get(int(vid[i]), 0) + v
        if not fixed:
            break
        d = C.harmonic(lap, region, fixed, pm.n)
        cur, total = cur + d, total + d
    regions = {f"foot_{s}": foot_tris[s] for s in SIDES}
    extra, it2 = C.separate(cur, pm.faces, toe_field, regions)
    return total + extra, it, it2


DOMAIN_GRID = "sex_morph and height 0..1 step 0.02, age 18..90 step 6 years (field only, before any reserve)"


def domain_max(coef, fid):
    """Max |D(b)| of a field over a dense grid of the body domain (the gates depend only on sex, height, age)."""
    worst = 0.0
    for age in range(18, 91, 6):
        for s in np.linspace(0, 1, 51):
            g = np.array([corrective_gates(S.body(age=age, sex=s, height=h))[fid] for h in np.linspace(0, 1, 51)])
            d = np.einsum("hk,ksc->hsc", g, coef)
            worst = max(worst, float(np.linalg.norm(d, axis=2).max()))
        if fid.startswith("toes"):
            break  # toe gates do not depend on age
    return worst


def mouth_region(pm):
    z = pm.ungrounded(L.body())
    moved = np.zeros(pm.n, dtype=bool)
    labels = sorted(lbl for lbl in pm.labels if lbl.startswith("mouth-"))
    for lbl in labels:
        for sgn in (-1.0, 1.0):
            moved |= np.linalg.norm(pm.ungrounded(L.body(), lc={lbl: sgn}) - z, axis=1) > 1e-4
    return np.flatnonzero(moved & pm.body_mask), labels


def fit(gates_list, fields):
    G = np.array(gates_list)
    D = np.stack(fields)  # (k, n, 3)
    coef = np.linalg.lstsq(G, D.reshape(len(D), -1), rcond=None)[0].reshape(G.shape[1], -1, 3)
    support = np.flatnonzero(np.abs(coef).max(axis=(0, 2)) > 0)
    return support, coef[:, support]


def main(out_dir: str | None = None) -> int:
    out = Path(out_dir) if out_dir else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    pm = L.ProbeModel()
    if not np.array_equal(pm.rest(L.body()), pm.rest(L.body(), production=True)):
        raise SystemExit("probe model rest geometry differs from production at zero")
    backend = AnnyBackend()
    ref = L.REF
    topo = C.topology_sha256(pm.static["indices"], pm.n)
    source = backend.source_model_sha256(ref, pm.base)
    log: dict = {"timings_s": {}}

    def rest(b):
        return pm.rest(b, production=True)

    # ---------------------------------------------------------------- regions
    toe = {(s, k): pm.vertex_set(rf"toe{k}-\d\.{s}") for s in SIDES for k in range(1, 6)}
    toe_tris = {(s, k): pm.tris_within(v) for (s, k), v in toe.items()}
    for s in SIDES:
        toe_tris[("foot", s)] = pm.tris_within(pm.vertex_set(rf"(foot|toe\d-\d)\.{s}"))
    mouth_v, mouth_labels = mouth_region(pm)
    mouth_t = pm.tris_within(mouth_v)

    # ---------------------------------------------------------------- toes
    t0 = time.perf_counter()
    gates, fields, train_log = [], [], {}
    all_toes = np.sort(np.concatenate([toe[(s, k)] for s in SIDES for k in range(1, 6)]))
    toe_stub = C.FieldData(id="toes.lateral_separation", addresses="CL-B04", gate_bases=(), support=np.zeros(0, int),
                           deltas=np.zeros((0, 0, 3)), detect_regions={}, separation_vertices=all_toes,
                           fixed_axes=(1,), sha256="")
    for name, b in S.TOES_TRAINING_R2.items():
        pos = rest(b)
        d, it, it2 = toe_separation(pm, pos, toe, toe_tris, toe_stub)
        gates.append(corrective_gates(b)["toes.lateral_separation"])
        fields.append(d)
        after = pos + d
        train_log[name] = {"iterations": it, "pair_plane_iterations": it2, "max_displacement_mm": round(float(np.linalg.norm(d, axis=1).max() * 1000), 4),
                           "pairs_before": {s: int(len(C.region_pairs(pos, pm.faces, toe_tris[("foot", s)]))) for s in SIDES},
                           "pairs_after": {s: int(len(C.region_pairs(after, pm.faces, toe_tris[("foot", s)]))) for s in SIDES}}
    toe_support, toe_coef = fit(gates, fields)
    log["toes_training"] = train_log
    log["timings_s"]["toes"] = round(time.perf_counter() - t0, 2)

    # ---------------------------------------------------------------- lips
    t0 = time.perf_counter()
    lip_doc_regions = {"mouth": mouth_t}
    lip_stub = C.FieldData(id="lips.commissure_separation", addresses="CL-B03", gate_bases=(), support=np.zeros(0, int),
                           deltas=np.zeros((0, 0, 3)), detect_regions=lip_doc_regions, separation_vertices=mouth_v,
                           fixed_axes=(), sha256="")
    gates, fields, train_log = [], [], {}
    for name, b in S.LIPS_TRAINING_R2.items():
        pos = rest(b)
        d, it = C.separate(pos, pm.faces, lip_stub, lip_doc_regions, max_iterations=LIP_MAX_ITER)
        gates.append(corrective_gates(b)["lips.commissure_separation"])
        fields.append(d)
        train_log[name] = {"iterations": it, "max_displacement_mm": round(float(np.linalg.norm(d, axis=1).max() * 1000), 4),
                           "pairs_before": int(len(C.region_pairs(pos, pm.faces, mouth_t))),
                           "pairs_after": int(len(C.region_pairs(pos + d, pm.faces, mouth_t)))}
    lip_support, lip_coef = fit(gates, fields)
    log["lips_training"] = train_log
    log["timings_s"]["lips"] = round(time.perf_counter() - t0, 2)

    # ---------------------------------------------------------------- write
    contract = {c.id: c for c in CORRECTIVE_PROFILES[CORRECTIVE_PROFILE_V1]}
    gen = f"{GENERATOR} (tools/correctives/build_correctives.py)"
    docs = {
        "toes.lateral_separation": C.field_document(
            id="toes.lateral_separation", addresses="CL-B04", profile=CORRECTIVE_PROFILE_V1,
            gate_model="D = s(1-h) C1 + s h C2 + 4s(1-s)(1-h) C3 + 4s(1-s) h C4; s = Anny female weight, "
                       "h = Anny max-height weight",
            gate_bases=list(CORRECTIVE_GATE_MODELS["toes.lateral_separation"]), support=toe_support, deltas=toe_coef,
            detect_regions={"left_foot": toe_tris[("foot", "L")], "right_foot": toe_tris[("foot", "R")]},
            separation_vertices=all_toes,
            fixed_axes=[1], region=contract["toes.lateral_separation"].region, generator=gen),
        "lips.commissure_separation": C.field_document(
            id="lips.commissure_separation", addresses="CL-B03", profile=CORRECTIVE_PROFILE_V1,
            gate_model="D = (1-s)(1-h) C1 + (1-s)(1-h) w_old C2 + s(1-h) w_old C3; Anny male/female, min-height "
                       "and old weights",
            gate_bases=list(CORRECTIVE_GATE_MODELS["lips.commissure_separation"]), support=lip_support, deltas=lip_coef,
            detect_regions={"mouth": mouth_t}, separation_vertices=mouth_v, fixed_axes=[],
            region=contract["lips.commissure_separation"].region, generator=gen),
    }
    entries = []
    for fid, doc in docs.items():
        raw = C.canonical_bytes(doc)
        fname = f"{fid}.json"
        (out / fname).write_bytes(raw)
        coef = C.decode_array(doc["deltas"], fid)
        grid_max = domain_max(coef, fid)
        train = log["toes_training" if fid.startswith("toes") else "lips_training"]
        entries.append({
            "id": fid, "file": fname, "sha256": C.sha256_bytes(raw), "addresses": doc["addresses"], "region": doc["region"],
            "gate_model": doc["gate_model"], "gate_bases": doc["gate_bases"],
            "support_vertices": int(len(C.decode_array(doc["support_vertices"], fid))),
            "separation_vertices": int(len(C.decode_array(doc["separation_vertices"], fid))),
            "detect_triangles": {k: int(len(C.decode_array(v, fid))) for k, v in doc["detect_regions"].items()},
            "max_displacement_mm": {
                "max_over_domain_grid": round(grid_max * 1000, 4),
                "domain_grid": DOMAIN_GRID,
                "per_basis": [round(float(np.linalg.norm(c, axis=1).max() * 1000), 4) for c in coef],
                "training_per_body_max": round(max(v["max_displacement_mm"] for v in train.values()), 4),
                "contract_limit_mm_field_plus_reserve": contract[fid].max_displacement_mm},
            "training_results": train,
        })
    prov = json.loads((L.REPO / "provenance/anny-0.6.2.manifest.json").read_text(encoding="utf-8"))
    files = {f["path"]: f for f in prov["files"]}
    sources = ["data/cached/anny.pth"] + [f"data/mpfb2/targets/mouth/{lbl}.target.gz" for lbl in mouth_labels]
    manifest = {
        "schema": C.MANIFEST_SCHEMA,
        "profile": CORRECTIVE_PROFILE_V1,
        "data_revision": DATA_REVISION,
        "previous_revisions": {"r1": "commit 03cd8e9; round-1 validation failed CL-B04 "
                                     "(artifacts/v0.2B/correctives/round1)"},
        "generator": {"algorithm": GENERATOR, "tool": "tools/correctives/build_correctives.py",
                      "toe_field": f"harmonic over toes 1-5, signed-distance targets between adjacent toes, margin "
                                   f"{TOE_MARGIN} m, Y = 0, <= {TOE_MAX_ITER} iterations; then {C.RESERVE_METHOD} with Y fixed",
                      "lip_field": f"{C.RESERVE_METHOD} (pair-plane targets, margin {C.SEPARATION_MARGIN_M} m), <= {LIP_MAX_ITER} iterations",
                      "fit": "numpy.linalg.lstsq per coordinate over the training fields; support = non-zero rows",
                      "probe_model": "tools/probes/morph_probe_lib.ProbeModel (local_changes all, 4 facial actions); "
                                     "rest bit-identical to production at zero, checked at build"},
        "backend": {"name": "anny", "version": SUPPORTED_VERSION, "rig": ref.rig, "topology": ref.topology},
        "topology_sha256": topo,
        "topology_hash_method": "sha256('agi-forge.topology-hash.v1\\0<n>\\0' + faces as little-endian uint32)",
        "source_model_sha256": source,
        "source_model_hash_method": "AnnyBackend.source_model_sha256: template, macro blendshapes, phenotype projection "
                                    "and mask, anchors (float64 LE, fixed order)",
        "source_files": {p: {"sha256": files[p]["sha256"], "license": files[p]["license"],
                             "license_status": files[p].get("license_status", "declared")} for p in sources if p in files},
        "provenance_manifest": {"file": "provenance/anny-0.6.2.manifest.json",
                                "data_tree_sha256": prov["data_tree_sha256"]},
        "samples": {"r1": S.describe(), "r2": S.describe_r2()},
        "fields": entries,
        "license": {
            "derived_from": "Anny 0.6.2 model data: MakeHuman/MPFB2 targets (CC0-1.0) combined through NAVER "
                            "precomputed tensors data/cached/anny.pth (Apache-2.0 INFERRED, not confirmed by NAVER)",
            "status": "inherits_inferred_license",
            "commercial_use": "not authorized until NAVER confirms the license of its tensors (docs/LICENSING.md)",
            "code": "generated by AGI Forge tools; no GPL code involved",
        },
    }
    (out / "manifest.json").write_bytes(json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=True).encode() + b"\n")
    log["timings_s"]["total"] = round(time.perf_counter() - t_all, 2)
    print(json.dumps({"out": str(out), "fields": {e["id"]: {"sha256": e["sha256"], "support": e["support_vertices"],
                                                             "max_mm": e["max_displacement_mm"]} for e in entries},
                      "training": {k: log[k] for k in ("toes_training", "lips_training")}, "timings_s": log["timings_s"]},
                     indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
