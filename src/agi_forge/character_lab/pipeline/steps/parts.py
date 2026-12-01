"""The parts of a character built with outfit ulfar.v1 and groom ulfar.v1: materials of the garment pieces, which
pieces are baked (and at what fraction of the profile's garment base size), the appearance colour each cloth
material reads, and the bundle order of every part (body, eyes, garments, hair)."""

from __future__ import annotations

GARMENT_MATERIAL_OF = {"shirt": "linen", "shirt_skirt": "linen_skirt", "cuff_l": "linen_cuff", "cuff_r": "linen_cuff",
                       "trousers": "wool", "boots": "boot_leather", "apron": "apron_leather",
                       "apron_strap_l": "strap_leather", "apron_strap_r": "strap_leather", "belt": "belt_leather",
                       "belt_tongue": "strap_leather", "buckle": "iron"}
SUBDIVIDED = ("shirt", "trousers", "boots", "apron", "shirt_skirt")
# textured garment parts: (cloth material, divisor of the profile's garment base size)
GARMENT_TEXTURES = {"shirt": ("linen", 1), "shirt_skirt": ("linen_skirt", 2), "cuff_l": ("linen_cuff", 4),
                    "cuff_r": ("linen_cuff", 4), "trousers": ("wool", 1), "boots": ("boot_leather", 1),
                    "apron": ("apron_leather", 2), "belt": ("belt_leather", 4)}
# ClothMaterials colour key read by each cloth material -> appearance `garments.<key>.colour_srgb` (None: fixed)
CLOTH_COLOUR = {"linen": ("linen", "shirt"), "linen_skirt": ("linen", "shirt"), "linen_cuff": ("linen", "shirt"),
                "wool": ("wool", "trousers"), "apron_leather": ("apron", "apron"), "boot_leather": ("boots", "boots"),
                "belt_leather": ("belt", "belt"), "strap_leather": ("belt", "belt"), "boot_band": ("band", None)}
BAND_COLOUR = [0.16, 0.10, 0.06]


def garment_texture_size(garment_base: int, part: str) -> int:
    return garment_base // GARMENT_TEXTURES[part][1]


def cloth_colours(garment_colours: dict, material: str) -> dict:
    """Only the colour the material reads: a material reading another colour fails (KeyError) instead of silently
    depending on an input its fingerprint does not include."""
    key, app_key = CLOTH_COLOUR[material]
    return {key: BAND_COLOUR if app_key is None else garment_colours[app_key]}


def part_sources(garment_parts: list[dict], hair_parts: list[dict]) -> list[tuple[dict, str]]:
    """Every part in bundle order with the stage that owns its geometry file."""
    out = [({"name": "body", "file": "parts/body.npz", "material": "skin", "subdivide": 1, "weights": "body"}, "body")]
    out += [({"name": f"eye_{s}", "file": f"parts/eye_{s}.npz", "material": "eye", "weights": "head"}, "eyes")
            for s in ("l", "r")]
    for p in garment_parts:
        q = dict(p)
        if q["name"] in GARMENT_TEXTURES:
            q["material"] = "tex_" + q["name"]
        out.append((q, "garments"))
    out += [(dict(p), "hair") for p in hair_parts]
    return out
