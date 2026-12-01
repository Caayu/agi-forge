"""Appearance of authored characters (NPC-01): UV-space bakes of procedural fields evaluated in 3D.

Every field (skin tone, pores, wrinkles, cloth weave, wear) is a function of the rest-pose surface point and its
tangent frame, evaluated at the texel's 3D position, so UV seams are invisible by construction and the result does
not depend on how the UV atlas is laid out. Randomness comes only from `seeds.stream_rng(root, stream)`.
"""
