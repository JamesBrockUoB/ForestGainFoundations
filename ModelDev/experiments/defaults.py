"""Constants shared by more than one module."""

from __future__ import annotations

SOURCE_SETS = (
    ("s1",),
    ("s2",),
    ("s1", "s2"),
    ("alphaearth",),
    ("tessera",),
    ("s1", "alphaearth"),
    ("s2", "alphaearth"),
    ("s1", "s2", "alphaearth"),
    ("s1", "tessera"),
    ("s2", "tessera"),
    ("s1", "s2", "tessera"),
    ("s1", "s2", "alphaearth", "tessera"),
    ("alphaearth", "tessera"),
    ("s1", "alphaearth", "tessera"),
    ("s2", "alphaearth", "tessera"),
)

BENCHMARK_MODELS = ("tsvit", "sits_scd", "unet_convlstm")
BENCHMARK_LOSS = "bce_focal_tversky"  # must exist in losses.LOSS_NAMES
