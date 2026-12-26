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
FOUNDATION_MODELS = ("timo", "anysat", "prithvi_eo2", "presto", "terramind", "skysensepp")
FOUNDATION_REQUIRED_SOURCES = {
    "timo": ("s2",),
    "anysat": ("s2",),
    "prithvi_eo2": ("s2",),
    "presto": ("s2",),
    "terramind": ("s2",),
    "skysensepp": ("s2",),
}
BENCHMARK_LOSS = "bce_focal_tversky"  # must exist in losses.LOSS_NAMES

# Default radiometric training augmentation, also used by train.py and datasets.py.
RADIOMETRIC_AUGMENT = {
    "gain_sigma": 0.03,  # S2 brightness: one factor per sample (all bands and years)
    "frame_sigma": 0.01,  # S2 brightness: one factor per year (all bands)
    "contrast_sigma": 0.1,  # S2 contrast: one factor per sample (all bands and years)
    "s2_noise_sigma": 0.005,  # S2 reflectance (0-1) noise per pixel, band and year
    "s1_noise_db": 0.5,  # S1 VV / VH noise in dB per pixel and year
}
RADIOMETRIC_OFF = dict.fromkeys(RADIOMETRIC_AUGMENT, 0.0)
