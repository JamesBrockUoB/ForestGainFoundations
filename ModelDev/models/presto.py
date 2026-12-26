"""PRESTO pixel-temporal adapter using the official ``presto`` package."""
from __future__ import annotations

from pathlib import Path
import torch
import torch.nn as nn

PRESTO_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")

class PrestoGainModel(nn.Module):
    required_channels = PRESTO_BANDS
    input_preprocessing = "physical"
    input_size_multiple = 1

    def __init__(self, in_channels, channel_names, years, pretrained_checkpoint=None, foundation_train_mode="frozen"):
        super().__init__()
        missing = [b for b in self.required_channels if b not in channel_names]
        if missing:
            raise ValueError(f"PRESTO requires channels {missing}; available channels are {channel_names}.")
        try:
            import presto
        except ImportError as exc:
            raise ImportError("PRESTO requires the official `presto` package.") from exc
        if pretrained_checkpoint is not None:
            path = Path(pretrained_checkpoint).expanduser().resolve()
            if not path.is_file(): raise FileNotFoundError(path)
            model = presto.Presto.construct()
            state = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(state.get("state_dict", state), strict=True)
        else:
            model = presto.Presto.load_pretrained()
        self.encoder = model.encoder
        self.head = nn.Linear(getattr(self.encoder, "embedding_size", 128), 1)
        self.years = tuple(years or ())
        self.register_buffer("indices", torch.tensor([channel_names.index(b) for b in self.required_channels]), persistent=False)
        self.foundation_train_mode = foundation_train_mode
        self.encoder.requires_grad_(foundation_train_mode == "full")

    def forward(self, x):
        b, t, _, h, w = x.shape
        pixels = x.index_select(2, self.indices.to(x.device)).permute(0, 3, 4, 1, 2).reshape(b*h*w, t, len(self.required_channels))
        # PRESTO expects normalized optical reflectance and explicit masks for absent channels.
        pixels = pixels / 10000.0
        try:
            import presto
            px, mask, dynamic_world = presto.construct_single_presto_input(s2=pixels, s2_bands=list(self.required_channels))
            latlons = torch.zeros((b*h*w, 2), device=x.device, dtype=x.dtype)
            month = 1
            features = self.encoder(px, dynamic_world, latlons, mask, month, eval_task=True)
        except AttributeError:
            features = self.encoder(pixels)
        logits = self.head(features).reshape(b, h, w)
        return logits
