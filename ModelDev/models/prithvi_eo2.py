"""Prithvi-EO-2 encoder adapter for forest-gain segmentation."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PRITHVI_EO2_BANDS = ("B2", "B3", "B4", "B8A", "B11", "B12")
HLS_BANDS = ("BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2")
PRITHVI_LAYERS = (5, 11, 17, 23)


def _load_terratorch(checkpoint_path: Path | None, timesteps: int):
    try:
        from terratorch.datasets import HLSBands
        from terratorch.models import EncoderDecoderFactory
        from terratorch.models.backbones.prithvi_vit import PRITHVI_V2_MEAN, PRITHVI_V2_STD
        from terratorch.models.decoders.unet_decoder import UNetDecoder
    except ImportError as exc:
        raise ImportError(
            "Prithvi-EO-2 requires the official TerraTorch package; see "
            "ModelDev/foundation_models/README.md."
        ) from exc

    try:
        band_values = [getattr(HLSBands, name) for name in HLS_BANDS]
    except AttributeError as exc:
        raise RuntimeError("The installed TerraTorch version lacks expected HLS bands.") from exc

    # Prithvi returns one 1024-channel feature map per selected transformer
    # stage. With multi-frame input TerraTorch's inferred channel metadata is
    # multiplied by the frame count, although the selected feature tensors are
    # still 1024 channels wide. Instantiate the native decoder with the actual
    # feature layout rather than relying on that inferred metadata.
    native_decoder = UNetDecoder(
        embed_dim=[1024] * len(PRITHVI_LAYERS),
        channels=[512, 256, 128, 64],
    )
    model_kwargs = dict(
        task="segmentation",
        backbone="prithvi_eo_v2_300",
        decoder=native_decoder,
        num_classes=1,
        backbone_pretrained=True,
        backbone_bands=band_values,
        backbone_num_frames=timesteps,
        necks=[
            {"name": "SelectIndices", "indices": list(PRITHVI_LAYERS)},
            {"name": "ReshapeTokensToImage"},
        ],
    )
    if checkpoint_path is None:
        model_kwargs["backbone_pretrained"] = True
    else:
        model_kwargs["backbone_pretrained"] = True
        model_kwargs["backbone_ckpt_path"] = str(checkpoint_path)
    model = EncoderDecoderFactory().build_model(**model_kwargs)
    return model, PRITHVI_V2_MEAN, PRITHVI_V2_STD


class PrithviEO2GainModel(nn.Module):
    """Pretrained Prithvi-EO-2.0-300M with a binary dense segmentation decoder."""

    required_channels = PRITHVI_EO2_BANDS
    input_preprocessing = "physical"
    input_size_multiple = 1

    def __init__(
        self,
        in_channels: int,
        channel_names: tuple[str, ...],
        timesteps: int,
        pretrained_checkpoint: str | Path | None,
        foundation_train_mode: str = "frozen",
    ):
        super().__init__()
        if in_channels != len(channel_names):
            raise ValueError(
                f"Prithvi-EO-2 received {in_channels} channels but "
                f"{len(channel_names)} channel names."
            )
        missing = [band for band in self.required_channels if band not in channel_names]
        if missing:
            raise ValueError(
                f"Prithvi-EO-2 requires channels {missing}; available dataset channels are "
                f"{channel_names}."
            )
        if foundation_train_mode not in ("frozen", "last_stage", "full"):
            raise ValueError("foundation_train_mode must be frozen, last_stage, or full.")
        checkpoint_path = Path(pretrained_checkpoint).expanduser().resolve() if pretrained_checkpoint else None
        if checkpoint_path is not None and not checkpoint_path.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")
        if timesteps < 1:
            raise ValueError("Prithvi-EO-2 requires at least one timestep.")

        self.model, means, stds = _load_terratorch(checkpoint_path, timesteps)
        self.register_buffer("normalization_mean", torch.tensor(means, dtype=torch.float32))
        self.register_buffer("normalization_std", torch.tensor(stds, dtype=torch.float32))
        self.register_buffer(
            "channel_indices",
            torch.tensor([channel_names.index(band) for band in self.required_channels]),
            persistent=False,
        )
        self.foundation_train_mode = foundation_train_mode
        self.model.encoder.requires_grad_(foundation_train_mode == "full")
        if foundation_train_mode == "last_stage":
            self.model.encoder.blocks[-1].requires_grad_(True)
            self.model.encoder.norm.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.foundation_train_mode == "frozen":
            self.model.encoder.eval()
        elif self.foundation_train_mode == "last_stage":
            self.model.encoder.eval()
            self.model.encoder.blocks[-1].train(mode)
            self.model.encoder.norm.train(mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, timesteps, _, height, width = x.shape
        x = x.index_select(2, self.channel_indices.to(x.device))
        target_size = tuple(
            max(16, round(round(size / 3) / 16) * 16) for size in (height, width)
        )
        x = F.interpolate(
            x.reshape(batch * timesteps, len(self.required_channels), height, width),
            size=target_size,
            # MPS does not implement adaptive average pooling when the input
            # dimensions are not divisible by the requested output dimensions.
            # Bilinear interpolation is the equivalent supported fallback on
            # Apple Silicon; CPU/CUDA retain area resampling for reflectance.
            mode="bilinear" if x.device.type == "mps" else "area",
            align_corners=False if x.device.type == "mps" else None,
        ).reshape(batch, timesteps, len(self.required_channels), *target_size)
        x = x * 10000.0
        mean = self.normalization_mean.to(dtype=x.dtype, device=x.device).view(
            1, 1, -1, 1, 1
        )
        std = self.normalization_std.to(dtype=x.dtype, device=x.device).view(
            1, 1, -1, 1, 1
        )
        x = ((x - mean) / std).permute(0, 2, 1, 3, 4).contiguous()
        output = self.model(x)
        logits = output.output if hasattr(output, "output") else output
        if logits.shape[-2:] != (height, width):
            logits = F.interpolate(
                logits.unsqueeze(1) if logits.ndim == 3 else logits,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )
            if logits.ndim == 4 and logits.shape[1] == 1:
                logits = logits.squeeze(1)
        return logits
