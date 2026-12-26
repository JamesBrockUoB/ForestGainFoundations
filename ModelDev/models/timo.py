"""TiMo encoder adapter for forest-gain segmentation."""

from __future__ import annotations

import importlib
import sys
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

TIMO_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")


def _ensure_timo_source() -> Path:
    """Fetch the official source into the torch cache; never require a clone."""
    cache = Path(torch.hub.get_dir()) / "forestgain" / "timo-main"
    segmentation = cache / "segmentation"
    if not (segmentation / "TiMo.py").is_file():
        cache.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="forestgain-timo-") as tmp:
            archive = Path(tmp) / "timo.tar.gz"
            urllib.request.urlretrieve(
                "https://github.com/MiliLab/TiMo/archive/refs/heads/main.tar.gz",
                archive,
            )
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            extracted = next(Path(tmp).glob("TiMo-*"))
            if cache.exists():
                shutil.rmtree(cache)
            shutil.copytree(extracted, cache)
    return segmentation


class TiMoGainModel(nn.Module):
    """Pretrained TiMo encoder with the upstream UPerNet-style dense decoder."""

    required_channels = TIMO_BANDS
    input_preprocessing = "physical"
    input_size_multiple = 32

    def __init__(
        self,
        in_channels: int,
        img_size: int,
        channel_names: tuple[str, ...],
        pretrained_checkpoint: str | Path | None,
        foundation_train_mode: str = "frozen",
    ):
        super().__init__()
        if in_channels != len(channel_names):
            raise ValueError(
                f"TiMo received {in_channels} channels but {len(channel_names)} channel names."
            )
        missing = [band for band in TIMO_BANDS if band not in channel_names]
        if missing:
            raise ValueError(
                f"TiMo requires channels {missing}; available dataset channels are {channel_names}."
            )
        if foundation_train_mode not in ("frozen", "last_stage", "full"):
            raise ValueError(
                "foundation_train_mode must be one of: frozen, last_stage, full."
            )
        if img_size % 32:
            raise ValueError(f"TiMo image size must be divisible by 32, got {img_size}.")
        if pretrained_checkpoint is None:
            raise RuntimeError(
                "TiMo has no released installable pretrained loader; provide "
                "--pretrained_checkpoint for the official TiMo weights."
            )
        checkpoint_path = Path(pretrained_checkpoint).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")

        try:
            importlib.import_module("TiMo")
        except ImportError:
            source_path = str(_ensure_timo_source())
            if source_path not in sys.path:
                sys.path.insert(0, source_path)

        # TiMo's official modules use imports relative to segmentation/ as
        # top-level imports (including the positional-embedding helper at runtime).
        timo_module = importlib.import_module("TiMo")
        decoder_module = importlib.import_module("upernet_mmseg_30")
        segmentation_module = importlib.import_module("SegFramework")

        self.encoder = timo_module.TiMo_base(
            drop_path_rate=0.2,
            img_size=img_size,
            in_chans=len(TIMO_BANDS),
            num_classes=1000,
        )
        self._load_pretrained(checkpoint_path)

        self.decoder = decoder_module.UPerHead(
            in_channels=list(self.encoder.embed_dim),
            channels=self.encoder.embed_dim[-1],
            in_index=(0, 1, 2, 3),
            dropout_ratio=0.1,
            norm_cfg={"type": "SyncBN", "requires_grad": True},
        )
        self.segmentation_head = nn.Sequential(
            nn.Dropout2d(0.1),
            nn.Conv2d(self.encoder.embed_dim[-1], 1, kernel_size=1),
        )
        segmentation_module.initialize_decoder(self.decoder)
        segmentation_module.initialize_head(self.segmentation_head)
        self.foundation_train_mode = foundation_train_mode
        self._configure_encoder_training()
        self.register_buffer(
            "timo_channel_indices",
            torch.tensor([channel_names.index(band) for band in TIMO_BANDS]),
            persistent=False,
        )

    def _configure_encoder_training(self) -> None:
        self.encoder.requires_grad_(self.foundation_train_mode == "full")
        if self.foundation_train_mode == "last_stage":
            for name in ("patch_embed4", "block4", "norm4"):
                getattr(self.encoder, name).requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.foundation_train_mode == "frozen":
            self.encoder.eval()
        elif self.foundation_train_mode == "last_stage":
            for name in (
                "patch_embed1",
                "block1",
                "norm1",
                "patch_embed2",
                "block2",
                "norm2",
                "patch_embed3",
                "block3",
                "norm3",
            ):
                getattr(self.encoder, name).eval()
        return self

    def _load_pretrained(self, checkpoint_path: Path) -> None:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported TiMo checkpoint format: {checkpoint_path}")

        message = self.encoder.load_state_dict(state_dict, strict=False)
        loaded_keys = len(state_dict) - len(message.unexpected_keys)
        if loaded_keys == 0:
            raise ValueError(f"No TiMo encoder weights loaded from {checkpoint_path}")
        if message.missing_keys or message.unexpected_keys:
            warnings.warn(
                "TiMo checkpoint loaded with missing keys "
                f"{message.missing_keys} and unexpected keys {message.unexpected_keys}. "
                "Check that the checkpoint matches the official TiMo_base encoder.",
                stacklevel=2,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, timesteps, _, height, width = x.shape
        if timesteps < 2:
            raise ValueError("TiMo forest-gain segmentation requires at least two timesteps.")
        if x.device.type != "cuda":
            raise RuntimeError(
                "The official TiMo attention helper assumes CUDA; run this adapter on a CUDA device."
            )
        if height != width or height % 32:
            raise ValueError(
                f"TiMo requires square spatial inputs divisible by 32, got {height}x{width}."
            )

        x = x.index_select(2, self.timo_channel_indices)
        features = self.encoder.forward_features(x)
        decoded = self.decoder(*features)
        decoded = decoded.reshape(batch, timesteps, *decoded.shape[1:]).amax(dim=1)
        logits = self.segmentation_head(decoded)
        return F.interpolate(
            logits, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(1)
