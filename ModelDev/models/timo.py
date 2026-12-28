"""TiMo encoder adapter for forest-gain segmentation."""

from __future__ import annotations

import importlib
import sys
import shutil
import tarfile
import tempfile
import urllib.request
import warnings
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

TIMO_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
TIMO_RGB_BANDS = ("B4", "B3", "B2")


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
        rgb_missing = [band for band in TIMO_RGB_BANDS if band not in channel_names]
        if missing and rgb_missing:
            raise ValueError(f"TiMo requires S2 channels {missing}; available channels are {channel_names}.")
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

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported TiMo checkpoint format: {checkpoint_path}")
        patch_key = "patch_embed1.conv.0.weight"
        checkpoint_channels = state_dict.get(patch_key).shape[1] if patch_key in state_dict else None
        if checkpoint_channels == len(TIMO_RGB_BANDS):
            self.timo_bands = TIMO_RGB_BANDS
        elif checkpoint_channels == len(TIMO_BANDS) or checkpoint_channels is None:
            self.timo_bands = TIMO_BANDS
        else:
            raise ValueError(
                f"TiMo checkpoint expects {checkpoint_channels} input channels; supported checkpoints "
                f"expect 3 (RGB) or 10 (full S2)."
            )
        selected_missing = [band for band in self.timo_bands if band not in channel_names]
        if selected_missing:
            raise ValueError(f"TiMo requires channels {selected_missing}; available channels are {channel_names}.")

        saved_utils_module = sys.modules.get("utils")
        source_path = str(_ensure_timo_source())
        inserted_source_path = False
        try:
            if source_path not in sys.path:
                sys.path.insert(0, source_path)
                inserted_source_path = True

            # TiMo's official modules use imports relative to segmentation/ as
            # top-level imports (including the positional-embedding helper at
            # runtime). Always use the cached official source so an unrelated
            # installed package cannot silently select a different architecture.
            timo_module = importlib.import_module("TiMo")
            pos_embed_module = importlib.import_module("pos_embed")
            original_temporal_pos_embed = (
                pos_embed_module.get_1d_sincos_pos_embed_from_grid_torch
            )

            def device_safe_temporal_pos_embed(*args, **kwargs):
                return original_temporal_pos_embed(*args, **kwargs).float()

            pos_embed_module.get_1d_sincos_pos_embed_from_grid_torch = (
                device_safe_temporal_pos_embed
            )
        finally:
            if inserted_source_path:
                sys.path.remove(source_path)
            # The upstream source imports its own ``utils.py`` as a top-level
            # module. Do not leave that module installed globally: DataLoader
            # workers later import ModelDev's ``utils.py`` and otherwise receive
            # TiMo's unrelated module instead.
            if saved_utils_module is None:
                sys.modules.pop("utils", None)
            else:
                sys.modules["utils"] = saved_utils_module

        # The released TiMo source hard-codes the CUDA device when building
        # its local-attention mask. Bind the same mask construction to the
        # runtime device so the adapter also works with CPU/MPS PyTorch.
        def device_aware_inf(batch_size, height, width):
            device = self._timo_runtime_device
            values = torch.full((height,), float("inf"), device=device)
            return -torch.diag(values, 0).unsqueeze(0).repeat(batch_size * width, 1, 1)

        timo_module.INF = device_aware_inf
        # Use TerraTorch's native UPerNet implementation. The upstream TiMo
        # wrapper imports upernet_mmseg_30.py, which unnecessarily pulls in
        # mmengine/mmsegmentation for a plain PyTorch decoder.
        from terratorch.models.decoders.upernet_decoder import UperNetDecoder

        if checkpoint_channels == 3 and state_dict[patch_key].shape[0] == 384:
            timo_constructor = timo_module.TiMo_large
        elif checkpoint_channels == 3 and state_dict[patch_key].shape[0] == 512:
            timo_constructor = timo_module.TiMo_huge
        else:
            timo_constructor = timo_module.TiMo_base
        self.encoder = timo_constructor(
            drop_path_rate=0.2,
            img_size=img_size,
            in_chans=len(self.timo_bands),
            num_classes=1000,
        )
        self._load_pretrained_state_dict(state_dict, checkpoint_path)

        self.decoder = UperNetDecoder(
            embed_dim=list(self.encoder.embed_dim),
            channels=self.encoder.embed_dim[-1],
        )
        self.segmentation_head = nn.Sequential(
            nn.Dropout2d(0.1),
            nn.Conv2d(self.encoder.embed_dim[-1], 1, kernel_size=1),
        )
        nn.init.xavier_uniform_(self.segmentation_head[1].weight)
        nn.init.zeros_(self.segmentation_head[1].bias)
        self.foundation_train_mode = foundation_train_mode
        self._configure_encoder_training()
        self.register_buffer(
            "timo_channel_indices",
            torch.tensor([channel_names.index(band) for band in self.timo_bands]),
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

    def _load_pretrained_state_dict(self, state_dict: dict, checkpoint_path: Path) -> None:
        # Official TiMo releases have appeared both as ``patch_embed...`` and
        # ``model.patch_embed...`` mappings. Normalize the wrapper prefix
        # before loading so the checkpoint format does not affect the adapter.
        normalized_state = {
            key[6:] if key.startswith("model.") else key: value
            for key, value in state_dict.items()
        }
        message = self.encoder.load_state_dict(normalized_state, strict=False)
        loaded_keys = len(normalized_state) - len(message.unexpected_keys)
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
        if height != width or height % 32:
            raise ValueError(
                f"TiMo requires square spatial inputs divisible by 32, got {height}x{width}."
            )

        self._timo_runtime_device = x.device
        x = x.index_select(2, self.timo_channel_indices)
        features = self.encoder.forward_features(x)
        decoded = self.decoder(list(features))
        decoded = decoded.reshape(batch, timesteps, *decoded.shape[1:]).amax(dim=1)
        logits = self.segmentation_head(decoded)
        return F.interpolate(
            logits, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(1)
