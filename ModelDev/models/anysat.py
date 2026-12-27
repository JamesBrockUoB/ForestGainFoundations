"""AnySat encoder adapter for forest-gain segmentation."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ANYSAT_S2_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
ANYSAT_S1_BANDS = ("S1_VV", "S1_VH", "S1_VVVH")


def _create_anysat(pretrained: bool) -> nn.Module:
    """Load AnySat while shielding its top-level ``models`` package.

    AnySat's official Hub source imports ``models.networks`` from its own
    ``src`` directory. ModelDev also has a top-level package called
    ``models``, so the normal Hub call resolves that import to ModelDev and
    fails before the upstream model is constructed.
    """
    saved_models_modules = {
        name: module
        for name, module in sys.modules.items()
        if name == "models" or name.startswith("models.")
    }
    old_sys_path = list(sys.path)
    try:
        # Resolve/download the official Hub checkout without executing it yet.
        repo_dir = Path(torch.hub.get_dir()) / "gastruc_anysat_main"
        if not repo_dir.is_dir():
            get_cache = getattr(torch.hub, "_get_cache_or_reload", None)
            if get_cache is None:
                raise RuntimeError("This PyTorch version cannot resolve the AnySat Hub source.")
            repo_dir = Path(
                get_cache(
                    "gastruc/anysat",
                    force_reload=False,
                    trust_repo=True,
                    calling_fn="_create_anysat",
                )
            )

        for name in list(sys.modules):
            if name == "models" or name.startswith("models."):
                del sys.modules[name]
        # The upstream source uses both ``src.models`` and bare ``models``.
        sys.path.insert(0, str(repo_dir / "src"))
        sys.path.insert(0, str(repo_dir))
        return torch.hub.load(
            str(repo_dir),
            "anysat",
            source="local",
            pretrained=pretrained,
            flash_attn=False,
            trust_repo=True,
        )
    except Exception as exc:
        raise RuntimeError(
            "AnySat could not be loaded through its official torch.hub entrypoint."
        ) from exc
    finally:
        for name in list(sys.modules):
            if name == "models" or name.startswith("models."):
                del sys.modules[name]
        sys.path[:] = old_sys_path
        sys.modules.update(saved_models_modules)


class AnySatGainModel(nn.Module):
    """Pretrained AnySat dense features with a binary gain prediction head."""

    required_channels = ANYSAT_S2_BANDS
    optional_channels = ANYSAT_S1_BANDS
    input_preprocessing = "physical"
    input_size_multiple = 1

    def __init__(
        self,
        in_channels: int,
        channel_names: tuple[str, ...],
        years: tuple[int, ...] | None,
        patch_size_m: int,
        pretrained_checkpoint: str | Path | None,
        foundation_train_mode: str = "frozen",
    ):
        super().__init__()
        if in_channels != len(channel_names):
            raise ValueError(
                f"AnySat received {in_channels} channels but {len(channel_names)} channel names."
            )
        missing = [band for band in self.required_channels if band not in channel_names]
        if missing:
            raise ValueError(
                f"AnySat requires channels {missing}; available dataset channels are "
                f"{channel_names}."
            )
        if foundation_train_mode not in ("frozen", "last_stage", "full"):
            raise ValueError("foundation_train_mode must be frozen, last_stage, or full.")
        if patch_size_m < 10 or patch_size_m % 10:
            raise ValueError("AnySat patch_size_m must be a positive multiple of 10.")
        self.encoder = _create_anysat(pretrained_checkpoint is None).model
        if pretrained_checkpoint is not None:
            checkpoint_path = Path(pretrained_checkpoint).expanduser().resolve()
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
            self.encoder.load_state_dict(state_dict, strict=True)

        self.foundation_train_mode = foundation_train_mode
        self.years = tuple(years or ())
        self.patch_size_m = patch_size_m
        self.encoder.requires_grad_(foundation_train_mode == "full")
        if foundation_train_mode == "last_stage":
            self.encoder.blocks[-1].requires_grad_(True)
        self.register_buffer(
            "s2_indices",
            torch.tensor(
                [channel_names.index(band) for band in ANYSAT_S2_BANDS],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.has_s1 = all(band in channel_names for band in ANYSAT_S1_BANDS)
        if self.has_s1:
            self.register_buffer(
                "s1_indices",
                torch.tensor(
                    [channel_names.index(band) for band in ANYSAT_S1_BANDS],
                    dtype=torch.long,
                ),
                persistent=False,
            )
        self.segmentation_head = nn.Conv2d(self.encoder.embed_dim, 1, kernel_size=1)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.foundation_train_mode == "frozen":
            self.encoder.eval()
        elif self.foundation_train_mode == "last_stage":
            self.encoder.eval()
            self.encoder.blocks[-1].train(mode)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, timesteps, _, height, width = x.shape
        if timesteps < 2:
            raise ValueError("AnySat time-series segmentation requires at least two timesteps.")
        if height != width:
            raise ValueError(f"AnySat requires square spatial inputs, got {height}x{width}.")
        scale = self.patch_size_m // 10
        if height % scale or width % scale:
            raise ValueError(
                f"AnySat tile size must be divisible by the {scale}-pixel patch scale."
            )
        if (height // scale) * (width // scale) > 1024:
            raise ValueError(
                "AnySat supports at most 1024 spatial patches per tile; increase patch_size_m."
            )

        device = x.device
        years = self.years or tuple(range(timesteps))
        if len(years) != timesteps:
            raise ValueError(
                f"AnySat received {timesteps} frames but was configured for years {years}."
            )
        year_positions = (
            torch.tensor(years, device=device, dtype=torch.long) - years[0]
        ) * 365
        data = {
            "s2": x.index_select(2, self.s2_indices.to(device)),
            "s2_dates": year_positions.expand(batch, -1),
        }
        if self.has_s1:
            s1 = x.index_select(2, self.s1_indices.to(device))
            vv_db, vh_db, vh_minus_vv_db = s1.unbind(dim=2)
            vv = torch.pow(10.0, vv_db / 10.0)
            vh = torch.pow(10.0, vh_db / 10.0)
            ratio = torch.pow(10.0, -vh_minus_vv_db / 10.0)
            s1 = torch.stack((vv, vh, ratio), dim=2)
            mean = s1.mean(dim=(1, 3, 4), keepdim=True)
            std = s1.std(dim=(1, 3, 4), keepdim=True, unbiased=False).clamp_min(1e-6)
            data["s1"] = (s1 - mean) / std
            data["s1_dates"] = year_positions.expand(batch, -1)

        features = self.encoder.forward_release(
            data, scale=scale, output="dense", output_modality="s2"
        )
        if features.ndim != 4:
            raise ValueError(f"Unexpected AnySat dense output shape: {tuple(features.shape)}")
        logits = self.segmentation_head(features.permute(0, 3, 1, 2).contiguous())
        return F.interpolate(
            logits, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(1)
