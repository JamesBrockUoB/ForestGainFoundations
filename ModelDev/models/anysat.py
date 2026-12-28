"""AnySat encoder adapter for forest-gain segmentation."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ANYSAT_S2_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")
ANYSAT_S1_BANDS = ("S1_VV", "S1_VH", "S1_VVVH")

# Official AnySat demo statistics for Sentinel-2.  They are in the same
# reflectance/DN scale used by the upstream demo, so physical reflectance
# values (0..1) are multiplied by 10,000 before this transform.
ANYSAT_S2_MEAN = (4304.3296, 4159.2666, 4057.7766, 4328.9512, 4571.2212,
                  4644.8711, 4837.2471, 4700.2578, 2823.2644, 2319.9702)
ANYSAT_S2_STD = (3537.9976, 3324.2349, 3270.0701, 3250.5300, 2897.3914,
                 2754.4971, 2821.5215, 2625.9524, 1731.5630, 1549.3029)
ANYSAT_S1_MEAN = (3.2893014, -3.6829388, 0.6116273)
ANYSAT_S1_STD = (40.1115227, 40.5353355, 1.0343183)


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


def _create_legacy_anysat(checkpoint_path: Path, img_size: int, scale: int) -> nn.Module:
    """Load the legacy encoder used by the released ``AnySat_full.pth``.

    ``AnySat_full.pth`` is the GeoPlex training checkpoint, whose keys target
    ``models.networks.encoder.Any.AnyModule``. It is not the same architecture
    as the newer ``Any_multi.AnyModule`` used by the Hub inference checkpoint.
    """
    saved_models_modules = {
        name: module for name, module in sys.modules.items()
        if name == "models" or name.startswith("models.")
    }
    old_sys_path = list(sys.path)
    repo_dir = Path(torch.hub.get_dir()) / "gastruc_anysat_main"
    try:
        for name in list(sys.modules):
            if name == "models" or name.startswith("models."):
                del sys.modules[name]
        sys.path.insert(0, str(repo_dir / "src"))
        sys.path.insert(0, str(repo_dir))
        from models.networks.encoder.Any import AnyModule
        from models.networks.encoder.Transformer import Transformer
        from models.networks.encoder.utils.ltae import PatchLTAE

        embed_dim = 768
        projector = PatchLTAE(
            in_channels=10,
            n_head=16,
            d_k=8,
            mlp=[embed_dim],
            mlp_in=[embed_dim // 8, embed_dim // 2, embed_dim, embed_dim * 2, embed_dim],
            dropout=0.0,
            T=366,
            in_norm=True,
            return_att=False,
            positional_encoding=True,
            scale=scale,
        )
        spatial_encoder = Transformer(
            embed_dim=embed_dim,
            depth=6,
            num_heads=12,
            mlp_ratio=4.0,
            qkv_bias=True,
            attn_drop_rate=0.0,
            drop_path_rate=0.0,
            input_res={"s2": 10},
            modalities=["s2"],
            scale=scale,
        )
        encoder = AnyModule(
            spatial_encoder=spatial_encoder,
            projectors={"s2": projector},
            modalities=["s2"],
            num_patches=img_size * img_size,
            embed_dim=embed_dim,
            depth=6,
            num_heads=12,
            mlp_ratio=4.0,
            class_token=True,
            pre_norm=False,
            drop_rate=0.0,
            patch_drop_rate=0.0,
            drop_path_rate=0.0,
            attn_drop_rate=0.0,
            # AnyModule applies ``scale`` internally when deriving its token
            # grid, so these are the input pixel dimensions.
            height=img_size,
            width=img_size,
            scale=scale,
            keep_subpatch=False,
            modality_keep="",
            flash_attn=False,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("state_dict", checkpoint)
        legacy_state = {
            key[len("model.encoder."):]: value
            for key, value in state_dict.items()
            if key.startswith("model.encoder.")
        }
        message = encoder.load_state_dict(legacy_state, strict=False)
        if message.missing_keys:
            raise RuntimeError(
                "The legacy AnySat checkpoint is missing encoder weights: "
                f"{message.missing_keys[:8]}"
            )
        return encoder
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
        img_size: int,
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
        checkpoint_path = Path(pretrained_checkpoint).expanduser().resolve() if pretrained_checkpoint else None
        legacy_checkpoint = False
        if checkpoint_path is not None:
            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Pretrained checkpoint not found: {checkpoint_path}")
            checkpoint_preview = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            preview_state = checkpoint_preview.get("state_dict", checkpoint_preview)
            legacy_checkpoint = any(key.startswith("model.encoder.") for key in preview_state)

        if legacy_checkpoint:
            scale = patch_size_m // 10
            if img_size % scale:
                raise ValueError(f"AnySat image size {img_size} is not divisible by scale {scale}.")
            self.encoder = _create_legacy_anysat(checkpoint_path, img_size, scale)
            self._legacy_forward = True
        else:
            anysat = _create_anysat(pretrained_checkpoint is None)
            self._legacy_forward = False
        if pretrained_checkpoint is not None and not legacy_checkpoint:
            assert checkpoint_path is not None
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            if not isinstance(checkpoint, dict):
                raise RuntimeError(f"AnySat checkpoint is not a state-dict mapping: {checkpoint_path}")
            state_dict = next(
                (checkpoint[key] for key in ("state_dict", "model_state_dict", "model")
                 if isinstance(checkpoint.get(key), dict)),
                checkpoint,
            )
            candidates = [state_dict]
            if all(key.startswith("module.") for key in state_dict):
                candidates.append({key[7:]: value for key, value in state_dict.items()})
            candidates.extend(
                {key[6:]: value for key, value in candidate.items() if key.startswith("model.")}
                for candidate in tuple(candidates)
                if any(key.startswith("model.") for key in candidate)
            )
            loaded = False
            for candidate in candidates:
                try:
                    anysat.model.load_state_dict(candidate, strict=True)
                    loaded = True
                    break
                except RuntimeError:
                    continue
            if not loaded:
                raise RuntimeError(
                    "AnySat checkpoint is not the released inference checkpoint. "
                    "Use AnySat.pth with the current Hub adapter, or AnySat_full.pth "
                    "with the legacy adapter."
                )
            self.encoder = anysat.model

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
        self.register_buffer(
            "s2_mean",
            torch.tensor(ANYSAT_S2_MEAN, dtype=torch.float32).view(1, 1, -1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "s2_std",
            torch.tensor(ANYSAT_S2_STD, dtype=torch.float32).view(1, 1, -1, 1, 1),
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
            self.register_buffer(
                "s1_mean",
                torch.tensor(ANYSAT_S1_MEAN, dtype=torch.float32).view(1, 1, -1, 1, 1),
                persistent=False,
            )
            self.register_buffer(
                "s1_std",
                torch.tensor(ANYSAT_S1_STD, dtype=torch.float32).view(1, 1, -1, 1, 1),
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
            "s2": (x.index_select(2, self.s2_indices.to(device)) * 10000.0
                   - self.s2_mean.to(device)) / self.s2_std.to(device),
            "s2_dates": year_positions.expand(batch, -1),
        }
        if self.has_s1:
            s1 = x.index_select(2, self.s1_indices.to(device))
            vv_db, vh_db, vh_minus_vv_db = s1.unbind(dim=2)
            vv = torch.pow(10.0, vv_db / 10.0)
            vh = torch.pow(10.0, vh_db / 10.0)
            ratio = torch.pow(10.0, -vh_minus_vv_db / 10.0)
            s1 = torch.stack((vv, vh, ratio), dim=2)
            data["s1"] = (s1 - self.s1_mean.to(device)) / self.s1_std.to(device)
            data["s1_dates"] = year_positions.expand(batch, -1)

        if self._legacy_forward:
            tokens = self.encoder(data)
            features = tokens[:, 1:].reshape(batch, height // scale, width // scale, -1)
        else:
            features = self.encoder.forward_release(
                data, scale=scale, output="dense", output_modality="s2"
            )
        if features.ndim != 4:
            raise ValueError(f"Unexpected AnySat dense output shape: {tuple(features.shape)}")
        logits = self.segmentation_head(features.permute(0, 3, 1, 2).contiguous())
        return F.interpolate(
            logits, size=(height, width), mode="bilinear", align_corners=False
        ).squeeze(1)
