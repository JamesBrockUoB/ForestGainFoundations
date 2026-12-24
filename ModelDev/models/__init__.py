import torch.nn as nn
from .sits_scd import SitsSCD
from .tsvit import TSViT
from .timo import TiMoGainModel
from .unet_convlstm import UNetConvLSMT

FOUNDATION_MODELS = {"timo": TiMoGainModel}


def input_preprocessing(model_type: str) -> str:
    """Return the dataset-side normalization required by a model adapter."""
    model = FOUNDATION_MODELS.get(model_type.lower())
    return model.input_preprocessing if model else "project"


def required_channels(model_type: str) -> tuple[str, ...] | None:
    """Canonical dataset channel names required by a pretrained model, in encoder order."""
    model = FOUNDATION_MODELS.get(model_type.lower())
    return model.required_channels if model else None


def build_model(
    model_type: str,
    in_channels: int,
    img_size: int,
    channel_names: tuple[str, ...] | None = None,
    model_root: str | None = None,
    pretrained_checkpoint: str | None = None,
    foundation_train_mode: str = "frozen",
    **kwargs,
) -> nn.Module:
    """Factory function to instantiate change detection models by string name."""
    model_type = model_type.lower()

    if model_type == "tsvit":
        return TSViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=kwargs.get("patch_size", 16),
            embed_dim=kwargs.get("embed_dim", 128),
            depth_temporal=kwargs.get("depth_temporal", 2),
            depth_spatial=kwargs.get("depth_spatial", 4),
            num_heads=kwargs.get("num_heads", 4),
            max_frames=kwargs.get("max_frames", 8),
            dropout=kwargs.get("dropout", 0.1),
            skip_channels=kwargs.get("skip_channels", 32),
        )
    elif model_type == "unet_convlstm":
        return UNetConvLSMT(
            in_channels=in_channels,
            base_features=kwargs.get("base_features", 64),
            dropout=kwargs.get("dropout", 0.0),
            depth_temporal=kwargs.get("depth_temporal", 1),
            lstm_kernel=kwargs.get("lstm_kernel", 3),
            convs_per_block=kwargs.get("convs_per_block", 2),
        )
    elif model_type == "sits_scd":
        return SitsSCD(
            in_channels=in_channels,
            base_features=kwargs.get("base_features", 64),
            attention_channels=kwargs.get("attention_channels", 64),
            dropout=kwargs.get("dropout", 0.0),
            convs_per_block=kwargs.get("convs_per_block", 2),
        )
    elif model_type == "timo":
        return TiMoGainModel(
            in_channels=in_channels,
            img_size=img_size,
            channel_names=channel_names or (),
            model_root=model_root,
            pretrained_checkpoint=pretrained_checkpoint,
            foundation_train_mode=foundation_train_mode,
        )
    else:
        raise ValueError(
            f"Unknown model_type: '{model_type}'. Supported options: ['tsvit', 'unet_convlstm', 'sits_scd', 'timo']"
        )


__all__ = [
    "TSViT",
    "UNetConvLSMT",
    "SitsSCD",
    "TiMoGainModel",
    "build_model",
    "input_preprocessing",
    "required_channels",
]
