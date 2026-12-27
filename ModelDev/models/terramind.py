"""TerraMind S2 temporal adapter through TerraTorch's official factory."""
from __future__ import annotations
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

TERRAMIND_BANDS = ("B2", "B3", "B4", "B8A", "B11", "B12")
HLS_BANDS = ("BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2")

class TerraMindGainModel(nn.Module):
    required_channels = TERRAMIND_BANDS
    input_preprocessing = "physical"
    input_size_multiple = 1

    def __init__(self, in_channels, channel_names, timesteps, pretrained_checkpoint=None, foundation_train_mode="frozen"):
        super().__init__()
        missing = [b for b in self.required_channels if b not in channel_names]
        if missing:
            raise ValueError(f"TerraMind requires channels {missing}; available channels are {channel_names}.")
        try:
            # Recent TerraTorch releases register TerraMind themselves. Older
            # releases may expose the separate registration package instead.
            try:
                import terramind  # noqa: F401
            except ImportError:
                pass
            from terratorch.models import EncoderDecoderFactory
            from terratorch.datasets import HLSBands
        except ImportError as exc:
            raise ImportError("TerraMind requires recent `terratorch` and the `terramind` registration package.") from exc
        kwargs = dict(task="segmentation", backbone="terramind_v1_base", backbone_pretrained=True,
                      backbone_modalities=["S2L2A"], backbone_bands={"S2L2A": [getattr(HLSBands, b) for b in HLS_BANDS]},
                      backbone_use_temporal=True, backbone_temporal_pooling="mean", backbone_temporal_n_timestamps=timesteps,
                      necks=[{"name":"SelectIndices", "indices":[2,5,8,11]}, {"name":"ReshapeTokensToImage", "remove_cls_token":False}, {"name":"LearnedInterpolateToPyramidal"}],
                      decoder="UNetDecoder", decoder_channels=[512,256,128,64], num_classes=1)
        if pretrained_checkpoint:
            path = Path(pretrained_checkpoint).expanduser().resolve()
            if not path.is_file(): raise FileNotFoundError(path)
            kwargs["backbone_ckpt_path"] = str(path)
        self.model = EncoderDecoderFactory().build_model(**kwargs)
        self.register_buffer("indices", torch.tensor([channel_names.index(b) for b in self.required_channels]), persistent=False)
        self.foundation_train_mode = foundation_train_mode
        self.model.encoder.requires_grad_(foundation_train_mode == "full")

    def forward(self, x):
        b,t,_,h,w=x.shape
        x=x.index_select(2,self.indices.to(x.device))*10000.0
        x=x.permute(0,2,1,3,4).contiguous()
        out=self.model(x); logits=out.output if hasattr(out,"output") else out
        if logits.shape[-2:]!=(h,w): logits=F.interpolate(logits,size=(h,w),mode="bilinear",align_corners=False)
        return logits.squeeze(1)
