"""SkySense++ S2 adapter using the official OpenMMLab application model."""
from __future__ import annotations
import shutil, tarfile, tempfile, urllib.request
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F

SKYSENSE_S2_BANDS = ("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12")

def _source_root() -> Path:
    root = Path(torch.hub.get_dir()) / "forestgain" / "SkySensePlusPlus-main"
    if not (root / "finetune/configs/c2smsflood.py").is_file():
        root.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="forestgain-skysense-") as tmp:
            archive = Path(tmp) / "repo.tar.gz"
            urllib.request.urlretrieve("https://github.com/kang-wu/SkySensePlusPlus/archive/refs/heads/main.tar.gz", archive)
            with tarfile.open(archive) as tar:
                tar.extractall(tmp, filter="data")
            extracted = next(Path(tmp).glob("SkySensePlusPlus-*"))
            if root.exists(): shutil.rmtree(root)
            shutil.copytree(extracted, root)
    return root

class SkySensePPGainModel(nn.Module):
    required_channels = SKYSENSE_S2_BANDS
    input_preprocessing = "physical"
    input_size_multiple = 32

    def __init__(self, in_channels, channel_names, pretrained_checkpoint=None, foundation_train_mode="frozen", **_):
        super().__init__()
        if not pretrained_checkpoint:
            raise ValueError("SkySense++ requires --pretrained_checkpoint (use skysenseapp_release_s2.pth).")
        missing=[b for b in self.required_channels if b not in channel_names]
        if missing: raise ValueError(f"SkySense++ requires channels {missing}; available channels are {channel_names}.")
        try:
            from mmengine.config import Config
            from mmseg.apis import init_model
        except ImportError as exc:
            raise ImportError("SkySense++ requires the official OpenMMLab dependencies (mmengine/mmsegmentation).") from exc
        root=_source_root(); cfg=Config.fromfile(root/"finetune/configs/c2smsflood.py")
        cfg.model.pretrained=None
        cfg.model.decode_head.num_classes=1
        if "auxiliary_head" in cfg.model: cfg.model.auxiliary_head.num_classes=1
        self.model=init_model(cfg, str(Path(pretrained_checkpoint).expanduser().resolve()), device="cpu")
        self.register_buffer("indices",torch.tensor([channel_names.index(b) for b in self.required_channels]),persistent=False)
        self.foundation_train_mode=foundation_train_mode
        self.model.requires_grad_(foundation_train_mode=="full")

    def forward(self,x):
        b,t,_,h,w=x.shape
        if t>1: x=x.mean(dim=1)
        else: x=x[:,0]
        x=x.index_select(1,self.indices.to(x.device))*10000.0
        metas=[dict(img_shape=(h,w),ori_shape=(h,w),pad_shape=(h,w),scale_factor=1.0) for _ in range(b)]
        logits=self.model.encode_decode(x,metas)
        if logits.shape[-2:]!=(h,w): logits=F.interpolate(logits,size=(h,w),mode="bilinear",align_corners=False)
        return logits[:,0]
