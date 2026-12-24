# Pretrained model adapters

Foundation-model adapters use the same `(B, T, C, H, W)` interface and output
full-resolution binary gain logits as the benchmark architectures. The dataset
provides the complete channel stack selected with `--sources`; each adapter
declares the canonical channels it consumes and selects those channels in the
order expected by its pretrained encoder. Adapters do not change the gain-label,
split, loss, or metric pipeline.

## TiMo (initial S2 adapter)

The TiMo adapter uses the official encoder and UPerHead implementation from the
upstream repository, loads the pretrained encoder checkpoint, and trains a
one-channel gain head. By default the pretrained encoder is frozen. The
checkpoint is not included in this repository; download it from the official
[TiMo repository](https://github.com/MiliLab/TiMo) using the link in its
Pre-trained Checkpoints section.

Use the upstream revision tested for this adapter:

```bash
git clone https://github.com/MiliLab/TiMo.git /path/to/TiMo
git -C /path/to/TiMo checkout 7f2d81f6f821d9460f30c89792d0cd85f8f3129f
```

Run training from `ModelDev` and point to both the source checkout and the
downloaded checkpoint. The full dataset channel stack can include S1 alongside
S2; TiMo selects its required optical bands from it:

```bash
python train.py \
  --model_type timo \
  --sources s1 s2 \
  --model_root /path/to/TiMo \
  --pretrained_checkpoint /path/to/TiMo/checkpoint.pth \
  --foundation_train_mode frozen
```

The adapter declares the ten S2 bands it consumes. The repository stores them as
`B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12`; the adapter reorders them to TiMo's
pretraining order, `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12`. It supplies
reflectance in 0-1 units (the project's S2 DN-to-reflectance conversion), not
the project's percentile-normalized values. Do not add derived-index channels.
The model uses ordinal sequence positions as in the upstream segmentation
implementation; selected frames must be sorted chronologically.

Inputs must be square and have sides divisible by 32. The official TiMo
implementation and its dependencies are imported from the external checkout;
they are not copied or patched here. Install a PyTorch/timm/mmengine combination
that supports that checkout in the active ForestGain environment. TiMo's
attention helper uses the current CUDA device directly, so use a CUDA training
process (single device or a setup that sets the active device correctly).

`--foundation_train_mode` supports:

- `frozen`: keep the pretrained encoder frozen and train the segmentation decoder/head.
- `last_stage`: train the encoder's final stage as well as the decoder/head.
- `full`: fine-tune the entire encoder.

The current optimizer uses one learning rate for trainable parameters. Record the upstream checkout
revision and checkpoint SHA-256 with benchmark results:

```bash
git -C /path/to/TiMo rev-parse HEAD
sha256sum /path/to/TiMo/checkpoint.pth
```

Additional model adapters should follow the same input/output contract while
keeping their upstream encoder implementation, checkpoint, modality mapping,
and normalization explicit and independently configurable.
