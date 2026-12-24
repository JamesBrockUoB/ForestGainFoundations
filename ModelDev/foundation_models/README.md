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

## AnySat (S1 and S2)

AnySat's official released encoder provides dense per-pixel features and
supports Sentinel-1 and Sentinel-2 time series. Clone the upstream repository
and download its `AnySat.pth` checkpoint from the official Hugging Face model
page:

```bash
git clone https://github.com/gastruc/AnySat.git /path/to/AnySat
git -C /path/to/AnySat checkout 5f6f475e1a22ce5e3a56a5b18f4ed6d24eca2a4a
```

Download `AnySat.pth` from the official
[AnySat Hugging Face model page](https://huggingface.co/g-astruc/AnySat).
Train with S2 alone or with both modalities:

```bash
python train.py \
  --model_type anysat \
  --sources s1 s2 \
  --model_root /path/to/AnySat \
  --pretrained_checkpoint /path/to/AnySat.pth \
  --model_opt patch_size_m=80 \
  --foundation_train_mode frozen
```

The adapter always uses the ten S2 bands in AnySat's expected order. If S1 is
present in the selected dataset, it also supplies VV, VH, and the VV/VH ratio;
the ratio is reconstructed from the project's VH-minus-VV dB channel and S1
inputs are standardized per tile. The adapter passes the annual sequence dates
as elapsed days from the first selected year. AnySat's own S2 temporal encoder
and multimodal fusion remain intact, and its dense S2 features feed a newly
initialized binary head.

`patch_size_m` must be a multiple of 10. Its default of 80 limits the 256-pixel
tile to 1024 spatial patches while the dense output is restored to the input
resolution. Choose a larger physical patch size for larger tiles; the tile
dimensions must be divisible by `patch_size_m / 10`. AnySat uses its official
base encoder and does not require FlashAttention.

## Prithvi-EO-2.0 (S2)

Prithvi-EO-2.0 is a multispectral temporal encoder pretrained on HLS optical
imagery. Its adapter uses the pretrained six-band intersection with this
dataset, in HLS order: B2, B3, B4, B8A, B11, B12. It uses TerraTorch's official
Prithvi-EO-2.0-300M backbone and UPerNet decoder, with a binary output head.
Install TerraTorch using the instructions in the official
[TerraTorch repository](https://github.com/IBM/terratorch), and clone its source
checkout:

```bash
git clone https://github.com/IBM/terratorch.git /path/to/terratorch
git -C /path/to/terratorch checkout 1d45f7fcb3b4f70f84c918afefe96cabfad98434
```

Download the official `Prithvi_EO_V2_300M.pt` checkpoint from the
[Prithvi-EO-2.0 Hugging Face collection](https://huggingface.co/ibm-nasa-geospatial)
and train:

```bash
python train.py \
  --model_type prithvi_eo2 \
  --sources s2 \
  --model_root /path/to/terratorch \
  --pretrained_checkpoint /path/to/Prithvi_EO_V2_300M.pt \
  --foundation_train_mode frozen
```

The adapter applies TerraTorch's published Prithvi-EO-2.0 HLS mean and
standard-deviation normalization to S2 reflectance, converted to the expected
0-10000 scale. It area-resamples the 10 m inputs to a nearby 30 m grid aligned
to the backbone's 16-pixel patches, uses the selected annual frames without
synthetic metadata, and upsamples dense logits to the source tile dimensions.
This remains an adaptation from 30 m HLS pretraining to annual S2 composites;
fine-tuning and a smaller batch size may be needed. The 300M backbone is
memory-intensive.

Both adapters use `--foundation_train_mode` (`frozen`, `last_stage`, or `full`)
and the same gain labels, splits, loss functions, metrics, and checkpoint
evaluation as the existing benchmark models.

Record source and weight revisions with each benchmark:

```bash
git -C /path/to/AnySat rev-parse HEAD
git -C /path/to/terratorch rev-parse HEAD
sha256sum /path/to/AnySat.pth /path/to/Prithvi_EO_V2_300M.pt
```
