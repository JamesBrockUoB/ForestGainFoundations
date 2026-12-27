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

Run training from the `ModelDev` directory. TiMo requires an explicit checkpoint
argument; no checkpoint environment variable or local upstream checkout is
needed:

```bash
python train.py \
  --model_type timo \
  --sources s1 s2 \
  --checkpoint /models/timo_checkpoint.pth \
  --foundation_train_mode frozen
```

The adapter declares the ten S2 bands it consumes. The repository stores them as
`B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12`; the adapter reorders them to TiMo's
pretraining order, `B2, B3, B4, B5, B6, B7, B8, B8A, B11, B12`. It supplies
reflectance in 0-1 units (the project's S2 DN-to-reflectance conversion), not
the project's percentile-normalized values. Do not add derived-index channels.
The model uses ordinal sequence positions as in the upstream segmentation
implementation; selected frames must be sorted chronologically.

Inputs must be square and have sides divisible by 32. TiMo's attention helper
uses the current CUDA device directly, so use a CUDA training process.

`--foundation_train_mode` supports:

- `frozen`: keep the pretrained encoder frozen and train the segmentation decoder/head.
- `last_stage`: train the encoder's final stage as well as the decoder/head.
- `full`: fine-tune the entire encoder.

The current optimizer uses one learning rate for trainable parameters. Record
the checkpoint SHA-256 with benchmark results.

Additional model adapters should follow the same input/output contract while
keeping their upstream encoder implementation, checkpoint, modality mapping,
and normalization explicit and independently configurable.

The supported S2 foundation models are `terramind`, `prithvi_eo2`, `anysat`,
`skysensepp`, and `timo`. Pass a local weight file with
`--pretrained_checkpoint` (or its `--checkpoint` alias) when you have one.
TerraMind, Prithvi, and AnySat can use their official library/default loader;
SkySense++ and TiMo require downloaded weights.

ModelDev dependencies are declared in `requirements.txt` and `pyproject.toml`.
Install the platform-specific PyTorch build first, then run:

```bash
python -m pip install -r requirements.txt
```

AnySat and TiMo fetch only their official source code into the Torch cache when
the adapter is first loaded. They do not require an upstream checkout.

For SkySense++, use the S2 checkpoint named `skysensepp_release_s2.pth`.

## Smoke tests

From the `ModelDev` directory, each command below constructs the adapter and
runs one training and one validation batch. The commands use the checkpoints
stored in `foundation_models/checkpoints/`:

```bash
python train.py --model_type anysat --sources s2 \
  --checkpoint foundation_models/checkpoints/AnySat_full.pth \
  --data_dir ../DataCollection/data/test_tiles \
  --epochs 1 --patience 0 --batch_size 1 \
  --limit_train_batches 1 --limit_val_batches 1 --skip_test_eval

python train.py --model_type prithvi_eo2 --sources s2 \
  --checkpoint foundation_models/checkpoints/Prithvi_EO_V2_300M.pt \
  --data_dir ../DataCollection/data/test_tiles \
  --epochs 1 --patience 0 --batch_size 1 \
  --limit_train_batches 1 --limit_val_batches 1 --skip_test_eval

python train.py --model_type terramind --sources s2 \
  --checkpoint foundation_models/checkpoints/TerraMind_v1_base.pt \
  --data_dir ../DataCollection/data/test_tiles \
  --epochs 1 --patience 0 --batch_size 1 \
  --limit_train_batches 1 --limit_val_batches 1 --skip_test_eval

python train.py --model_type skysensepp --sources s2 \
  --checkpoint foundation_models/checkpoints/skysensepp_release_s2.pth \
  --data_dir ../DataCollection/data/test_tiles \
  --epochs 1 --patience 0 --batch_size 1 \
  --limit_train_batches 1 --limit_val_batches 1 --skip_test_eval

python train.py --model_type timo --sources s2 \
  --checkpoint foundation_models/checkpoints/TiMo-large.pth \
  --data_dir ../DataCollection/data/test_tiles \
  --epochs 1 --patience 0 --batch_size 1 \
  --limit_train_batches 1 --limit_val_batches 1 --skip_test_eval
```

TiMo requires CUDA; the other four adapters can be smoke-tested on CPU or an
accelerator supported by the installed PyTorch build, subject to memory.

## AnySat (S1 and S2)

AnySat's official released encoder provides dense per-pixel features and
supports Sentinel-1 and Sentinel-2 time series. The adapter calls its official
PyTorch Hub entrypoint, which downloads and caches the default model. Train
with S2 alone or with both modalities:

```bash
python train.py \
  --model_type anysat \
  --sources s1 s2 \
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
Install TerraTorch from its official package instructions. The adapter uses
TerraTorch's installed factory, which loads the default Prithvi weights:

```bash
python train.py \
  --model_type prithvi_eo2 \
  --sources s2 \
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

The model type selects the official implementation. If a checkpoint is passed,
it overrides the implementation's normal pretrained weights:

```bash
python train.py --model_type timo --checkpoint /path/to/checkpoint.pth
```

AnySat is loaded through its official PyTorch Hub entrypoint and TerraTorch
loads Prithvi through its installed registry. TiMo's official repository does
not currently expose an installable pretrained loader, so TiMo requires an
explicit checkpoint and its upstream segmentation modules available in the
Python environment.
