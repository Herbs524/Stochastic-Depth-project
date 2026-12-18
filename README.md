# Stochastic Depth (TensorFlow)

This is a TensorFlow/Keras translation of the uploaded Torch7 implementation:
`main.lua`, `ResidualDrop.lua`, `cifar-dataset.lua`, and `svhn-dataset.lua`.

## Files

- `config.py`: experiment configuration.
- `data.py`: CIFAR-10/100 and SVHN loading, split, normalization and augmentation.
- `model.py`: CIFAR ResNet with the `ResidualDrop` stochastic-depth block.
- `train.py`: SGD training loop, learning-rate schedule, validation and checkpoints.
- `stochastic_depth_tf.ipynb`: notebook entry point.

## Run in Colab

Upload/unzip this folder in Colab, then:

```python
!pip install -r requirements.txt
```

```python
from config import Config
from train import run

cfg = Config(
    dataset="cifar10",
    n=18,                    # network depth = 6*N + 2 = 110
    death_mode="lin_decay",
    death_rate=0.5,
    batch_size=128,
    epochs=500,
    augmentation=True,
    output_dir="results",
)
model, history, test = run(cfg)
```

For a quick smoke test, start with `n=2`, `epochs=2`, `death_rate=0.2`.
The paper-scale setting `n=18`, `epochs=500` is substantially more expensive.

## Run from a terminal

```bash
python train.py --dataset cifar10 --n 18 --death-mode lin_decay \
  --death-rate 0.5 --batch-size 128 --epochs 500
```

Use `--dataset cifar100` or `--dataset svhn` for the other datasets.
SVHN requires `tensorflow-datasets`, included in requirements.

## Important implementation notes

1. **Gate sampling:** one scalar Bernoulli gate is sampled for each residual
   block on each training minibatch, shared across examples. A dropped block
   bypasses its residual branch. Kept branches are not divided by survival
   probability during training.
2. **Inference:** all blocks are active and each residual branch is multiplied
   by its survival probability, as in `ResidualDrop.lua`.
3. **Death-rate schedule:** `uniform` gives every residual block the configured
   death rate. `lin_decay` increases death rate linearly from the first to the
   last block. The architecture contains `3*N` residual blocks.
4. **Architecture:** initial 16-channel convolution; three groups of `N`
   residual blocks with 16/32/64 channels; downsampling at the first block of
   groups 2 and 3; global average pooling and linear classifier. Depth is
   `6*N + 2`.
5. **Shortcut option A:** spatial average pooling on downsampling and zero
   padding in the channel dimension when channels increase.
6. **Normalization:** training-set mean over the sample dimension at each
   spatial position/channel, plus one scalar standard deviation, following
   Torch7's `data:mean(1)` and `data:std()` in the uploaded Lua loaders.
7. **CIFAR split:** shuffled official training set split into 45,000 training
   and 5,000 validation examples; official test set is unchanged.
8. **SVHN split:** 400 examples per class from `train` and 200 per class from
   `extra` are held out for validation; the remainder forms training data.
   This mirrors the intent and counts in `svhn-dataset.lua`. The exact selected
   examples will differ because the TensorFlow dataset ordering and RNG differ
   from Torch7.
9. **Augmentation:** CIFAR uses zero-padded random crop (up to 4 pixels) and
   random horizontal flip. Disable for SVHN, as in the original code.

## Differences from the Torch7 training loop

- TensorFlow uses `tf.data`, Keras optimizers and `GradientTape`.
- The original Torch code applies coupled L2 weight decay through SGD's
  `weightDecay`. This version explicitly adds `weight_decay * parameter` to
  each gradient, including biases and BatchNorm parameters, to match that
  behavior more closely.
- The Lua code evaluates both validation and test sets periodically and uses
  SVHN iteration-based accounting. This version validates each epoch and
  evaluates the test set at the end to avoid using test data for model
  selection.
- Floating-point results will not exactly match Torch7/CUDA/cuDNN because
  framework kernels, initialization RNG, data ordering and optimizer details
  differ.

## Reproduction checklist

- Start with the smoke test and verify output shapes / loss decreases.
- Then run `n=18`, `death_rate=0.5`, `lin_decay`.
- Compare `death_rate=0` (ordinary ResNet) against stochastic depth.
- Save TensorFlow version, GPU model, seed, dataset split and configuration
  alongside reported errors.
