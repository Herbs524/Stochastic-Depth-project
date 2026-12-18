"""CIFAR-style Stochastic Depth ResNet, TensorFlow/Keras implementation."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class ResidualDrop(layers.Layer):
    """A residual block whose residual branch is dropped as one unit.

    Training: one Bernoulli gate per block per minibatch. If dropped, only
    the shortcut is used. If kept, residual branch is used without scaling.
    Inference: residual branch is multiplied by its survival probability.
    """
    def __init__(self, in_channels, out_channels, stride=1,
                 death_rate=0.0, name=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.stride = int(stride)
        self.death_rate = float(death_rate)
        self.survival_probability = 1.0 - self.death_rate

        self.conv1 = layers.Conv2D(
            out_channels, 3, strides=stride, padding="same",
            use_bias=True, kernel_initializer="he_normal")
        self.bn1 = layers.BatchNormalization()
        self.relu1 = layers.ReLU()
        self.conv2 = layers.Conv2D(
            out_channels, 3, strides=1, padding="same",
            use_bias=True, kernel_initializer="he_normal")
        self.bn2 = layers.BatchNormalization()

        # Option A shortcut from the reference implementation:
        # identity for equal dimensions; average-pool spatially and zero-pad
        # channels when the number of channels increases.
        self.pool = (layers.AveragePooling2D(pool_size=stride, strides=stride)
                     if stride > 1 else None)

    def _shortcut(self, x):
        y = self.pool(x) if self.pool is not None else x
        channel_gap = self.out_channels - self.in_channels
        if channel_gap > 0:
            # Pad channels only; split padding as evenly as possible.
            before = channel_gap // 2
            after = channel_gap - before
            y = tf.pad(y, [[0, 0], [0, 0], [0, 0], [before, after]])
        elif channel_gap < 0:
            raise ValueError("out_channels must be >= in_channels")
        return y

    def _residual(self, x, training):
        y = self.conv1(x)
        y = self.bn1(y, training=training)
        y = self.relu1(y)
        y = self.conv2(y)
        return self.bn2(y, training=training)

    def call(self, inputs, training=None):
        shortcut = self._shortcut(inputs)

        def train_path():
            # Scalar gate shared by all examples and pixels in this minibatch.
            keep = tf.random.uniform(()) >= self.death_rate
            return tf.cond(
                keep,
                lambda: shortcut + self._residual(inputs, training=True),
                lambda: shortcut)

        def eval_path():
            residual = self._residual(inputs, training=False)
            return shortcut + self.survival_probability * residual

        if training is None:
            training = False
        if isinstance(training, bool):
            return train_path() if training else eval_path()
        return tf.cond(tf.cast(training, tf.bool), train_path, eval_path)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
            "stride": self.stride,
            "death_rate": self.death_rate,
        })
        return cfg


def build_stochastic_depth_resnet(n=18, num_classes=10,
                                  death_rate=0.5,
                                  death_mode="lin_decay"):
    """Build the original 6*N+2 CIFAR ResNet layout."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if death_mode not in {"lin_decay", "uniform"}:
        raise ValueError("death_mode must be lin_decay or uniform")

    # There are 3*N residual blocks in the reference architecture.
    total_blocks = 3 * n
    rates = []
    for i in range(1, total_blocks + 1):
        if death_mode == "uniform":
            rates.append(death_rate)
        else:
            rates.append((i / total_blocks) * death_rate)

    inputs = keras.Input(shape=(32, 32, 3))
    x = layers.Conv2D(16, 3, padding="same", use_bias=True,
                      kernel_initializer="he_normal")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    block_index = 0
    in_channels = 16

    # Group 1: N blocks, 16 channels, 32x32.
    for _ in range(n):
        block_index += 1
        x = ResidualDrop(in_channels, 16, 1, rates[block_index - 1],
                         name=f"residual_drop_{block_index}")(x)
        x = layers.ReLU()(x)
        in_channels = 16

    # Group 2: first block downsamples and expands channels; then N-1 blocks.
    for j in range(n):
        block_index += 1
        stride = 2 if j == 0 else 1
        x = ResidualDrop(in_channels, 32, stride, rates[block_index - 1],
                         name=f"residual_drop_{block_index}")(x)
        x = layers.ReLU()(x)
        in_channels = 32

    # Group 3.
    for j in range(n):
        block_index += 1
        stride = 2 if j == 0 else 1
        x = ResidualDrop(in_channels, 64, stride, rates[block_index - 1],
                         name=f"residual_drop_{block_index}")(x)
        x = layers.ReLU()(x)
        in_channels = 64

    x = layers.GlobalAveragePooling2D()(x)
    outputs = layers.Dense(num_classes)(x)  # logits; sparse CE from_logits=True
    return keras.Model(inputs, outputs, name=f"stochastic_depth_resnet_{6*n+2}")
