"""CIFAR-10/100 and SVHN input pipelines."""
import numpy as np
import tensorflow as tf


def _normalize(train_x, *others):
    # Torch7 data is NCHW and `data:mean(1)` reduces the sample dimension.
    # In NHWC this is axis=0: a per-spatial-position/per-channel mean.
    # The reference uses one scalar std over the entire training tensor.
    x = train_x.astype("float32") / 255.0
    mean = x.mean(axis=0, keepdims=True)
    std = x.std()
    result = [(x - mean) / max(float(std), 1e-7)]
    for arr in others:
        arr = arr.astype("float32") / 255.0
        result.append((arr - mean) / max(float(std), 1e-7))
    return result


def _augment_cifar(image, label):
    # Random translation up to 4 pixels, then horizontal flip.
    image = tf.pad(image, [[4, 4], [4, 4], [0, 0]], mode="CONSTANT")
    image = tf.image.random_crop(image, [32, 32, 3])
    image = tf.image.random_flip_left_right(image)
    return image, label


def _make_ds(x, y, batch_size, training, augmentation=False, seed=1):
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(min(len(x), 50000), seed=seed,
                        reshuffle_each_iteration=True)
        if augmentation:
            ds = ds.map(_augment_cifar, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=False)
    return ds.prefetch(tf.data.AUTOTUNE)


def load_cifar(dataset="cifar10", batch_size=128, augmentation=True,
               validation_fraction=0.1, seed=1):
    """45k train / 5k validation / 10k test, matching cifar-dataset.lua."""
    if dataset == "cifar10":
        (x_all, y_all), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
        num_classes = 10
    elif dataset == "cifar100":
        (x_all, y_all), (x_test, y_test) = tf.keras.datasets.cifar100.load_data(
            label_mode="fine")
        num_classes = 100
    else:
        raise ValueError("load_cifar supports cifar10 or cifar100")
    y_all = y_all.reshape(-1).astype("int32")
    y_test = y_test.reshape(-1).astype("int32")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x_all))
    x_all, y_all = x_all[order], y_all[order]
    n_val = int(round(len(x_all) * validation_fraction))
    x_train, y_train = x_all[n_val:], y_all[n_val:]
    x_val, y_val = x_all[:n_val], y_all[:n_val]

    x_train, x_val, x_test = _normalize(x_train, x_val, x_test)
    train_ds = _make_ds(x_train, y_train, batch_size, True,
                        augmentation=augmentation, seed=seed)
    val_ds = _make_ds(x_val, y_val, batch_size, False)
    test_ds = _make_ds(x_test, y_test, batch_size, False)
    return train_ds, val_ds, test_ds, num_classes


def _stratified_svhn_indices(labels, per_class):
    """Return the first per_class shuffled examples from each digit class."""
    rng = np.random.default_rng(1)
    selected = []
    for c in range(10):
        idx = np.flatnonzero(labels == c)
        if len(idx) < per_class:
            raise ValueError(f"SVHN class {c} has only {len(idx)} examples")
        rng.shuffle(idx)
        selected.extend(idx[:per_class])
    return np.asarray(selected, dtype=np.int64)


def load_svhn(batch_size=128, seed=1):
    """Reproduce the Lua split: 400/class from train and 200/class from extra
    for validation; remaining train+extra for training; official test split.
    """
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise ImportError("Install tensorflow-datasets to load SVHN: "
                          "pip install tensorflow-datasets") from exc

    train_raw = tfds.load("svhn_cropped", split="train", as_supervised=True,
                          batch_size=-1)
    extra_raw = tfds.load("svhn_cropped", split="extra", as_supervised=True,
                          batch_size=-1)
    test_raw = tfds.load("svhn_cropped", split="test", as_supervised=True,
                         batch_size=-1)
    x_train, y_train = tfds.as_numpy(train_raw)
    x_extra, y_extra = tfds.as_numpy(extra_raw)
    x_test, y_test = tfds.as_numpy(test_raw)
    y_train = y_train.astype("int32")
    y_extra = y_extra.astype("int32")
    y_test = y_test.astype("int32")

    val_train_idx = _stratified_svhn_indices(y_train, 400)
    val_extra_idx = _stratified_svhn_indices(y_extra, 200)
    val_x = np.concatenate([x_train[val_train_idx], x_extra[val_extra_idx]])
    val_y = np.concatenate([y_train[val_train_idx], y_extra[val_extra_idx]])

    train_mask = np.ones(len(y_train), dtype=bool)
    train_mask[val_train_idx] = False
    extra_mask = np.ones(len(y_extra), dtype=bool)
    extra_mask[val_extra_idx] = False
    train_x = np.concatenate([x_train[train_mask], x_extra[extra_mask]])
    train_y = np.concatenate([y_train[train_mask], y_extra[extra_mask]])

    train_x, val_x, x_test = _normalize(train_x, val_x, x_test)
    train_ds = _make_ds(train_x, train_y, batch_size, True, seed=seed)
    val_ds = _make_ds(val_x, val_y, batch_size, False)
    test_ds = _make_ds(x_test, y_test, batch_size, False)
    return train_ds, val_ds, test_ds, 10


def load_data(config):
    if config.dataset in {"cifar10", "cifar100"}:
        return load_cifar(config.dataset, config.batch_size,
                          config.augmentation, config.validation_fraction,
                          config.seed)
    return load_svhn(config.batch_size, config.seed)
