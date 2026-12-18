"""Training/evaluation entry point. Works as a script or imported in notebooks."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from config import Config
from data import load_data
from model import build_stochastic_depth_resnet


def learning_rate_for_epoch(epoch, epochs, dataset):
    # Reference main.lua uses these dataset-specific fractional milestones.
    if dataset == "svhn":
        first, second = 0.6, 0.7
    else:
        first, second = 0.5, 0.75
    if epoch < epochs * first:
        return 0.1
    if epoch < epochs * second:
        return 0.01
    return 0.001


def evaluate(model, dataset):
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    loss_metric = tf.keras.metrics.Mean()
    acc_metric = tf.keras.metrics.SparseCategoricalAccuracy()
    for images, labels in dataset:
        logits = model(images, training=False)
        loss_metric.update_state(loss_fn(labels, logits))
        acc_metric.update_state(labels, logits)
    return {"loss": float(loss_metric.result().numpy()),
            "accuracy": float(acc_metric.result().numpy()),
            "error": float(1.0 - acc_metric.result().numpy())}


def run(config):
    config.validate()
    tf.keras.utils.set_random_seed(config.seed)
    print("TensorFlow:", tf.__version__)
    print("Visible GPUs:", tf.config.list_physical_devices("GPU"))

    train_ds, val_ds, test_ds, num_classes = load_data(config)
    model = build_stochastic_depth_resnet(
        n=config.n, num_classes=num_classes,
        death_rate=config.death_rate, death_mode=config.death_mode)

    optimizer = tf.keras.optimizers.SGD(
        learning_rate=config.learning_rate,
        momentum=config.momentum, nesterov=config.nesterov)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    train_loss = tf.keras.metrics.Mean()
    train_acc = tf.keras.metrics.SparseCategoricalAccuracy()

    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_val = float("inf")

    @tf.function
    def train_step(images, labels):
        with tf.GradientTape() as tape:
            logits = model(images, training=True)
            loss = loss_fn(labels, logits)
            if model.losses:
                loss += tf.add_n(model.losses)
        grads = tape.gradient(loss, model.trainable_variables)
        # Torch7 optim.sgd(weightDecay=...) adds weightDecay * parameter
        # to every gradient (coupled L2), including biases/BN parameters.
        # Apply it explicitly for closer parity with the source training loop.
        if config.weight_decay:
            grads = [
                (g + tf.cast(config.weight_decay, v.dtype) * v)
                if g is not None else None
                for g, v in zip(grads, model.trainable_variables)
            ]
        optimizer.apply_gradients(
            [(g, v) for g, v in zip(grads, model.trainable_variables)
             if g is not None])
        train_loss.update_state(loss)
        train_acc.update_state(labels, logits)
        return loss

    for epoch in range(config.epochs):
        start = time.time()
        lr = learning_rate_for_epoch(epoch, config.epochs, config.dataset)
        optimizer.learning_rate.assign(lr)
        train_loss.reset_state()
        train_acc.reset_state()

        for images, labels in train_ds:
            train_step(images, labels)

        val = evaluate(model, val_ds)
        record = {
            "epoch": epoch + 1, "learning_rate": lr,
            "train_loss": float(train_loss.result().numpy()),
            "train_accuracy": float(train_acc.result().numpy()),
            "val_loss": val["loss"], "val_accuracy": val["accuracy"],
            "val_error": val["error"], "seconds": time.time() - start,
        }
        history.append(record)
        print(
            f"Epoch {epoch+1:03d}/{config.epochs} | "
            f"lr={lr:g} | train_acc={record['train_accuracy']:.4f} | "
            f"val_error={val['error']:.4f} | {record['seconds']:.1f}s"
        )

        if val["error"] < best_val:
            best_val = val["error"]
            model.save(out_dir / "best_model.keras")

        with open(out_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    # Like the Lua code, report test error throughout training; this final
    # test evaluation is kept separate from model selection.
    test = evaluate(model, test_ds)
    print(f"Final test error: {test['error']:.4f}")
    model.save(out_dir / "final_model.keras")
    return model, history, test


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10",
                   choices=["cifar10", "cifar100", "svhn"])
    p.add_argument("--n", type=int, default=18)
    p.add_argument("--death-mode", default="lin_decay",
                   choices=["lin_decay", "uniform"])
    p.add_argument("--death-rate", type=float, default=0.5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--no-augmentation", action="store_true")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--seed", type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    a = parse_args()
    cfg = Config(dataset=a.dataset, n=a.n, death_mode=a.death_mode,
                 death_rate=a.death_rate, batch_size=a.batch_size,
                 epochs=a.epochs, augmentation=not a.no_augmentation,
                 output_dir=a.output_dir, seed=a.seed)
    run(cfg)
