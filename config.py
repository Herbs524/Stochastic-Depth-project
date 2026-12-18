"""Configuration for the CIFAR/SVHN Stochastic Depth reproduction."""
from dataclasses import dataclass
from pathlib import Path

@dataclass
class Config:
    dataset: str = "cifar10"       # cifar10, cifar100, svhn
    n: int = 18                    # depth is 6*N + 2
    death_mode: str = "lin_decay"  # lin_decay or uniform
    death_rate: float = 0.5        # maximum death probability
    batch_size: int = 128
    epochs: int = 500
    learning_rate: float = 0.1
    momentum: float = 0.9
    weight_decay: float = 1e-4
    nesterov: bool = True
    augmentation: bool = True      # CIFAR only
    seed: int = 1
    output_dir: str = "results"
    validation_fraction: float = 0.1  # used only by CIFAR loader

    def validate(self):
        self.dataset = self.dataset.lower()
        if self.dataset not in {"cifar10", "cifar100", "svhn"}:
            raise ValueError("dataset must be cifar10, cifar100, or svhn")
        if self.n < 1:
            raise ValueError("n must be >= 1")
        if self.death_mode not in {"lin_decay", "uniform"}:
            raise ValueError("death_mode must be lin_decay or uniform")
        if not 0 <= self.death_rate < 1:
            raise ValueError("death_rate must be in [0, 1)")
        if self.batch_size < 1 or self.epochs < 1:
            raise ValueError("batch_size and epochs must be positive")
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        return self
