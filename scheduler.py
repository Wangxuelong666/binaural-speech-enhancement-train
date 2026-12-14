import math
from abc import abstractmethod
from torch.optim import lr_scheduler


class BaseLRScheduler(lr_scheduler._LRScheduler):
    def __init__(self, optimizer, last_epoch=-1):
        super().__init__(optimizer, last_epoch)

    @abstractmethod
    def get_lr(self):
        raise NotImplementedError


class LinearWarmupCosineAnnealingLR(BaseLRScheduler):
    def __init__(self, optimizer, warmup_steps, decay_until_step, max_lr, min_lr, last_epoch=-1):
        self.optimizer = optimizer
        self.warmup_steps = max(int(warmup_steps), 1)
        self.decay_until_step = max(int(decay_until_step), self.warmup_steps + 1)
        self.min_lr = float(min_lr)
        self.max_lr = float(max_lr)
        super().__init__(optimizer, last_epoch)

    @staticmethod
    def compute_lr(step, warmup_steps, decay_until_step, max_lr, min_lr):
        if step < warmup_steps:
            return max_lr * max(step, 1) / warmup_steps
        if step >= decay_until_step:
            return min_lr
        decay_ratio = (step - warmup_steps) / (decay_until_step - warmup_steps)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return min_lr + coeff * (max_lr - min_lr)

    def get_lr(self):
        step = self.last_epoch
        lr = self.compute_lr(step, self.warmup_steps, self.decay_until_step, self.max_lr, self.min_lr)
        return [lr for _ in self.optimizer.param_groups]
