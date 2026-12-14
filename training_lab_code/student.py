"""M4：S2–S3 训练与验证；S1 在 data.get_batch，M1–M3 继续复用。"""

import torch

from .losses import cross_entropy
from .optimizer import clip_gradients  # noqa: F401 -- S2 使用


def forward_loss(model, x, y, precision="fp32"):
    """已提供：参数保持 FP32；可选 CUDA BF16 autocast，损失在 FP32 下计算。"""
    if precision == "bf16" and x.device.type != "cuda":
        raise ValueError("课程 bf16 模式仅用于 CUDA；CPU 验收用 fp32")
    with torch.autocast(
        device_type=x.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
    ):
        return cross_entropy(model(x), y)


def train_step(model, optimizer, batches, max_norm=1.0, precision="fp32"):
    optimizer.zero_grad()
    total_loss = 0.0
    for x, y in batches:
        loss = forward_loss(model, x, y, precision)
        if not torch.isfinite(loss):
            raise FloatingPointError("训练 loss 非有限，停止更新")
        total_loss += loss.detach().item()
        (loss / len(batches)).backward()
    clip_gradients(model.parameters(), max_norm)
    optimizer.step()
    return total_loss / len(batches)


def weighted_validation_loss(batch_mean_losses, token_counts):
    total_tokens = sum(token_counts)
    return (
        sum(loss * count for loss, count in zip(batch_mean_losses, token_counts))
        / total_tokens
    )
