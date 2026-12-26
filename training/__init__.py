"""CUDA-only FP32 fused training subsystem for all evaluated architectures."""

from .cuda_driver import require_cuda_training_environment
from .trainer import LR3_GRID, TrainSchedule, configure_cuda_reproducibility, run_three_stage_training

__all__ = [
    "LR3_GRID",
    "TrainSchedule",
    "configure_cuda_reproducibility",
    "require_cuda_training_environment",
    "run_three_stage_training",
]
