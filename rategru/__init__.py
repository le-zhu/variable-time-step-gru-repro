"""Core inference models, physical cache loader, feature builders, and metrics."""

from .cache import (
    MAGNETX_EXPECTED_ROWS,
    MAGNETX_MATERIALS,
    MC2_MATERIALS,
    N87_FREQ_LENGTHS,
    PhysicalDataset,
    prepare_material_cache,
    rms_scales,
    split_indices,
)
from .features import build_grid_batch, irregular_features, random_positions
from .metrics import (
    count_parameters_and_macs,
    hazen_p95,
    load_official_mc2_benchmark,
    score_official_mc2_predictions,
    sequence_relative_errors_pct,
    summarize_five_seeds,
)
from .models import (
    GRU_MODELS,
    PAPER_MODEL_SPECS,
    Case,
    Cell,
    GRUCellModel,
    HardCutNoFeedbackModel,
    ODERNN,
    instantiate_model,
)
from .registry import load_manifest, load_released_checkpoint
from .rollout import rollout_batch

__all__ = [
    "Case",
    "Cell",
    "GRUCellModel",
    "GRU_MODELS",
    "HardCutNoFeedbackModel",
    "MAGNETX_EXPECTED_ROWS",
    "MAGNETX_MATERIALS",
    "MC2_MATERIALS",
    "N87_FREQ_LENGTHS",
    "ODERNN",
    "PAPER_MODEL_SPECS",
    "PhysicalDataset",
    "build_grid_batch",
    "count_parameters_and_macs",
    "hazen_p95",
    "instantiate_model",
    "irregular_features",
    "load_manifest",
    "load_official_mc2_benchmark",
    "load_released_checkpoint",
    "prepare_material_cache",
    "random_positions",
    "rms_scales",
    "rollout_batch",
    "score_official_mc2_predictions",
    "sequence_relative_errors_pct",
    "split_indices",
    "summarize_five_seeds",
]
