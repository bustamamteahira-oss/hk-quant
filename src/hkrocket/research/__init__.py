from .event_study import run_event_study, write_event_study_report
from .surge_study import (
    build_unified_surge_features,
    compute_vectorized_triple_barrier_and_speed,
    run_surge_study,
)
from .validation import WalkForwardFold, evaluate_surge_folds, generate_purged_walk_forward_splits

__all__ = [
    "run_event_study",
    "write_event_study_report",
    "WalkForwardFold",
    "generate_purged_walk_forward_splits",
    "evaluate_surge_folds",
    "build_unified_surge_features",
    "compute_vectorized_triple_barrier_and_speed",
    "run_surge_study",
]
