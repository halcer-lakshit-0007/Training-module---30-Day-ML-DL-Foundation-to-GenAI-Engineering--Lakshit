"""Prepare one fixed split, run the experiment matrix, and save evidence."""

from pathlib import Path
from typing import Dict

from ann_fundamentals.config import TrainingConfig
from ann_fundamentals.data import load_dataset, prepare_data

from day12_training.config import SEEDS
from day12_training.experiments import ExperimentResult, run_experiments
from day12_training.reporting import write_outputs


def run_workflow(output_dir: Path) -> Dict[str, object]:
    features, labels, feature_names = load_dataset()
    split = prepare_data(
        features,
        labels,
        feature_names,
        TrainingConfig(seed=SEEDS[0]),
    )
    result: ExperimentResult = run_experiments(split)
    output_paths = write_outputs(output_dir, result)
    return {
        "split_sizes": {
            "train": len(split.train_indices),
            "validation": len(split.validation_indices),
            "test": len(split.test_indices),
        },
        "experiment": result,
        "output_paths": output_paths,
    }
