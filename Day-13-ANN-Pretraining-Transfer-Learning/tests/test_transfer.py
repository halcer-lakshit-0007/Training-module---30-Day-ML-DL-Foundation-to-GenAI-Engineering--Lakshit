import numpy as np
import pytest

from ann_fundamentals.model import BinaryMLP

from day13_transfer.config import SEEDS, STRATEGIES, training_config
from day13_transfer.data import prepare_transfer_data
from day13_transfer.experiment import (
    _copy_pretrained_hidden,
    binary_metrics,
)
from day13_transfer.workflow import run_workflow


def test_transfer_partitions_are_disjoint_and_target_labels_are_balanced():
    splits = prepare_transfer_data()
    source_rows = set(splits.source_train_indices) | set(
        splits.source_validation_indices
    )
    target_rows = (
        set(splits.target_train_indices)
        | set(splits.target_validation_indices)
        | set(splits.target_test_indices)
    )

    assert source_rows.isdisjoint(target_rows)
    assert len(splits.target_train_indices) == 40
    assert len(splits.target_validation_indices) == 20
    assert np.bincount(splits.y_target_train.astype(int)).tolist() == [20, 20]
    assert np.bincount(splits.y_target_validation.astype(int)).tolist() == [10, 10]
    assert np.bincount(splits.y_target_test.astype(int)).min() > 0
    assert len(splits.manifest) == 1797
    assert {
        row["partition"] for row in splits.manifest
    } >= {
        "source_train",
        "source_validation",
        "target_train",
        "target_validation",
        "target_test",
        "held_out_other_digit",
        "unused",
    }


def test_transfer_strategies_hold_training_protocol_constant():
    assert [strategy.name for strategy in STRATEGIES] == [
        "scratch",
        "frozen_features",
        "fine_tuning",
    ]
    assert SEEDS == (42, 43, 44)
    frozen = next(strategy for strategy in STRATEGIES if strategy.name == "frozen_features")
    fine_tuned = next(strategy for strategy in STRATEGIES if strategy.name == "fine_tuning")
    assert frozen.uses_pretrained_hidden
    assert not frozen.train_hidden_layer
    assert fine_tuned.uses_pretrained_hidden
    assert fine_tuned.train_hidden_layer
    assert training_config(42, target=True, train_hidden_layer=False).batch_size == 8


def test_pretrained_hidden_layer_is_copied_not_shared_and_shape_checked():
    source = BinaryMLP(input_dim=64, hidden_units=16, seed=10)
    target = BinaryMLP(input_dim=64, hidden_units=16, seed=11)

    _copy_pretrained_hidden(target, source)

    np.testing.assert_array_equal(target.W1, source.W1)
    np.testing.assert_array_equal(target.b1, source.b1)
    assert target.W1 is not source.W1
    target.W1[0, 0] += 1.0
    assert target.W1[0, 0] != source.W1[0, 0]
    with pytest.raises(ValueError, match="shapes"):
        _copy_pretrained_hidden(
            BinaryMLP(input_dim=64, hidden_units=8, seed=12),
            source,
        )


def test_binary_metrics_return_confusion_counts_and_reject_bad_inputs():
    metrics = binary_metrics(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([0.1, 0.8, 0.7, 0.2]),
    )

    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1
    assert metrics["accuracy"] == 0.5
    with pytest.raises(ValueError, match="aligned"):
        binary_metrics(np.array([0.0, 1.0]), np.array([0.1]))


def test_workflow_writes_complete_transfer_evidence(tmp_path):
    outcome = run_workflow(tmp_path)

    assert len(outcome["result"].source_trials) == 3
    assert len(outcome["result"].trials) == 9
    assert len(outcome["result"].summary) == 3
    assert len(outcome["result"].test_predictions) == 3 * 3 * len(
        outcome["splits"].y_target_test
    )
    assert set(path.name for path in outcome["output_paths"].values()) == {
        "experiment_summary.csv",
        "trial_metrics.csv",
        "source_pretraining_metrics.csv",
        "learning_curves.csv",
        "test_predictions.csv",
        "data_split_manifest.csv",
        "run_report.md",
    }
    report = outcome["output_paths"]["run_report.md"].read_text(encoding="utf-8")
    assert "Pretraining, transfer and inference" in report
    assert "Paired comparison against scratch" in report
    assert "upstream dataset terms" in report
