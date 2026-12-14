"""Command-line entry point for Day 10 controlled model experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from ticket_tuning.data import DataQualityError
from ticket_tuning.workflow import run_workflow

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    PROJECT_ROOT.parent
    / "Day-01-Python-Engineering-Ticket-Data-Pipeline"
    / "data"
    / "tickets_synthetic.csv"
)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare controlled ticket model experiments using validation data."
    )
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    args = parser.parse_args(argv)
    try:
        result = run_workflow(args.input, args.output_dir)
    except (DataQualityError, OSError) as exc:
        parser.exit(2, f"ticket-tuning: error: {exc}\n")

    print(f"Splits: {result.split_sizes}")
    print("Validation experiments:")
    for row in result.experiment.experiment_table.itertuples(index=False):
        print(
            f"{row.model}: train macro-F1={row.train_macro_f1:.3f}; "
            f"validation macro-F1={row.validation_macro_f1:.3f}, "
            f"accuracy={row.validation_accuracy:.3f}, "
            f"balanced accuracy={row.validation_balanced_accuracy:.3f}, "
            f"weighted-F1={row.validation_weighted_f1:.3f}, "
            f"log-loss={row.validation_log_loss:.3f}, "
            f"Brier={row.validation_multiclass_brier_score:.3f}, "
            f"top-2={row.validation_top_2_accuracy:.3f}, "
            f"MCC={row.validation_matthews_corrcoef:.3f}, "
            f"macro-ROC-AUC={row.validation_macro_roc_auc_ovr:.3f}"
        )
    selected = result.experiment.selected_candidate.name
    final = result.experiment.final_test_metrics
    overall = final.loc[final["metric_scope"].eq("overall")].iloc[0]
    print(
        f"Selected by validation: {selected}; one-time final test "
        f"macro-F1={overall['macro_f1']:.3f}, "
        f"accuracy={overall['accuracy']:.3f}, "
        f"balanced accuracy={overall['balanced_accuracy']:.3f}, "
        f"log-loss={overall['log_loss']:.3f}, "
        f"MCC={overall['matthews_corrcoef']:.3f}"
    )
    print(f"Report: {result.output_paths['performance_report.md']}")
    return 0
