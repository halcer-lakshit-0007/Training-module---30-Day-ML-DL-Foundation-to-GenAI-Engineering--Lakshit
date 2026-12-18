"""Run the fixed source/target pipeline and write result artifacts."""

from pathlib import Path
from typing import Dict

from day13_transfer.data import prepare_transfer_data
from day13_transfer.experiment import run_transfer_experiment
from day13_transfer.reporting import write_outputs


def run_workflow(output_dir: Path) -> Dict[str, object]:
    splits = prepare_transfer_data()
    result = run_transfer_experiment(splits)
    output_paths = write_outputs(output_dir, result, splits)
    return {
        "splits": splits,
        "result": result,
        "output_paths": output_paths,
    }
