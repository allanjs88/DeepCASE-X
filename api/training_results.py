"""Read Experiment 1 training artifacts without loading model weights."""
import json
from pathlib import Path

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Epoch(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    epoch: int = Field(ge=1)
    training_nll: float = Field(ge=0)
    validation_nll: float = Field(ge=0)


class Metrics(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    validation_precision: float = Field(ge=0, le=1)
    validation_recall: float = Field(ge=0, le=1)
    validation_f1: float = Field(ge=0, le=1)
    false_alert_rate: float = Field(ge=0, le=1)
    threshold: float
    tp: int = Field(ge=0)
    fp: int = Field(ge=0)
    fn: int = Field(ge=0)
    tn: int = Field(ge=0)
    best_epoch: int = Field(ge=1)
    history: list[Epoch] = Field(min_length=1)
    smoke_run: bool
    device: str
    batch_size: int = Field(ge=1)


def read_training_results(directory: Path):
    try:
        metrics = Metrics.model_validate_json((directory / 'metrics.json').read_text())
        if metrics.best_epoch not in [row.epoch for row in metrics.history]:
            raise ValueError('Selected epoch missing from history')
        job_path = directory / 'job-description.json'
        job = json.loads(job_path.read_text()) if job_path.exists() else {}
        if not isinstance(job, dict):
            raise ValueError('Invalid job description')
    except (OSError, ValueError, ValidationError):
        raise HTTPException(503, 'Training results are missing or invalid. Configure DEEPCASE_TRAINING_DIR.')
    # Never expose the full AWS description: it contains account/resource identifiers.
    return {
        'experiment': 'gnn-exp1',
        'experiment_name': 'EXP-1-GNN-Baseline',
        'run': job.get('TrainingJobName', directory.name),
        'source': 'EC2' if job.get('Source') == 'EC2' else ('SageMaker' if job else 'Local'),
        'status': job.get('TrainingJobStatus', 'Saved results'),
        'training_seconds': job.get('TrainingTimeInSeconds'),
        'billable_seconds': job.get('BillableTimeInSeconds'),
        'metrics': metrics.model_dump(),
        'plot_available': (directory / 'results.png').is_file(),
        'note': 'Development labels were used to select the alert threshold. These are threshold-tuning results, not independent test results. Nonmatches are not confirmed benign events.',
    }
