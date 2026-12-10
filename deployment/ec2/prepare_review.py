"""Stage only display artifacts for a single Experiment 1 run; no AWS calls."""
import argparse
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.run / 'metrics.json').read_text())
    if metrics.get('smoke_run') is not False:
        parser.error('Select a full training run, not a smoke test')
    job = json.loads((args.run / 'job-description.json').read_text())
    if job.get('TrainingJobStatus') != 'Completed':
        parser.error('Select a completed SageMaker run')
    # Stage first in a temporary sibling and rename only on success.
    import tempfile
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        work = Path(temp) / args.run.name
        work.mkdir()
        for name in ('metrics.json', 'results.png', 'results.md', 'results.svg'):
            shutil.copyfile(args.run / name, work / name)
        safe_job = {key: job[key] for key in (
            'TrainingJobName', 'TrainingJobStatus', 'TrainingTimeInSeconds', 'BillableTimeInSeconds'
        ) if key in job}
        (work / 'job-description.json').write_text(json.dumps(safe_job, indent=2)+'\n')
        work.rename(args.output)
    print(f'Review artifacts staged at {args.output}; no weights or AWS credentials copied.')


if __name__ == '__main__':
    main()
