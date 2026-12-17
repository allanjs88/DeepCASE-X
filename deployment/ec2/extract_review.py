"""Extract display files only from a SageMaker archive; never deserialize weights."""
import argparse
import json
import shutil
import tarfile
from pathlib import Path


def extract(archive, description, output):
    job = json.loads(Path(description).read_text())
    if job.get('TrainingJobStatus') != 'Completed':
        raise ValueError('Training job must be Completed')
    selected = {}
    with tarfile.open(archive, 'r:gz') as bundle:
        for member in bundle:
            name = member.name.removeprefix('./')
            if name not in {'metrics.json', 'results.png'}:
                continue
            if name in selected or not member.isfile() or member.size > 20 * 1024 * 1024:
                raise ValueError('Invalid or oversized display artifact')
            selected[name] = member
        if set(selected) != {'metrics.json', 'results.png'}:
            raise ValueError('Missing required display artifacts')
        metrics = json.load(bundle.extractfile(selected['metrics.json']))
        if metrics.get('smoke_run') is not False:
            raise ValueError('A full training run is required')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        for name, member in selected.items():
            with bundle.extractfile(member) as src, (output / name).open('xb') as dst:
                shutil.copyfileobj(src, dst)
            (output / name).chmod(0o644)
    safe = {k: job[k] for k in ('Source', 'TrainingJobName', 'TrainingJobStatus',
            'TrainingTimeInSeconds', 'BillableTimeInSeconds') if k in job}
    with (output / 'job-description.json').open('x') as stream:
        json.dump(safe, stream, indent=2)
    (output / 'job-description.json').chmod(0o644)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', required=True)
    p.add_argument('--description', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    extract(args.archive, args.description, args.output)
