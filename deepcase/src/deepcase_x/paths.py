"""Local defaults are relative to DEEPCASE_HOME or the working directory."""

import os
from pathlib import Path


def project_root():
    return Path(os.environ.get("DEEPCASE_HOME", ".")).resolve()


def default_cache():
    return project_root() / "data/processed/lanl/graph_cache/graphs.pt"
