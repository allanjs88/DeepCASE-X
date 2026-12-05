# Validated dependency constraints

`constraints-python312-cpu.txt` records versions installed and tested for this
migration on Linux with Python 3.12 and CPU PyTorch. It is a pip constraints file,
not a hash-locked or cross-platform lockfile. The component `pyproject.toml` files
remain the dependency declarations; applying constraints does not install the
other component's dependencies.

Install CPU PyTorch from its CPU index first, then install the desired component
with `-c requirements/constraints-python312-cpu.txt`. Container definitions use the
same constraints. Revalidate and refresh them intentionally when upgrading.
