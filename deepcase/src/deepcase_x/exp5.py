"""Fit and evaluate every eligible raw authentication in a fixed time window."""

from .exp3 import main as run


def main(argv=None):
    run(argv, full_window=True)


if __name__ == "__main__":
    main()
