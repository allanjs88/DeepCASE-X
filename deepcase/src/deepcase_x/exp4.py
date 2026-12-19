"""EXP-4 processes all eligible events in consecutive review and evaluation windows."""

from .exp3 import main as run


def main(argv=None):
    run(argv, complete_review=True)


if __name__ == "__main__":
    main()
