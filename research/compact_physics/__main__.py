"""Run one registered paper station on the shared Compact path, with whole-site fallback."""

from . import scope


def main():
    scope.select()
    from . import unified

    unified.main()


if __name__ == "__main__":
    main()
