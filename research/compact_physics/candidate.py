"""Validate the single Compact station path before making it a public default."""

from . import scope


def main():
    scope.select()
    from . import unified

    unified.main()


if __name__ == "__main__":
    main()
