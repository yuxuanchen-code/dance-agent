"""Command-line entry point for Dance Agent."""

if __package__:
    from .pipeline import main
else:
    from pipeline import main


if __name__ == "__main__":
    raise SystemExit(main())
