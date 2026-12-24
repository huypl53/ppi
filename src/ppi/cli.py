import argparse
from importlib.metadata import version


def main() -> None:
    parser = argparse.ArgumentParser(
        description="A small coding agent for the terminal."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('py-pi-agent')}"
    )
    parser.parse_args()
    parser.print_help()
