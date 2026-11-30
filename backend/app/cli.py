"""Command line entry point: ``vi <command>``."""

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="vi", description="Visual intelligence platform")
    parser.add_subparsers(dest="command", required=True)
    parser.parse_args(argv)
    return 0
