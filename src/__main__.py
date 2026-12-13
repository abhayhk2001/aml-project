"""Command entry point: ``python -m src <command>``, run from the project root.

Handlers are imported only when their command runs, so ``--help`` works
before the later modules exist.
"""

import argparse
import importlib
import sys

from src import ValidationError

# command -> (module, function); each handler takes the argparse namespace.
HANDLERS = {
    "check-public": ("src.data", "check_public"),
    "features": ("src.features", "run"),
    "train": ("src.train", "run"),
    "evaluate": ("src.evaluate", "run"),
}

VIEW_ANGLES = (35, 45, 55)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="KineSquat squat assessment pipeline.",
    )
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    check = commands.add_parser(
        "check-public",
        help="validate REHAB26 release files and write results/public/file_audit.json",
    )
    check.add_argument(
        "--view", type=int, choices=VIEW_ANGLES, required=True, metavar="DEG",
        help="pilot-approved camera angle in degrees (35, 45 or 55)",
    )
    check.add_argument(
        "--pose-source", choices=("released", "reextract"), required=True,
        help="use the released pose arrays or re-extract from video",
    )

    features = commands.add_parser("features", help="build per-rep features and QC for a split")
    features.add_argument("--split", choices=("pilot", "public", "final"), required=True)
    features.add_argument(
        "--lock-capture", action="store_true",
        help="write data/local/final/capture_lock.json (final split only)",
    )

    commands.add_parser("train", help="select and freeze models on public data")
    commands.add_parser("evaluate", help="score the final test set once")
    return parser


def load_handler(command):
    module_name, func_name = HANDLERS[command]
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            raise ValidationError(
                f"command '{command}' is not implemented yet: module {module_name} not found"
            ) from exc
        raise
    handler = getattr(module, func_name, None)
    if handler is None:
        raise ValidationError(f"module {module_name} has no function {func_name}()")
    return handler


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "lock_capture", False) and args.split != "final":
        parser.error("--lock-capture is valid only with --split final")

    try:
        handler = load_handler(args.command)
        status = handler(args)
    except ValidationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0 if status is None else int(status)


if __name__ == "__main__":
    sys.exit(main())
