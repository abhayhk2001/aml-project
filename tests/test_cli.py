"""CLI contract tests. They need no videos, data directory or network."""

import contextlib
import io
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from src import ValidationError
from src import __main__ as cli

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ("check-public", "features", "train", "evaluate")


def run_main(argv):
    """Call cli.main, returning (exit status, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            status = cli.main(argv)
        except SystemExit as exc:
            status = exc.code
    return status, out.getvalue(), err.getvalue()


def fake_module(name, func_name, func):
    module = types.ModuleType(name)
    setattr(module, func_name, func)
    return mock.patch.dict(sys.modules, {name: module})


class HelpTests(unittest.TestCase):
    def test_top_level_help_lists_all_commands(self):
        proc = subprocess.run(
            [sys.executable, "-m", "src", "--help"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for command in COMMANDS:
            self.assertIn(command, proc.stdout)

    def test_each_command_help_exits_zero(self):
        for command in COMMANDS:
            with self.subTest(command=command):
                status, out, _ = run_main([command, "--help"])
                self.assertEqual(status, 0)
                self.assertIn("usage:", out)


class ArgumentTests(unittest.TestCase):
    def test_no_command_is_a_usage_error(self):
        status, _, err = run_main([])
        self.assertNotEqual(status, 0)
        self.assertIn("usage:", err)

    def test_lock_capture_rejected_outside_final(self):
        for split in ("pilot", "public"):
            with self.subTest(split=split):
                status, _, err = run_main(["features", "--split", split, "--lock-capture"])
                self.assertNotEqual(status, 0)
                self.assertIn("valid only with --split final", err)

    def test_lock_capture_accepted_for_final(self):
        seen = {}
        with fake_module("src.features", "run", lambda args: seen.update(vars(args))):
            status, _, _ = run_main(["features", "--split", "final", "--lock-capture"])
        self.assertEqual(status, 0)
        self.assertTrue(seen["lock_capture"])
        self.assertEqual(seen["split"], "final")

    def test_unknown_pose_source(self):
        status, _, err = run_main(["check-public", "--view", "45", "--pose-source", "other"])
        self.assertNotEqual(status, 0)
        self.assertIn("--pose-source", err)

    def test_unsupported_view(self):
        status, _, _ = run_main(["check-public", "--view", "90", "--pose-source", "released"])
        self.assertNotEqual(status, 0)

    def test_unknown_split(self):
        status, _, _ = run_main(["features", "--split", "test"])
        self.assertNotEqual(status, 0)


class DispatchTests(unittest.TestCase):
    def test_handler_receives_namespace(self):
        seen = {}
        with fake_module("src.data", "check_public", lambda args: seen.update(vars(args))):
            status, _, _ = run_main(["check-public", "--view", "45", "--pose-source", "released"])
        self.assertEqual(status, 0)
        self.assertEqual(seen["view"], 45)
        self.assertEqual(seen["pose_source"], "released")

    def test_missing_module_names_it(self):
        missing = "src._kinesquat_missing_module"
        with mock.patch.dict(cli.HANDLERS, {"train": (missing, "run")}):
            status, _, err = run_main(["train"])
        self.assertNotEqual(status, 0)
        self.assertIn(missing, err)

    def test_missing_function_names_it(self):
        with fake_module("src.evaluate", "other", lambda args: None):
            status, _, err = run_main(["evaluate"])
        self.assertNotEqual(status, 0)
        self.assertIn("run()", err)

    def test_validation_error_reports_path_and_exits_nonzero(self):
        def fail(args):
            raise ValidationError("data/local/final/reps.csv: rep P03/17 has end before start")

        with fake_module("src.train", "run", fail):
            status, _, err = run_main(["train"])
        self.assertEqual(status, 1)
        self.assertIn("data/local/final/reps.csv", err)
        self.assertIn("P03/17", err)

    def test_handler_status_is_returned(self):
        with fake_module("src.evaluate", "run", lambda args: 3):
            status, _, _ = run_main(["evaluate"])
        self.assertEqual(status, 3)


if __name__ == "__main__":
    unittest.main()
