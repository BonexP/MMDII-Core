"""Lifecycle checks for the repeated study. No GPU or real model fits required."""
from __future__ import annotations

from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import repeated_image_group_suite as suite


class RepeatedSuiteTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.release = self.root / "inputs"
        self.jobs = suite.plan(("tree", "deep"), (7, 17, 27))
        self.indices = {job[:2]: job[:2] for job in self.jobs}

    def test_paired_matrix_and_calibration(self):
        self.assertEqual(len(set(self.jobs)), 240)
        self.assertEqual(sum(job.nfold for job in self.jobs), 960)
        self.assertEqual(self.jobs[0].name, "k5-r01-seed-7-tree")
        for k in (3, 5):
            for repeat in range(1, 21):
                for seed in (7, 17, 27):
                    self.assertEqual([j.model for j in self.jobs if j[:3] == (k, repeat, seed)],
                                     ["tree", "deep"])
        self.assertIsNone(suite.eta({(5, "tree"): [1]}, self.jobs))
        timings = {(job.nfold, job.model): [i + 1] for i, job in enumerate(self.jobs[:4])}
        self.assertEqual(suite.eta(timings, self.jobs[4:]), 590)

    def test_no_cuda_fails_before_any_job(self):
        stub = SimpleNamespace(__version__="test", cuda=SimpleNamespace(is_available=lambda: False))
        with patch.object(suite, "import_module", return_value=stub), patch.object(suite, "launch") as launch:
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"), redirect_stdout(StringIO()):
                suite.worker(self.release, self.root, 9)
            launch.assert_not_called()
        status = json.loads((self.root / "status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertIn("CUDA unavailable", status["error"])

    def _run(self, launch, validate):
        study = (SimpleNamespace(validate_result=validate), self.indices, self.jobs[:6], {})
        with (patch.object(suite, "check_host", return_value={}), patch.object(suite, "git"),
              patch.object(suite, "prepare", return_value=study), patch.object(suite, "launch", launch),
              redirect_stdout(StringIO())):
            suite.git.return_value = "test"
            suite.worker(self.release, self.root, 9)

    def test_bad_smoke_aborts_before_formal_runs(self):
        calls = []

        def verify(index, path, repeat, seed, model, smoke=False):
            if smoke and index == (3, 1) and model == "deep":
                raise ValueError("smoke failed")

        def launch(job, release, path, smoke, lock):
            calls.append((job, smoke))

        with self.assertRaisesRegex(ValueError, "smoke failed"):
            self._run(launch, verify)
        self.assertEqual(calls, [(j, True) for j in self.jobs[:4]])
        self.assertEqual(json.loads((self.root / "status.json").read_text())["status"], "failed")

    def test_resume_preserves_valid_runs_and_quarantines_invalid_or_unmarked(self):
        calls = []
        for job, content in zip(self.jobs[:3], ["valid", "stale", "partial"]):
            path = self.root / job.name
            path.mkdir()
            (path / (".complete" if content != "partial" else "train.log")).write_text(content)

        def verify(index, path, repeat, seed, model, smoke=False):
            self.assertEqual(path.name, suite.Job(index[0], repeat, seed, model).name)
            if not smoke and (path / ".complete").read_text() != "valid":
                raise ValueError("digest mismatch")

        def launch(job, release, path, smoke, lock):
            calls.append((job, smoke))
            path.mkdir()
            if not smoke:
                (path / ".complete").write_text("valid")

        self._run(launch, verify)
        self.assertEqual(calls, [(j, True) for j in self.jobs[:4]] + [(j, False) for j in self.jobs[1:6]])
        old = next((self.root / ".quarantine").iterdir())
        self.assertEqual((old / self.jobs[1].name / ".complete").read_text(), "stale")
        self.assertEqual((old / self.jobs[2].name / "train.log").read_text(), "partial")
        status = json.loads((self.root / "status.json").read_text())
        self.assertEqual((status["status"], status["completed"]), ("complete", 6))
        calls.clear()
        self._run(launch, verify)
        self.assertEqual(calls, [])

    def test_read_only_modes_need_no_gpu_and_create_no_outputs(self):
        output = self.root / "results"
        args = ["--release-dir", str(self.release), "--output-dir", str(output)]
        study = (None, self.indices, self.jobs, {})
        with (patch.object(suite, "prepare", return_value=study), patch.object(suite, "check_host") as host,
              redirect_stdout(StringIO())):
            self.assertEqual(suite.main([*args, "--dry-run"]), 0)
            with self.assertRaisesRegex(ValueError, "240 of 240"):
                suite.main([*args, "--validate-only"])
            host.assert_not_called()
        self.assertFalse(output.exists())

    @unittest.skipUnless(os.name == "posix", "Linux training lock requires flock")
    def test_second_worker_is_rejected_before_writing_status(self):
        import fcntl

        args = ["--release-dir", str(self.release), "--output-dir", str(self.root)]
        with (self.root / ".suite.lock").open("a") as lock, redirect_stderr(StringIO()):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with self.assertRaises(SystemExit):
                suite.main(args)
        self.assertFalse((self.root / "status.json").exists())


if __name__ == "__main__":
    unittest.main()
