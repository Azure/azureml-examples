import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


NOTEBOOK = (
    Path(__file__).resolve().parents[3]
    / "tutorials"
    / "e2e-distributed-pytorch-image"
    / "e2e-object-classification-distributed-pytorch.ipynb"
)


class DistributedTrainingWaitTests(unittest.TestCase):
    def run_wait(self, statuses):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        cell = "".join(notebook["cells"][17]["source"])
        source = cell[cell.index("# Wait for this training job") :]
        states = iter(statuses)
        calls = []
        clock = [0]
        current = [None]

        def get(name):
            self.assertEqual(name, "submitted-training-job")
            calls.append(name)
            current[0] = next(states, current[0])
            return SimpleNamespace(status=current[0])

        def sleep(seconds):
            clock[0] += seconds

        namespace = {
            "ml_client": SimpleNamespace(jobs=SimpleNamespace(get=get)),
            "small_scale_run_id": "submitted-training-job",
            "returned_job": SimpleNamespace(studio_url="https://example.invalid/job"),
        }
        fake_time = SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep)
        with patch.dict(sys.modules, {"time": fake_time}):
            exec(compile(source, str(NOTEBOOK), "exec"), namespace)
        return calls, clock[0], notebook

    def test_metrics_are_read_only_after_submitted_job_completes(self):
        calls, elapsed, notebook = self.run_wait(["Queued", "Running", "Completed"])
        self.assertEqual(len(calls), 3)
        self.assertEqual(elapsed, 20)
        self.assertIn(
            "runs[columns].dropna()", "".join(notebook["cells"][23]["source"])
        )

    def test_failed_or_canceled_training_is_not_reported_as_success(self):
        for status in ("Failed", "Canceled", "Cancelled"):
            with self.subTest(status=status):
                with self.assertRaisesRegex(RuntimeError, status):
                    self.run_wait(["Running", status])

    def test_pending_training_has_a_bounded_wait(self):
        with self.assertRaisesRegex(TimeoutError, "3600 seconds"):
            self.run_wait(["Queued"])

    def test_immediate_completion_does_not_sleep(self):
        calls, elapsed, _ = self.run_wait(["Completed"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(elapsed, 0)


if __name__ == "__main__":
    unittest.main()
