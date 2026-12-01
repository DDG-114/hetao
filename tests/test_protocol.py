from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import gzip
import time
import unittest

import numpy as np
import torch

from pv_sweep.data import DeviceData, window_index
from pv_sweep.plan import Trial, make_plan
from pv_sweep.training import Stop, fit_trial, indices, make_batch, replay, score


def fixture():
    n = 44 * 96
    shape = (2, n)
    slots = np.tile(np.arange(n) % 96, (2, 1))
    times = np.tile(27_000_000 + np.arange(n) * 15, (2, 1))
    x = np.zeros((*shape, 7), np.float32)
    x[..., 0] = np.maximum(0, np.sin((slots - 24) * np.pi / 48)) * .75
    return {"target": x[..., 0].copy(), "values": x,
            "valid": np.ones(shape, dtype=bool), "calendar": np.zeros((*shape, 4), np.float32),
            "climate": np.stack((x[..., 0] * .8, x[..., 0]), -1), "months": (slots * 0).astype("int16"),
            "slots": slots, "times": times, "limits": np.asarray([(2400, 3000, n)] * 2),
            "site_ids": np.array([1, 8]), "caps": np.array([50, 30]), "month_keys": np.array(["2020-01"])}


class ProtocolTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_d1_at_midnight_full_labels_inside_partition(self):
        arr = fixture()
        test = window_index(arr, "d1", "test", 96, 4, lag=32)
        s, starts = test.T
        self.assertTrue(np.all(arr["slots"][s, starts] == 0))
        self.assertTrue(np.all(starts >= arr["limits"][s, 1]))
        self.assertTrue(np.all(starts + 288 <= arr["limits"][s, 2]))
        arr["valid"][test[0, 0], test[0, 1]] = False
        dropped = window_index(arr, "d1", "test", 96, 4, lag=32)
        self.assertFalse(np.any(np.all(dropped == test[0], axis=1)))

    def test_future_measurements_cannot_change_inputs(self):
        for task, lag in (("4h", 0), ("d1", 32)):
            arr = fixture()
            spec = Trial(task, "dense", history=96, issue_lag=lag)
            windows = torch.tensor([[0, 3072]])
            cpu = torch.device("cpu")
            old = make_batch(DeviceData(arr, cpu), windows, spec)
            arr["values"][0, 3072-lag:] = 5
            arr["target"][0, 3072-lag:] = 1
            new = make_batch(DeviceData(arr, cpu), windows, spec)
            torch.testing.assert_close(old.past, new.past)
            torch.testing.assert_close(old.future, new.future)
            torch.testing.assert_close(old.baseline, new.baseline)
            self.assertFalse(torch.equal(old.target, new.target))

    def test_last_four_points_are_the_only_4h_scoring_targets(self):
        arr = fixture()
        arr["target"].fill(0)
        arr["target"][0, 3072:3084] = 1
        arr["target"][0, 3084:3088] = .125
        cpu = torch.device("cpu")
        spec = Trial("4h", "dense", history=96, residual="direct")
        metrics = score(None, DeviceData(arr, cpu), torch.tensor([[0, 3072]]), arr, spec, 8)
        self.assertEqual(metrics["rmse_accuracy"], 87.5)
        self.assertEqual(metrics["site_months"][0]["count"], 4)

    def test_resume_and_full_forecast_export(self):
        arr = fixture()
        cpu = torch.device("cpu")
        data = DeviceData(arr, cpu)
        spec = Trial("d1", "decomp", history=96, width=16, depth=1, max_batch=8, epochs=1)
        with TemporaryDirectory() as root:
            path = Path(root)
            interrupted = fit_trial(arr, data, spec, path, Stop(0), sample_limit=8)
            self.assertEqual(interrupted["status"], "interrupted")
            self.assertTrue((path / "resume.pt").is_file())
            finished = fit_trial(arr, data, spec, path, Stop(time.time() + 60), sample_limit=8)
            self.assertEqual(finished["status"], "complete")
            self.assertFalse((path / "resume.pt").is_file())
            export = path / "d1.csv.gz"
            r = replay(arr, data, spec, path / "best.pt", sample_limit=1, forecast_path=export)
            self.assertEqual(r["windows"], 1)
            with gzip.open(export, "rt") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 288)
            self.assertEqual(sum(row["in_scoring_window"] == "1" for row in rows), 96)

    def test_overnight_has_12_distinct_first_jobs_and_unique_plan(self):
        spec = make_plan("h100")
        self.assertEqual(len(spec), 9050)
        self.assertEqual(len({x.key for x in spec}), len(spec))
        self.assertEqual(len({(x.task, x.family) for x in spec[:12]}), 12)


if __name__ == "__main__":
    unittest.main()
