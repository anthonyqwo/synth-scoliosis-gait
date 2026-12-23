import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from research.pooling_report import CLASSES, report

TRUTH = [0] * 119 + [1] * 15 + [2] * 15


def save(folder, pred, order=None, ids=None):
    folder.mkdir(parents=True)
    cm = np.zeros((3, 3), int)
    np.add.at(cm, (TRUTH, pred), 1)
    (folder / "metrics.json").write_text(json.dumps({"confusion_matrix": cm.tolist()}), encoding="utf-8")
    with (folder / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "view", "truth", "prediction"])
        for i in order if order is not None else range(149):
            w.writerow([ids[i] if ids else f"{i:03d}", "0", CLASSES[TRUTH[i]], CLASSES[pred[i]]])


class PoolingReportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def test_rows_are_paired_by_id_and_no_id_is_exported(self):
        save(self.root / "a/eval_00010", [0] * 149)
        save(self.root / "a/eval_00010_clip30", TRUTH, order=range(148, -1, -1))
        metrics, paired = report(self.root, {"A": "a"}, 10, 30, [])
        self.assertEqual([m["macro_f1"] for m in metrics][1], 1.0)
        self.assertEqual(paired[0]["recall_positive_diff_pp"], 100.0)
        self.assertFalse({"id", "view"} & set(metrics[0]) | {"id", "view"} & set(paired[0]))

    def test_mismatched_files_are_rejected(self):
        save(self.root / "a/eval_00010", TRUTH)
        save(self.root / "a/eval_00010_clip30", TRUTH, ids=[f"x{i}" for i in range(149)])
        with self.assertRaisesRegex(ValueError, "same sequences"):
            report(self.root, {"A": "a"}, 10, 30, [])
        (self.root / "a/eval_00010/metrics.json").write_text(json.dumps({"confusion_matrix": []}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            report(self.root, {"A": "a"}, 10, 30, [])


if __name__ == "__main__":
    unittest.main()
