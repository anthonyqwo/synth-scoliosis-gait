"""Unit tests for the E5-112 common-sequence comparison."""
import unittest

from .common_compare import confusion, contrast, summarise, verdict


def row(i, truth, prediction):
    return dict(id=i, truth=truth, prediction=prediction)


class CommonCompareTests(unittest.TestCase):
    def test_confusion_filters_and_rejects_bad_rows(self):
        rows = [row("a", "positive", "negative"), row("b", "neutral", "neutral"), row("c", "negative", "negative")]
        self.assertEqual(confusion(rows, {"a", "b"}), [[0, 0, 0], [0, 1, 0], [1, 0, 0]])
        with self.assertRaises(ValueError):
            confusion(rows, {"a", "missing"})
        with self.assertRaises(ValueError):
            confusion(rows + rows[:1])
        with self.assertRaises(ValueError):
            confusion([row("a", "positive", "other")])

    def test_summarise(self):
        s = summarise([[8, 0, 2], [0, 1, 0], [1, 0, 4]])
        self.assertAlmostEqual(s["accuracy"], 13 / 16)
        self.assertAlmostEqual(s["recall_positive"], 0.8)
        self.assertAlmostEqual(s["precision_positive"], 4 / 6)

    def test_interval_needs_three_seeds(self):
        self.assertIsNone(contrast([1.0, 2.0]))
        m, lo, hi = contrast([1.0, 2.0, 3.0])
        self.assertAlmostEqual(m, 2.0)
        self.assertAlmostEqual(hi - m, 4.302653 / 3 ** 0.5)
        self.assertAlmostEqual(m - lo, hi - m)

    def test_verdict_rule(self):
        near, worse, wide = (0, -4, 4), (-9, -12, -6), (0, -8, 8)
        self.assertEqual(verdict([near, near]), "close")
        self.assertEqual(verdict([near, worse]), "real_better")
        self.assertEqual(verdict([near, wide]), "undetermined")
        self.assertEqual(verdict([near, None]), "pending")


if __name__ == "__main__":
    unittest.main()