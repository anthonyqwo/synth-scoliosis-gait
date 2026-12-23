"""CPU tests for clip-averaged evaluation and the synthetic source check."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from research import drf_runner
from research.test_drf import _base_cfg, _make_model
from synthgait.clips import clip_index, install
from synthgait.drf import DRF, ScoNetDRFFusion


class ClipTests(unittest.TestCase):
    def test_index_uses_every_frame_once(self):
        for lengths in ([300], [10], [44, 45, 299], [30, 720]):
            order, sizes, owner = clip_index(lengths, 30)
            self.assertEqual(sorted(order), list(range(sum(lengths))))
            self.assertEqual(sum(sizes), sum(lengths))
            self.assertEqual(sorted(set(owner)), list(range(len(lengths))))
            self.assertLessEqual(max(sizes), 45)

    def test_matches_separate_clips_and_leaves_short_and_training_alone(self):
        torch.manual_seed(0)
        for base, inputs in ((DRF, 2), (ScoNetDRFFusion, 3)):
            class Clipped(base):
                pass
            install(Clipped, 3)
            plain = _make_model(base, _base_cfg(base.__name__)).eval()
            clipped = _make_model(Clipped, _base_cfg(base.__name__)).eval()
            clipped.load_state_dict(plain.state_dict())
            data = [torch.rand(1, 8, 2, 64, 44), torch.rand(1, 1, 8, 3).repeat(1, 8, 1, 1),
                    torch.rand(1, 8, 64, 44)][:inputs]

            def run(model, parts, lengths):
                n = len(lengths)
                with torch.no_grad():
                    return model((parts, torch.arange(n), ["negative"] * n, None,
                                  torch.tensor([lengths])))["inference_feat"]["embeddings"]

            # Sequence of 6 frames gives clips 0,2,4 and 1,3,5. The next has 2 frames.
            got = run(clipped, data, [6, 2])
            clips = [run(plain, [x[:, ix] for x in data], [len(ix)]) for ix in ([0, 2, 4], [1, 3, 5], [6, 7])]
            want = torch.cat([(clips[0] + clips[1]) / 2, clips[2]])
            self.assertTrue(torch.allclose(got, want, atol=1e-5))

            clipped.train()
            pair = [x.repeat(2, *[1] * (x.ndim - 1)) for x in data]
            out = clipped((pair, torch.arange(2), ["negative", "positive"], None, None))
            self.assertEqual(out["inference_feat"]["embeddings"].shape[0], 2)


class SourceCheckTests(unittest.TestCase):
    def check(self, source):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            split = dict(TRAIN_SET=["a", "S_1"], TEST_SET=[f"t{i}" for i in range(749)])
            (tmp / "split.json").write_text(json.dumps(split))
            (tmp / "P.yaml").write_text(yaml.safe_dump(
                dict(data_cfg=dict(dataset_partition=str(tmp / "split.json")))))
            if source:
                (tmp / "S_1.json").write_text(json.dumps(dict(source_negative=source)))
            with mock.patch.object(drf_runner, "HYB02_DIR", tmp):
                return drf_runner.verify_split_integrity(tmp / "P.yaml", False)

    def test_missing_or_leaking_source_fails(self):
        self.assertEqual(self.check("a")[1:], (2, 749, 1))
        with self.assertRaises(FileNotFoundError):
            self.check(None)
        with self.assertRaises(AssertionError):
            self.check("t0")

    def test_directory_matches_prepare_on_case_sensitive_systems(self):
        from research import drf_prep
        self.assertEqual(drf_runner.HYB02_DIR, drf_runner.ROOT / drf_prep.HYB02_DIR)


if __name__ == "__main__":
    unittest.main()
