"""Unit tests for MICCAI 2025 DRF, PGA, and ScoNetDRFFusion OpenGait models."""
import os
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OG = ROOT / "third_party" / "OpenGait" / "opengait"
if OG.exists() and str(OG) not in sys.path:
    sys.path.insert(0, str(OG))

from modeling import models  # noqa: E402
from synthgait.drf import DRF, PAVGuidedAttention, ScoNetDRFFusion  # noqa: E402
from synthgait.extensions import install  # noqa: E402


def _base_cfg(model_name: str, in_channel: int = 2):
    return {
        "model_cfg": {
            "model": model_name,
            "backbone_cfg": {
                "type": "ResNet9",
                "block": "BasicBlock",
                "in_channel": in_channel,
                "channels": [16, 32, 64, 128],
                "layers": [1, 1, 1, 1],
                "strides": [1, 2, 2, 1],
                "maxpool": False,
            },
            "SeparateFCs": {"in_channels": 128, "out_channels": 64, "parts_num": 16},
            "SeparateBNNecks": {"class_num": 3, "in_channels": 64, "parts_num": 16},
            "bin_num": [16],
            "pav_pair_num": 8,
            "pav_metric_num": 3,
        },
        "loss_cfg": [],
        "optimizer_cfg": {"solver": "SGD", "lr": 0.1},
        "scheduler_cfg": {"scheduler": "MultiStepLR", "milestones": [10], "gamma": 0.1},
        "trainer_cfg": {"enable_float16": False, "fix_BN": False},
        "evaluator_cfg": {"enable_float16": False},
    }


def _make_model(cls, cfg):
    # Bypass BaseModel.__init__ (which expects full OpenGait msg_mgr/dataloaders)
    m = cls.__new__(cls)
    torch.nn.Module.__init__(m)
    m.build_network(cfg["model_cfg"])
    return m


class DRFTests(unittest.TestCase):
    def test_extensions_register_models(self):
        install()
        self.assertIs(models.DRF, DRF)
        self.assertIs(models.ScoNetDRFFusion, ScoNetDRFFusion)

    def test_pga_shapes_and_bounds(self):
        pga = PAVGuidedAttention(channels=64, pair_num=8, metric_num=3)
        feat = torch.randn(4, 64, 16)
        pav = torch.rand(4, 8, 3)
        out, wc, ws = pga(feat, pav)
        self.assertEqual(out.shape, (4, 64, 16))
        self.assertEqual(wc.shape, (4, 64, 1))
        self.assertEqual(ws.shape, (4, 1, 16))
        self.assertTrue(bool((wc >= 0).all() and (wc <= 1).all()))
        self.assertTrue(bool((ws >= 0).all() and (ws <= 1).all()))

    def test_drf_train_and_packed_eval(self):
        m = _make_model(DRF, _base_cfg("DRF", in_channel=2))
        m.train()
        smaps = torch.rand(4, 6, 2, 64, 44)
        pav = torch.rand(4, 6, 8, 3)
        pids = torch.tensor([0, 0, 1, 1])
        labels = ["negative", "neutral", "positive", "negative"]
        out = m(([smaps, pav], pids, labels, None, None))
        logits = out["training_feat"]["softmax"]["logits"]
        self.assertEqual(logits.shape, (4, 3, 16))
        logits.sum().backward()

        # Packed inference (all_ordered: N=1, sum(T)=10 split into [4, 6])
        m.eval()
        with torch.no_grad():
            ps = torch.rand(1, 10, 2, 64, 44)
            pp = torch.rand(1, 10, 8, 3)
            seqL = [torch.tensor([4, 6])]
            out_ev = m(([ps, pp], torch.tensor([0, 1]), ["negative", "positive"], None, seqL))
            self.assertEqual(out_ev["inference_feat"]["embeddings"].shape, (2, 3, 16))

    def test_fusion_train_recompute_parity_and_eval(self):
        cfg = _base_cfg("ScoNetDRFFusion", in_channel=2)
        torch.manual_seed(0)
        m1 = _make_model(ScoNetDRFFusion, cfg)
        torch.manual_seed(0)
        m2 = _make_model(ScoNetDRFFusion, cfg)
        m2.load_state_dict(m1.state_dict())

        smaps = torch.rand(2, 5, 2, 64, 44)
        pav = torch.rand(2, 5, 8, 3)
        sils = torch.rand(2, 5, 64, 44)
        pids = torch.tensor([0, 1])
        labels = ["negative", "positive"]

        os.environ["GAIT_RECOMPUTE"] = "0"
        out1 = m1(([smaps, pav, sils], pids, labels, None, None))
        out1["training_feat"]["softmax"]["logits"].sum().backward()

        os.environ["GAIT_RECOMPUTE"] = "1"
        try:
            out2 = m2(([smaps, pav, sils], pids, labels, None, None))
            out2["training_feat"]["softmax"]["logits"].sum().backward()
        finally:
            os.environ["GAIT_RECOMPUTE"] = "0"

        self.assertTrue(torch.allclose(
            out1["training_feat"]["softmax"]["logits"],
            out2["training_feat"]["softmax"]["logits"],
            atol=1e-5,
        ))
        for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            if p1.grad is not None:
                self.assertTrue(torch.allclose(p1.grad, p2.grad, atol=1e-5), f"Grad mismatch on {n1}")
        for (n1, b1), (n2, b2) in zip(m1.named_buffers(), m2.named_buffers()):
            self.assertTrue(torch.allclose(b1.float(), b2.float(), atol=1e-5), f"Buffer mismatch on {n1}")

        # Packed inference check
        m1.eval()
        with torch.no_grad():
            out_ev = m1((
                [torch.rand(1, 9, 2, 64, 44), torch.rand(1, 9, 8, 3), torch.rand(1, 9, 64, 44)],
                torch.tensor([0, 1]),
                ["neutral", "positive"],
                None,
                [torch.tensor([4, 5])],
            ))
            self.assertEqual(out_ev["inference_feat"]["embeddings"].shape, (2, 3, 16))


if __name__ == "__main__":
    unittest.main()
