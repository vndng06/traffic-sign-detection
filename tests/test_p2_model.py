import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["YOLO_OFFLINE"] = "true"
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

from build_v2_dataset import sha
from p2_model import GatedP2, build_model, shared_hash

WEIGHTS = Path("ckpt/pretrained/yolo26n.pt")
COCO_SHA = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


class P2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        if sha(WEIGHTS.read_bytes()) != COCO_SHA:
            raise ValueError("Unexpected COCO weights")
        cls.source = YOLO(str(WEIGHTS)).model
        with torch.random.fork_rng(devices=[]):
            for variant in "PG":
                torch.manual_seed(42)
                net = build_model(variant, cls.source).eval()
                net.end2end = True
                setattr(cls, variant, net)

    def test_transfer_by_stride(self):
        self.assertEqual(self.P.stride.tolist(), [4, 8, 16, 32])
        self.assertEqual(self.P.model[-1].f, [25, 16, 19, 22])
        self.assertEqual(shared_hash(self.P), shared_hash(self.G))
        p, g = self.P.state_dict(), self.G.state_dict()
        self.assertEqual(set(g)-set(p), {"model.24.gate.weight", "model.24.gate.bias"})
        for key, value in p.items():
            self.assertTrue(torch.equal(value, g[key]), key)
        copied = 0
        for key, src in self.source.state_dict().items():
            dst = key
            if key.startswith("model.23."):
                _, _, branch, level, suffix = key.split(".", 4)
                dst = f"model.26.{branch}.{int(level)+1}.{suffix}"
                if branch.endswith("cv3") and suffix in ("2.weight", "2.bias"):
                    self.assertEqual(p[dst].shape[0], 82)
                    continue
            self.assertTrue(torch.equal(src, p[dst]), dst)
            copied += 1
        self.assertEqual(copied, 696)

    def test_p3_transfer_only_changes_six_independent_kernels(self):
        nets = {}
        for variant in "PG":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                net = build_model(variant, self.source, p3_transfer=True).eval()
            nets[variant] = net
            expected = {f"model.26.{prefix}{suffix}" for prefix in ("", "one2one_")
                        for suffix in ("cv2.0.1.conv.weight", "cv3.0.1.0.conv.weight", "cv3.0.1.1.conv.weight")}
            state = net.state_dict()
            changed = {k for k,v in getattr(self, variant).state_dict().items() if not torch.equal(v, state[k])}
            self.assertEqual(changed, expected)
            self.assertEqual(sum(state[k].numel() for k in changed), 18848)
            for name in changed:
                donor = name.replace(".0.", ".1.", 1)
                self.assertTrue(torch.equal(state[name], state[donor]))
                self.assertNotEqual(state[name].data_ptr(), state[donor].data_ptr())
            self.assertEqual(net.transfer_report["loaded_parameters"], 2552248)
            self.assertEqual(set(net.transfer_report["p3_copies"].values()), expected)
            self.assertFalse(changed & net.transfer_report["initialized"].keys())
        self.assertEqual(shared_hash(nets["P"]), shared_hash(nets["G"]))
        with torch.no_grad():
            x = torch.rand(1, 3, 640, 640, generator=torch.Generator().manual_seed(42))
            a, b = (net(x)[0] for net in nets.values())
            self.assertTrue(torch.isfinite(a).all() and torch.equal(a, b))
        g = nets["G"].train()
        g.args = get_cfg()
        loss, _ = g(dict(img=x[:, :, :192, :192], batch_idx=torch.tensor([0]),
                         cls=torch.tensor([[2.]]), bboxes=torch.tensor([[.45, .5, .06, .06]])))
        loss.sum().backward()
        grad = g.model[24].gate.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.count_nonzero())

    @torch.no_grad()
    def test_neutral_gate_and_raw_outputs(self):
        gen = torch.Generator().manual_seed(42)
        for h, w in ((640, 640), (544, 960)):
            x = torch.rand(1, 3, h, w, generator=gen)
            a, raw_p = self.P(x)
            b, raw_g = self.G(x)
            self.assertEqual(a.shape, (1, 300, 6))
            self.assertTrue(torch.isfinite(a).all())
            torch.testing.assert_close(a, b, rtol=0, atol=0)
            shapes = [(h//s, w//s) for s in (4, 8, 16, 32)]
            for branch in ("one2many", "one2one"):
                pred = raw_p[branch]
                self.assertEqual([tuple(f.shape[-2:]) for f in pred["feats"]], shapes)
                for name, width in (("boxes", 4), ("scores", 82)):
                    self.assertEqual(pred[name].shape, (1, width, sum(i*j for i, j in shapes)))
                    torch.testing.assert_close(pred[name], raw_g[branch][name], rtol=0, atol=0)

    def test_gate_and_detection_loss(self):
        net = deepcopy(self.G).train()
        block = net.model[24]
        self.assertIsInstance(block, GatedP2)
        gate = block.gate
        self.assertEqual((gate.out_channels, gate.kernel_size), (1, (1, 1)))
        self.assertTrue(all(not torch.count_nonzero(p) for p in gate.parameters()))
        net.args = get_cfg()
        image = torch.rand(1, 3, 192, 192, generator=torch.Generator().manual_seed(42))
        batch = dict(img=image, batch_idx=torch.tensor([0]), cls=torch.tensor([[2.]]),
                     bboxes=torch.tensor([[.45, .5, .06, .06]]))
        loss, _ = net(batch)
        self.assertTrue(torch.isfinite(loss).all())
        loss.sum().backward()
        for param in gate.parameters():
            self.assertTrue(torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0)
        with torch.no_grad():
            gate.weight.zero_()
            gate.weight[0, 0] = 1
            u = torch.ones(1, gate.in_channels, 4, 4)
            u[:, :, 2:] = -1
            x = torch.full_like(u, 2.)
            torch.testing.assert_close(block([u, x]), torch.cat((u, x * (2*u[:, :1].sigmoid())), 1))

    @torch.no_grad()
    def test_checkpoint_roundtrip(self):
        image = torch.zeros(1, 3, 128, 128)
        with TemporaryDirectory() as tmp:
            for variant, net in (("P", self.P), ("G", self.G)):
                path = Path(tmp) / (variant + ".pt")
                torch.save({"model": net}, path)
                restored = YOLO(str(path)).model.eval()
                restored.end2end = True
                self.assertEqual(shared_hash(restored), shared_hash(net))
                self.assertEqual(isinstance(restored.model[24], GatedP2), variant == "G")
                torch.testing.assert_close(net(image)[0], restored(image)[0], rtol=0, atol=0)
