import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from lightglue.lightglue import LightGlue

from data.dataset import PairDataset, ground_truth
from loss import matching_loss
from models.layer.boundary import BoundarySampler, RelationBias
from models.matcher.relation_glue import RelationGlue
from utils.metric import e0


def view(n):
    def desc():
        return F.normalize(torch.randn(1, n, 16), dim=-1)
    return dict(point=desc(), descriptors=desc(), self_feat=desc(), other=desc(),
                valid=torch.ones(1, n, dtype=torch.bool), image_size=torch.tensor([[80., 60.]]),
                keypoints=torch.rand(1, n, 2)*50)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1004)
        torch.set_num_threads(1)

    def test_boundary_sides(self):
        z = torch.zeros(2, 3, 4)
        z[0, :, :2] = 1
        z[1, :, 2:] = 1
        p = torch.tensor([[14., 14.5], [25., 14.5], [19.5, 14.5], [0., 14.5]])
        sampler = BoundarySampler(radius=10, offset=5)
        out = sampler(z, p, [40, 30])
        self.assertEqual(out['valid'].tolist(), [True, True, False, False])
        torch.testing.assert_close(out['self_feat'][:2], torch.eye(2), atol=1e-6, rtol=0)
        torch.testing.assert_close(out['other'][:2], torch.eye(2).flip(0), atol=1e-6, rtol=0)
        self.assertFalse(sampler(torch.ones_like(z), p, [40, 30])['valid'].any())

    def test_bias_mask_and_transpose(self):
        a, b = view(5), view(8)
        b['valid'][0, 2] = False
        layer = RelationBias('D5', weighted=True)
        with torch.no_grad():
            layer.gates['relation'].fill_(1.)
        scores = layer(a, b)
        self.assertEqual(scores.shape, (1, 1, 5, 8))
        self.assertFalse(scores[..., 2].any())
        torch.testing.assert_close(scores, layer(b, a).transpose(-1, -2))
        self.assertTrue(scores.abs().max() > 0)

    def test_lightglue_parity_and_backward(self):
        lg = LightGlue(features=None, input_dim=16, descriptor_dim=16, num_heads=2,
                       n_layers=2, flash=False, depth_confidence=-1, width_confidence=-1).eval()
        a, b = view(5), view(8)
        model = RelationGlue(matcher=lg).eval()
        ref = lg(dict(image0=a, image1=b))
        out = model(a, b)
        torch.testing.assert_close(out['matches0'], ref['matches0'])
        torch.testing.assert_close(out['confidence'], ref['matching_scores0'], atol=1e-6, rtol=1e-5)
        loss = matching_loss(out['log_assignment'], torch.tensor([[[0, 2], [1, 3]]]))
        loss.backward()
        for gate in model.bias.parameters():
            self.assertTrue(torch.isfinite(gate.grad) and gate.grad.abs() > 0)
        self.assertTrue(all(p.grad is None for p in lg.parameters()))

    def test_controls_and_gt(self):
        a = {k: v[0] for k, v in view(6).items()}
        a['keypoints'] = torch.tensor([[10.*i, 8.] for i in range(6)])
        gt = ground_truth({'H': torch.eye(3).tolist()}, a, a, 3)
        self.assertEqual(len(gt), 6)
        with tempfile.TemporaryDirectory() as path:
            torch.save((a, a, gt), Path(path)/'0.pt')
            with self.assertRaises(ValueError):
                PairDataset(path, 'D7', 42)[0]
            x, _, _ = PairDataset(path, 'D6', 42)[0]
            torch.testing.assert_close(x['self_feat'], a['self_feat'])
            torch.testing.assert_close(x['other'].sort(0).values, a['other'].sort(0).values)
        batched = {k: v[None] for k, v in a.items()}
        result = e0([(batched, batched, gt[None])], 5)
        self.assertEqual(result['evaluated'], 6)
        self.assertEqual(result['relation']['ranking'], 1.)


if __name__ == '__main__':
    unittest.main()
