import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from data.loss_targets import targets
from loss import matching_loss
from loss.geometry import (EXPERIMENTS, bias_loss, fundamental, geometry_loss,
                           objective, sampson_cost, unmatched_loss)


CFG = dict(gt_radius=3., negative_radius=5., depth_scale=1., depth_tolerance=.05,
           unmatched_weight=.5, geo_weight=.01, bias_weight=.001)
ROW = dict(K0=np.eye(3), K1=np.eye(3), R=np.eye(3), t=[1., 0., 0.])


class SupervisionTests(unittest.TestCase):
    def test_depth_matches_negative_and_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            depth = np.ones((20, 40))
            depth[2, 12] = 0
            np.save(root/'a.npy', depth)
            depth = np.ones((20, 40))
            depth[2, 21] = 5
            np.save(root/'b.npy', depth)
            a = dict(keypoints=torch.tensor([[2., 2.], [12., 2.], [20., 2.],
                                             [30., 2.], [6., 2.]]),
                     image_size=torch.tensor([40., 20.]))
            b = dict(keypoints=torch.tensor([[3., 2.]]), image_size=a['image_size'])
            row = dict(ROW, depth0='a.npy', depth1='b.npy')
            gt, m0, m1 = targets(a, b, None, row, root, CFG, True, True)
            self.assertEqual(gt.tolist(), [[0, 0]])
            # positive, missing, inconsistent, no detector nearby, ambiguity band
            self.assertEqual(m0.tolist(), [False, False, False, True, False])
            self.assertFalse(m1.any())

    def test_cached_positives_excluded(self):
        a = dict(keypoints=torch.zeros(3, 2))
        gt = torch.tensor([[1, 2]])
        row = dict(unmatched0=[0, 1], unmatched1=[2])
        _, x, y = targets(a, a, gt, row, None, CFG, True, False)
        self.assertEqual(x.tolist(), [True, False, False])
        self.assertFalse(y.any())
        with self.assertRaises(ValueError):
            targets(a, a, gt, {}, None, CFG, True, False)

    def test_geo_gradient(self):
        p = torch.tensor([[3., 4.]])
        q = torch.tensor([[8., 4.], [8., 10.]])
        cost, mask = sampson_cost(p, q, fundamental(ROW), 3.)
        torch.testing.assert_close(cost, torch.tensor([[0., 2/3]]))
        scores = torch.zeros(1, 2, 3, requires_grad=True)
        geometry_loss(scores, (cost, mask)).backward()
        self.assertLess(scores.grad[0, 0, 0], 0)
        self.assertGreater(scores.grad[0, 0, 1], 0)
        self.assertFalse(scores.grad[0, -1].any())
        self.assertFalse(scores.grad[0, :, -1].any())

    def test_unmatched_indices(self):
        scores = torch.randn(1, 4, 3, requires_grad=True)
        x, y = torch.tensor([False, True, False]), torch.tensor([False, True])
        unmatched_loss(scores, x, y).backward()
        self.assertEqual(scores.grad[0, 1, -1], -.5)
        self.assertEqual(scores.grad[0, -1, 1], -.5)
        self.assertEqual(scores.grad.count_nonzero(), 2)
        self.assertEqual(unmatched_loss(scores, x & False, y & False), 0)

    def test_matrix(self):
        scores = -torch.ones(1, 3, 3)
        gt = torch.tensor([[[0, 0]]])
        masks = (torch.tensor([False, True]),)*2
        geometry = torch.full((2, 2), .5), torch.ones(2, 2, dtype=torch.bool)
        bias = torch.tensor([[[[1., -1.], [-1., 1.]]]])
        self.assertEqual(bias_loss(bias + 5.), bias_loss(bias))
        self.assertEqual(objective('L0', scores, gt, CFG)[0], matching_loss(scores, gt))
        expected = [1., 1.5, 1.005, 1.505, 1.506]
        for name, value in zip(EXPERIMENTS, expected):
            total, _ = objective(name, scores, gt, CFG, masks, geometry, bias)
            self.assertAlmostEqual(total.item(), value, places=5)

    def test_paired_references_and_sign(self):
        from loss_experiment import paired_intervals
        rows = {g: [dict(pose_error_deg=float(i))]*4 for i, g in enumerate(EXPERIMENTS)}
        ci = paired_intervals(rows, 25, 42)
        self.assertEqual(len(ci), 21)
        self.assertEqual(ci[-1]['comparison'], 'L4-L3')
        self.assertLess(ci[-1]['delta'], 0)
        self.assertAlmostEqual(ci[-1]['delta'], ci[-1]['high95'])
