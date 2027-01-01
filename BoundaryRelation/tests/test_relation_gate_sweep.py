import unittest

import torch

from gate_ablation import KEYS, gate_states
from relation_gate_sweep import sweep_states, summarize, intervals


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.d5 = dict(zip(KEYS, map(torch.tensor, (1.3, .8, -.49371))))
        self.states = sweep_states(self.d5)

    def test_anchors_and_independent_exports(self):
        self.assertEqual(len(self.states), 13)
        for s, g in [('S4', 'G7'), ('S6', 'G4'), ('S8', 'G8')]:
            self.assertEqual(self.states[s], gate_states(self.d5, [g])[g])
        for state in self.states.values():
            for k in KEYS[:2]:
                self.assertEqual(state[k], self.d5[k])
        self.states['S0'][KEYS[0]].zero_()
        self.assertEqual(self.states['S1'][KEYS[0]], torch.tensor(1.3))
        self.assertEqual(self.d5[KEYS[0]], torch.tensor(1.3))

    def test_means_and_empty_gt(self):
        def record(n, loss):
            return dict(gt=n, nll=loss, matches=3, correct=n, pose_error_deg='')
        data = [record(1, 2.), record(3, 4.), record(0, '')]
        row = summarize('S4', self.d5, data)
        self.assertEqual(row['nll_pair'], 3.)
        self.assertEqual(row['nll_gt'], 3.5)
        self.assertEqual(row['labeled_pairs'], 2)
        self.assertEqual(summarize('S4', self.d5, data[-1:])['nll_pair'], '')
        self.assertNotIn('auc5', row)

    def test_paired_delta(self):
        def records(nll):
            return [dict(gt=1, nll=nll+i, pose_error_deg=e)
                    for i, e in enumerate([0., 2., float('inf')])]
        stats = intervals({'S4': records(1), 'S8': records(2)}, 150, 10)
        self.assertEqual(len(stats), 4)
        for row in stats:
            self.assertEqual(row['comparison'], 'S8-S4')
            for k in ('delta', 'low95', 'high95'):
                self.assertAlmostEqual(row[k], float(row['metric'] == 'nll_pair'))
