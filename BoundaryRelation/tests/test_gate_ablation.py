import unittest
import numpy as np
import torch

from gate_ablation import KEYS, MASKS, auc, bootstrap, gate_states, pose_error


class GateTests(unittest.TestCase):
    def test_masks_and_original(self):
        state = dict(zip(KEYS, map(torch.tensor, [1.125, 0.625, -.375])))
        cases = gate_states(state, MASKS)
        s, o, r = state.values()
        expected = [(0, 0, 0), (s, 0, 0), (0, o, 0), (0, 0, r), (s, o, 0),
                    (s, 0, r), (0, o, r), (s, o, r), (s, o, -r)]
        for i, values in enumerate(expected):
            self.assertEqual(tuple(cases[f'G{i}'].values()), values)
        cases['G7'][KEYS[0]].zero_()
        self.assertEqual(state[KEYS[0]], torch.tensor(1.125))
        with self.assertRaises(ValueError):
            gate_states({}, MASKS)

    def test_auc_and_failure(self):
        self.assertEqual(pose_error(np.zeros((4, 4)), {}, 1., 42), np.inf)
        self.assertAlmostEqual(auc([1., 2., 7., np.inf], 5), .4)
        self.assertEqual(auc([np.inf, np.inf], 5), 0.)
        self.assertEqual(auc([0., 0.], 5), 1.)

    def test_paired_resampling(self):
        e = [0., 1., 9., np.inf]
        rows = bootstrap({'G0': e, 'G7': e, 'G4': [np.inf]*4}, 250, 1004)
        self.assertEqual(len(rows), 6)
        for row in rows[:3]:
            self.assertEqual((row['low95'], row['high95']), (0., 0.))
        self.assertGreater(rows[3]['delta'], 0)
