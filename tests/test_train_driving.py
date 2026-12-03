import tempfile
import unittest
from pathlib import Path

import numpy as np

from mytorch.modules import Linear
from mytorch.tensor import Tensor
from mytorch.optim import Adam
from mytorch.loss import MSELoss
from train_driving import (RegressionMetrics, evaluation, save_checkpoint,
                           load_checkpoint, verify_reload, parse_args)


class TrainingTests(unittest.TestCase):
    def test_metrics_weight_by_samples_and_handle_no_turns(self):
        metric = RegressionMetrics()
        metric.update(np.array([[1.0], [2.0]]), np.array([[0.0], [1.0]]))
        metric.update(np.array([[4.0]]), np.array([[2.0]]))
        result = metric.result()
        self.assertEqual(result['samples'], 3)
        self.assertAlmostEqual(result['mse'], 2.0)
        self.assertAlmostEqual(result['mae'], 4 / 3)
        self.assertAlmostEqual(result['zero_mse'], 5 / 3)
        self.assertAlmostEqual(result['turn_mae'], 1.5)
        no_turns = RegressionMetrics()
        no_turns.update(np.zeros((1, 1)), np.zeros((1, 1)))
        self.assertIsNone(no_turns.result()['turn_mae'])
        with self.assertRaises(ValueError):
            metric.update(np.zeros((2, 1)), np.zeros(2))
        with self.assertRaises(FloatingPointError):
            metric.update(np.array([[np.nan]]), np.zeros((1, 1)))

    def test_eval_restores_mode_and_grad_flags_even_on_exception(self):
        model = Linear(2, 1)
        parameters = list(model.parameters())
        with self.assertRaises(RuntimeError):
            with evaluation(model):
                self.assertFalse(model.training)
                self.assertTrue(all(not p.requires_grad for p in parameters))
                raise RuntimeError('test')
        self.assertTrue(model.training)
        self.assertTrue(all(p.requires_grad for p in parameters))

    def test_adam_resume_matches_uninterrupted_next_update(self):
        np.random.seed(4)
        original, restored = Linear(2, 1), Linear(2, 1)
        first_opt, second_opt = Adam(original.parameters(), lr=1e-4), Adam(restored.parameters(), lr=0.5)
        x = Tensor(np.array([[1, 2], [-3, 4]], dtype=np.float32))
        y = Tensor(np.array([[0.2], [-0.1]], dtype=np.float32))

        def step(model, opt):
            opt.zero_grad()
            MSELoss()(model(x), y).backward()
            opt.step()

        step(original, first_opt)
        root = Path(__file__).absolute().parents[1] / 'tmp'
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(root)) as directory:
            path = Path(directory) / 'last.npz'
            save_checkpoint(path, original, first_opt, {'epoch': 1})
            self.assertEqual(load_checkpoint(path, restored, second_opt)['epoch'], 1)
            self.assertEqual(second_opt.param_groups[0]['lr'], 1e-4)
            self.assertEqual(verify_reload(path, original, x), 0.0)
            step(original, first_opt)
            step(restored, second_opt)
            for (_, a), (_, b) in zip(original.named_parameters(), restored.named_parameters()):
                np.testing.assert_array_equal(a.data, b.data)
                self.assertEqual(first_opt.state[a]['step'], second_opt.state[b]['step'])
                for key in ('v', 'sum'):
                    np.testing.assert_array_equal(first_opt.state[a][key].data,
                                                  second_opt.state[b][key].data)

    def test_argument_validation(self):
        for arguments in (['--lr', 'nan'], ['--batch-size', '0'],
                          ['--device', 'cpu', '--backend', 'cuda'], ['--max-train-steps', '-1']):
            with self.assertRaises(SystemExit):
                parse_args(arguments)


if __name__ == '__main__':
    unittest.main()
