import unittest
from random import seed
from types import SimpleNamespace
from config.config import PPOConfig
from train import PPOTrainer
from train_config import build_training_ppo_config
from test_train_config_inheritance import _base_args


class TrainRandomStartTest(unittest.TestCase):
    def test_explicit_random_start_enters_effective_config(self):
        args = _base_args(random_train_start=True)
        self.assertTrue(build_training_ppo_config(args).random_train_start)

    def test_resume_preserves_random_start_without_explicit_override(self):
        checkpoint = PPOConfig()
        checkpoint.random_train_start = True
        args = _base_args(resume="unused.pt")
        self.assertTrue(build_training_ppo_config(args, checkpoint).random_train_start)

    def test_sample_train_start_frame_respects_window_range(self):
        trainer = PPOTrainer.__new__(PPOTrainer)
        trainer.ppo_config = SimpleNamespace(random_train_start=True)
        trainer.env = SimpleNamespace(sorted_frames=list(range(100)))

        seed(1)
        starts = [trainer._sample_train_start_frame(max_frames=20) for _ in range(20)]

        self.assertTrue(all(0 <= start <= 80 for start in starts))
        self.assertGreater(len(set(starts)), 1)


if __name__ == "__main__":
    unittest.main()
