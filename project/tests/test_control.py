"""Проверки контроля без модели, GPU и реального движения робота."""
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import Mock, patch

from evolve.random_control import Uniform, freeze, report, stage
from evolve.series import REPEATS, TASKS, TEST
from evolve.spec import read_json, load_task, encode
from verify_series import verify


class RandomControlTest(unittest.TestCase):
    def test_choice_is_seeded_and_restricted_to_menu(self):
        for choices in [["hook_y"], ["hook_x", "hook_z", "pull_y"]]:
            for seed in REPEATS:
                result = Uniform().generate("", seed, format_spec={"enum": choices})
                self.assertEqual(json.loads(result["text"]), random.Random(seed).choice(choices))
                self.assertEqual(result["input_tokens"] + result["output_tokens"], 0)

    @patch("builtins.print")
    @patch("evolve.series.check_memory")
    @patch("evolve.random_control.Evaluator")
    def test_replay_and_selection_without_simulator(self, evaluator, *_):
        from evolve.random_control import MODES, protocol
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in TASKS:
                folder = root / task
                (folder / "test").mkdir(parents=True)
                config = dict(protocol(load_task(task)), modes=MODES, selector="uniform", reuse=False)
                (folder / "config.json").write_text(encode(config))
                ev = Mock(task=load_task(task))
                ev.episode.side_effect = lambda p, s: dict(seed=s, trace=[], success=True)
                evaluator.return_value.__enter__.return_value = ev
                stage(root, task, False, None)
                self.assertTrue(all(call.args[1] not in TEST for call in ev.episode.call_args_list))
            plan = freeze(root)
            for task in TASKS:
                self.assertEqual(len(set(plan[task].values())), 1)  # при полном равенстве остаётся старт
                ev.task = load_task(task)
                stage(root, task, True, None)
            report(root)
            verify(root)
            path = root / TASKS[0] / "baseline-11/call-1.json"
            record = read_json(path)
            record["seed"] += 1
            path.write_text(encode(record))
            with self.assertRaises(AssertionError):
                verify(root)


if __name__ == "__main__":
    unittest.main()
