import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from evolve.robot import RobotProgram
from evolve.perception import Anchor
from evolve.series import (Archive, MODES, PEG, TOOL, SEARCH, TEST, VALIDATION, contact_evidence,
                           offspring, request, run_trial)
from evolve.spec import encode, load_task, read_json, validate_program


class SeriesTests(unittest.TestCase):
    def test_splits_are_disjoint(self):
        combined = SEARCH + VALIDATION + TEST
        self.assertEqual(len(set(combined)), len(combined))

    def test_four_distinct_mutations_per_parameter(self):
        for name, menu in (("peg_insertion", PEG), ("pull_tool", TOOL)):
            task = load_task(name)
            parent = read_json(task.default_program)
            for family in menu.values():
                children = {encode(child) for _, child in offspring(task, parent, family)}
                self.assertEqual(len(children), 4)
                self.assertNotIn(encode(parent), children)
            self.assertEqual(parent, read_json(task.default_program))

    def test_controller_parameters_have_bounds_and_scope(self):
        task = load_task("peg_insertion")
        for field, value in [("align_mm", 0), ("advance_mm", 26), ("probe_mm", True)]:
            program = read_json(task.default_program)
            program["insert"][0][field] = value
            with self.assertRaises(ValueError):
                validate_program(task, program)
        program = read_json(task.default_program)
        program["lift"][0]["probe_mm"] = 1
        with self.assertRaises(ValueError):
            validate_program(task, program)

    def test_contact_evidence_uses_only_failures(self):
        def event(ok, aligned):
            return {"success": ok, "trace": [{"block": "approach", "passed": False},
                                             {"block": "insert", "fine_alignment_reached": aligned}]}
        self.assertIn("align_mm", contact_evidence([event(False, False)])[0])
        self.assertIn("probe_mm", contact_evidence([event(True, False), event(False, True)])[0])
        self.assertEqual(contact_evidence([event(True, True)])[0], [])

    def test_probe_activates_only_on_stall(self):
        robot = RobotProgram.__new__(RobotProgram)
        robot.task = load_task("peg_insertion")
        robot.insertion_aligned = True
        robot.previous_depth, robot.stall_steps = None, 0
        robot.anchors = {"opening": Anchor(np.zeros(3), np.array([1., 0.]))}
        command = {"anchor": "insert", "grip": -1, "probe_mm": 3, "advance_mm": 12}
        target = np.array([0.1, 0., 0.]), Rotation.identity()
        with patch("evolve.robot.tcp_pose", return_value=(np.zeros(3), Rotation.identity())):
            steps = [robot.action(command, target, {}) for _ in range(3)]
        np.testing.assert_allclose(steps[0][:3], [0.12, 0, 0])
        np.testing.assert_allclose(steps[2][:3], [0.04, 0.03, 0])

    def test_budget_and_cache_do_not_leak_test_scores(self):
        task = load_task("peg_insertion")
        provider = Mock()
        provider.generate.side_effect = lambda *a, **k: dict(text=json.dumps(k["format_spec"]["enum"][0]),
                                                              input_tokens=2, output_tokens=3, duration_s=0.1)
        evaluator = Mock(task=task)
        evaluator.episode.side_effect = lambda p, s: dict(seed=s, trace=[], success=True)
        with tempfile.TemporaryDirectory() as tmp, patch("evolve.series.check_memory"), patch("builtins.print"):
            folder = Path(tmp)
            archive = Archive(folder, evaluator)
            run_trial(archive, "baseline", 11, provider)
            self.assertEqual(provider.generate.call_count, 3)
            self.assertEqual(len(read_json(folder / "baseline-11" / "trials.json")), 13)
            self.assertTrue(all(seed not in TEST for _, seed in archive.cache))
            count = evaluator.episode.call_count
            self.assertEqual(count, 13 * len(SEARCH) + len(VALIDATION))
            archive = Archive(folder, evaluator)
            archive.evaluate(read_json(task.default_program), SEARCH)
            self.assertEqual(evaluator.episode.call_count, count)

    def test_baseline_does_not_get_diagnostic_text(self):
        score = dict(successes=2, total=6, failures=[dict(block="insert", fine_alignment_reached=False)])
        for mode in MODES:
            prompt, names = request(load_task("peg_insertion"), mode, score, PEG, [], {}, Mock())
            self.assertEqual("never started" in prompt, mode != "baseline")
            self.assertEqual("lift_z" in names, mode != "focused")


if __name__ == "__main__":
    unittest.main()
