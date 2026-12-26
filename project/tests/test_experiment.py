import unittest
from unittest.mock import Mock, patch

import numpy as np

from evolve.evaluate import Evaluator, SensorFrame
from evolve.mutator import geometry_request, shift_patch
from evolve.paired import select
from evolve.search import choose_diagnosis
from evolve.spec import apply_patch, load_task, read_json


class ExperimentTests(unittest.TestCase):
    def test_missing_peg_tip_is_an_episode_failure(self):
        evaluator = Evaluator.__new__(Evaluator)
        evaluator.task = load_task("peg_insertion")
        evaluator.env = Mock()
        evaluator.env.reset.return_value = {}, {"success": np.array(False)}
        with patch("evolve.evaluate.RobotProgram") as robot:
            robot.return_value.target.return_value = None
            robot.return_value.anchors = {"insert": object()}
            result = evaluator.episode({"insert": [{"anchor": "insert"}]}, 42)
        self.assertFalse(result["success"])
        self.assertIn("held peg tip", result["trace"][0]["detail"])
        evaluator.env.step.assert_not_called()

    def test_one_capture_per_used_observation(self):
        capture = Mock(return_value={"base_camera": 1})
        frame = SensorFrame(capture)
        capture.assert_not_called()
        self.assertIn("base_camera", frame)
        self.assertEqual(frame["base_camera"], 1)
        capture.assert_called_once()

    def test_relative_edit_scope_and_units(self):
        task = load_task("pull_tool")
        program = read_json(task.default_program)
        allowed = ["position_hook"]
        score = dict(successes=1, total=4, progress=0.85,
                     failures=[{"block": "pull", "cube_travel_toward_robot_m": 0.006}])
        diagnosis = choose_diagnosis(score, list(program), 1)
        self.assertEqual(diagnosis["block"], "position_hook")
        _, schema = geometry_request(task, program, score, diagnosis, allowed, [])
        response = dict(target="position_hook/1", axis="x", mm=4)
        edited = apply_patch(task, program, shift_patch(program, response, schema), allowed)
        self.assertEqual(edited["position_hook"][1]["offset"][0], 0.004)
        self.assertEqual(program["position_hook"][1]["offset"][0], 0)
        for invalid in [dict(target="pull/0"), dict(mm=True), dict(mm=0), dict(axis="w")]:
            with self.assertRaises(ValueError):
                shift_patch(program, response | invalid, schema)

    def test_search_only_breaks_validation_ties(self):
        def record(i, success):
            return dict(id=i, score=dict(success_rate=success, progress=0.9))
        candidates = [record(0, 0.25), record(1, 1)]
        self.assertEqual(select(candidates, [record(0, 0.75), record(1, 0.75)]), 1)
        self.assertEqual(select(candidates, [record(0, 1), record(1, 0.75)]), 0)
        self.assertEqual(select(candidates, [record(0, 0.5)]), 0)
