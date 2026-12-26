from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from evolve.__main__ import main
from evolve.mutator import initialize_program, prompt_for
from evolve.perception import Anchor
from evolve.robot import RobotProgram
from evolve.search import choose_diagnosis, rank
from evolve.spec import apply_patch, encode, fit_initial_steps, load_task, read_json, validate_program


class ProgramContractTests(unittest.TestCase):
    def setUp(self):
        self.task = load_task("stack_cube")
        self.parent = read_json(self.task.default_program)

    def test_initial_programs_respect_task_limits(self):
        for name in ("stack_cube", "stack_pyramid", "peg_insertion", "pull_tool"):
            with self.subTest(task=name):
                task = load_task(name)
                validate_program(task, read_json(task.default_program))

    def test_focused_edit_only_changes_allowed_block(self):
        old = deepcopy(self.parent)
        patch = {"edits": [{"block": "lift", "index": 0, "field": "offset", "value": [0, 0, 0.12]}]}
        result = apply_patch(self.task, self.parent, patch, ["lift"])
        self.assertEqual(self.parent, old)
        self.assertEqual(list(result), list(old))
        self.assertEqual([key for key in result if old[key] != result[key]], ["lift"])

    def test_rejects_changes_outside_scope(self):
        patch = {"grasp": deepcopy(self.parent["grasp"])}
        patch["grasp"][0]["offset"][2] -= 0.005
        with self.assertRaisesRegex(ValueError, "allowed scope"):
            apply_patch(self.task, self.parent, patch, ["lift"])

    def test_rejects_overbudget_and_unchanged_candidates(self):
        patch = {"lift": deepcopy(self.parent["lift"])}
        with self.assertRaisesRegex(ValueError, "unchanged"):
            apply_patch(self.task, self.parent, patch, ["lift"])
        patch["lift"][0]["steps"] += 1
        with self.assertRaisesRegex(ValueError, "exceed"):
            apply_patch(self.task, self.parent, patch, ["lift"])

    def test_baseline_prompt_omits_the_failure_detail(self):
        score = {"successes": 0, "total": 1, "progress": 0.2}
        diagnosis = {"block": "grasp", "detail": "Object slipped"}
        baseline = prompt_for(self.task, self.parent, score, None, list(self.parent))
        focused = prompt_for(self.task, self.parent, score, diagnosis, ["grasp"])
        self.assertNotIn(diagnosis["detail"], baseline)
        self.assertIn(diagnosis["detail"], focused)

    def test_mutation_prompt_reports_the_previous_rejection(self):
        score = {"successes": 0, "total": 1, "progress": 0.2}
        feedback = "Patch leaves the program unchanged"
        prompt = prompt_for(self.task, self.parent, score, None, ["place"], feedback=feedback)
        self.assertIn(feedback, prompt)

    def test_peg_insertion_speed_limit_preserves_the_hole_axis(self):
        robot = RobotProgram.__new__(RobotProgram)
        robot.task = load_task("peg_insertion")
        robot.insertion_aligned = True
        axis = np.array([0.3, np.sqrt(0.91)])
        robot.anchors = {"opening": Anchor(np.zeros(3), axis)}
        target = (np.r_[axis, 0] * 0.12, Rotation.identity())
        with patch("evolve.robot.tcp_pose", return_value=(np.zeros(3), Rotation.identity())):
            action = robot.action({"anchor": "insert", "grip": -1}, target, {})
        np.testing.assert_allclose(action[:3], np.r_[axis, 0] * 0.18, atol=1e-6)

    def test_search_prefers_measured_placement_improvement_at_equal_success(self):
        failures = [
            {"block": "transfer"},
            {"block": "place", "release_offset_from_green_xy_m": [0.03, 0.0]},
        ]
        start = {"success_rate": 0.0, "progress": 0.7, "mean_placement_error_m": 0.03, "failures": failures}
        closer = start | {"mean_placement_error_m": 0.02}
        successful = start | {"success_rate": 0.25}
        self.assertEqual(choose_diagnosis(start, list(self.task.checks), 1)["block"], "place")
        self.assertGreater(rank({"id": 1, "score": closer}), rank({"id": 0, "score": start}))
        self.assertGreater(rank({"id": 2, "score": successful}), rank({"id": 1, "score": closer}))

    def test_loads_task_by_maniskill_environment_id(self):
        self.assertEqual(load_task("PegInsertionSide-v1").name, "peg_insertion")

    def test_search_and_compare_load_bundled_starter_with_default_provider(self):
        task = load_task("StackPyramid-v1")
        for command, task_option, mode_count in (("search", "--task", 1), ("compare", "--tasks", 3)):
            with self.subTest(command=command), TemporaryDirectory() as directory:
                args = ["evolve", command, task_option, task.env_id, "--output", str(Path(directory) / "run")]
                with patch("sys.argv", args), patch("builtins.print"), patch("evolve.report.create_report"), patch(
                    "evolve.search.prepare_initial"
                ) as prepare, patch("evolve.search.run") as run:
                    score = {"successes": 1, "total": 1}
                    run.return_value = {
                        "test": score, "initial_test": score, "baseline_seed_program": score, "winner_search": score,
                        "winning_candidate": 0, "valid": 1, "mutation_attempts": 1,
                    }
                    main()

                prepare.assert_not_called()
                self.assertEqual(run.call_count, mode_count)
                for call in run.call_args_list:
                    self.assertEqual(call.args[1], read_json(task.default_program))
                    self.assertEqual(call.args[3]["initial_source"], "file")
                    self.assertEqual(call.args[3]["provider"], "ollama")
                    self.assertEqual(call.args[3]["record_videos"], command == "search")
                    self.assertIsNone(call.kwargs["shared_initial"])

    def test_initial_generation_retries_without_loading_a_starter(self):
        generated_program = deepcopy(self.parent)
        generated_program["approach"][0]["offset"][2] = 0.081
        provider = Mock()
        provider.generate_program.side_effect = [
            {"text": "{}", "input_tokens": 2, "output_tokens": 3, "duration_s": 0.5},
            {"text": encode(generated_program), "input_tokens": 3, "output_tokens": 4, "duration_s": 0.6},
        ]
        events = []
        initial = initialize_program(self.task, provider, 11, 2, events.append)
        self.assertEqual(initial["program"], generated_program)
        self.assertEqual(initial["attempts"], 2)
        self.assertEqual(initial["input_tokens"], 5)
        self.assertEqual([event["status"] for event in events], ["rejected", "accepted"])
        self.assertNotIn('"program":', events[0]["prompt"])
        self.assertIn(self.task.goal, events[0]["prompt"])
        self.assertIn("previous_format_error", events[1]["prompt"])
        schema = provider.generate_program.call_args.args[2]
        self.assertEqual(schema["required"], list(self.task.checks))
        self.assertFalse(schema["additionalProperties"])

    def test_invalid_initial_generation_stops_within_budget(self):
        provider = Mock()
        provider.generate_program.return_value = {
            "text": "{}", "input_tokens": 2, "output_tokens": 3, "duration_s": 0.5,
        }
        with self.assertRaisesRegex(RuntimeError, "No valid initial program within 2 model calls"):
            initialize_program(self.task, provider, 11, 2, lambda _event: None)
        self.assertEqual(provider.generate_program.call_count, 2)

    def test_initial_generation_preserves_commands_when_fitting_step_counts(self):
        long_program = deepcopy(self.parent)
        for commands in long_program.values():
            for command in commands:
                command["steps"] *= 2
        fitted, requested = fit_initial_steps(self.task, long_program)
        self.assertEqual(requested, 100)
        self.assertIs(validate_program(self.task, fitted), fitted)
        self.assertEqual(sum(cmd["steps"] for block in fitted.values() for cmd in block), 50)
        self.assertEqual(long_program["approach"][0]["steps"], 18)
        for block, commands in fitted.items():
            self.assertEqual(
                [{key: value for key, value in cmd.items() if key != "steps"} for cmd in commands],
                [{key: value for key, value in cmd.items() if key != "steps"} for cmd in long_program[block]],
            )


if __name__ == "__main__":
    unittest.main()
