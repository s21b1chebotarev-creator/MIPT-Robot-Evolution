"""ManiSkill boundary. Full simulator information stays here."""

import math
import time
from collections.abc import Mapping

import gymnasium as gym
import imageio.v2 as imageio
import mani_skill.envs
from mani_skill.envs.tasks.tabletop.peg_insertion_side import PegInsertionSideEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils.registration import register_env
from mani_skill.utils.sapien_utils import look_at

from .robot import RobotProgram


class SensorFrame(Mapping):
    """Render the current RGB-D frame only when the controller requests images."""

    def __init__(self, capture):
        self.capture = capture
        self.images = None

    def _images(self):
        if self.images is None:
            self.images = self.capture()
        return self.images

    def __getitem__(self, key):
        return self._images()[key]

    def __iter__(self):
        return iter(self._images())

    def __len__(self):
        return len(self._images())


@register_env("PegInsertionSideWithTipCamera-v1", max_episode_steps=100)
class PegInsertionWithTipCamera(PegInsertionSideEnv):
    @property
    def _default_sensor_configs(self):
        tip_camera = CameraConfig("tip_camera", look_at([0.01, 0.12, 0.66], [0, 0.08, 0.04]), 256, 256, 1.0)
        return [*super()._default_sensor_configs, tip_camera]


class Evaluator:
    def __init__(self, task, video=False):
        self.task = task
        options = {}
        env_id = task.env_id
        if task.scene == "pyramid":
            # Пирамида использует только неподвижную камеру.
            options["robot_uids"] = "panda"
        # Заменяем настройки камеры, если они заданы для задачи.
        if task.camera:
            views = {"base_camera": task.camera}
            if "tip_view" in task.camera:
                env_id = "PegInsertionSideWithTipCamera-v1"
                views["tip_camera"] = task.camera["tip_view"]
            options["sensor_configs"] = {
                name: {"pose": look_at(camera["eye"], camera["target"]),
                       "width": camera["size"], "height": camera["size"], "fov": camera["fov"]}
                for name, camera in views.items()
            }
        # Здесь подключаем сцену ManiSkill и выбираем контроллер захвата.
        self.env = gym.make(
            env_id,
            num_envs=1,
            sim_backend="cpu",
            render_backend="cpu",
            obs_mode="rgbd",
            control_mode="pd_ee_delta_pos" if task.scene == "stack" else "pd_ee_delta_pose",
            render_mode="rgb_array" if video else None,
            **options,
        )
        # На промежуточных шагах движения нужны только датчики руки. Кадр читается
        # синхронно до следующего шага, один раз для всех обращений к камере.
        raw = self.env.unwrapped
        capture = raw._get_obs_sensor_data
        raw._get_obs_sensor_data = lambda apply_texture_transforms=True: SensorFrame(
            lambda: capture(apply_texture_transforms)
        )

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.env.close()

    def episode(self, program, seed, video=None):
        writer = None
        started = time.perf_counter()
        try:
            if video:
                video.parent.mkdir(parents=True, exist_ok=True)
                writer = imageio.get_writer(video, fps=20, codec="libx264", macro_block_size=16)
            # Seed задаёт начальную расстановку сцены.
            observation, initial = self.env.reset(seed=seed)
            if writer:
                writer.append_data(self.env.render()[0].numpy())
            robot = RobotProgram(self.task, program, observation)
            success, stopped, steps = bool(initial["success"].item()), False, 0
            trace = []
            for block, commands in program.items():
                if success or stopped:
                    break
                for command in commands:
                    # Один этап состоит из команд, у каждой своя цель.
                    target = robot.target(command, observation)
                    if target is None:
                        detail = f"Camera could not locate {command['anchor']}"
                        if self.task.scene == "peg" and command["anchor"] == "insert" and "insert" in robot.anchors:
                            detail = "The camera could not measure the held peg tip before insertion."
                        trace.append({
                            "block": block, "passed": False,
                            "detail": detail,
                        })
                        stopped = True
                        break
                    for _ in range(command["steps"]):
                        # После каждого действия получаем свежие наблюдения.
                        action = robot.action(command, target, observation)
                        observation, _, terminated, truncated, info = self.env.step(action)
                        steps += 1
                        if writer:
                            writer.append_data(self.env.render()[0].numpy())
                        # Критерий успеха определён самой задачей ManiSkill.
                        success = bool(info["success"].item())
                        stopped = bool(terminated.item() or truncated.item())
                        if success or stopped:
                            break
                    if success or stopped:
                        break
                if target is not None:
                    trace.append(robot.inspect(block, target, observation, success))
            return {
                "seed": seed, "success": success, "steps": steps,
                "duration_s": round(time.perf_counter() - started, 3), "trace": trace,
            }
        finally:
            if writer:
                writer.close()

    def run(self, program, seeds):
        return [self.episode(program, seed) for seed in seeds]


def summary(episodes, blocks):
    # В неудачных эпизодах ищем первый проблемный этап для диагностики.
    successes = sum(episode["success"] for episode in episodes)
    progress = 0.0
    failures = []
    placement_errors = []
    for episode in episodes:
        for step in episode["trace"]:
            if "release_offset_from_green_xy_m" in step:
                placement_errors.append(math.hypot(*step["release_offset_from_green_xy_m"]))
            elif "release_offset_across_supports_m" in step:
                placement_errors.append(abs(step["release_offset_across_supports_m"]))
        if episode["success"]:
            progress += 1
            continue
        trace = episode["trace"]
        first_failure = next((step for step in trace if not step["passed"]), None)
        if first_failure is None and trace:
            first_failure = trace[-1]
        if first_failure is not None:
            progress += list(blocks).index(first_failure["block"]) / len(blocks)
            failures.append(first_failure)
    result = {
        "successes": successes, "total": len(episodes),
        "success_rate": successes / len(episodes), "progress": progress / len(episodes),
        "failures": failures,
    }
    if len(placement_errors) == len(episodes):
        result["mean_placement_error_m"] = sum(placement_errors) / len(placement_errors)
    return result
