"""Turn a restricted program into Panda commands and sensor diagnostics."""

import numpy as np
from scipy.spatial.transform import Rotation

from .perception import (
    TOOL_HOOK_TCP_OFFSET_X, Camera, blue_cube_surface, center, held_peg_tip,
    peg_box_anchors, perpendicular, scene_anchors,
)


def tcp_pose(observation):
    # TCP — рабочая точка захвата. Её позу можно вычислить по углам суставов.
    pose = observation["extra"]["tcp_pose"][0].numpy()
    return pose[:3], Rotation.from_quat(pose[[4, 5, 6, 3]])


def gripper_width(observation):
    # Две последние координаты суставов отвечают за пальцы захвата.
    return float(observation["agent"]["qpos"][0, -2:].sum().item())


class RobotProgram:
    def __init__(self, task, program, observation):
        self.task = task
        self.program = program
        self.anchors = scene_anchors(observation, task.scene)
        _, orientation = tcp_pose(observation)
        self.initial_closing = orientation.as_matrix()[:2, 1]
        self.insertion_alignment = None
        self.insertion_aligned = False
        self.previous_depth = None
        self.stall_steps = 0
        self.peg_tip_offset = None

    def target(self, command, observation):
        name = command["anchor"]
        # Если ориентир был скрыт, ищем его на новом кадре.
        if name not in self.anchors:
            if self.task.scene == "peg" and "initial_tip" in self.anchors:
                estimates = peg_box_anchors(Camera(observation), self.peg_tip_distance())
            else:
                estimates = scene_anchors(observation, self.task.scene)
            self.anchors.update({
                key: value for key, value in estimates.items()
                if key not in self.anchors
            })
        if name not in self.anchors:
            return None
        anchor = self.anchors[name]
        offset = np.array(command["offset"])
        # Горизонтальное смещение считаем вдоль и поперёк оси ориентира.
        if anchor.axis is not None:
            offset[:2] = offset[0] * anchor.axis + offset[1] * perpendicular(anchor.axis)
        orientation = None
        if anchor.closing is not None:
            closing = anchor.closing.copy()
            first = next(iter(self.anchors.values())).closing
            if first is not None and np.dot(first, self.initial_closing) < 0:
                closing = -closing
            orientation = self.downward(closing, command["yaw"])
        position = anchor.position + offset
        if self.task.scene == "peg" and name == "insert":
            return self.peg_insertion_target(position, command["yaw"], observation)
        return position, orientation

    def peg_insertion_target(self, nominal, yaw, observation):
        tcp, rotation = tcp_pose(observation)
        opening = self.anchors["opening"]
        inward = np.r_[opening.axis, 0]
        measurement = self.measure_tip(observation, tcp)
        if measurement is None:
            return None
        tip, direction = measurement
        error = tip - opening.position
        self.peg_tip_offset = (float(error[:2] @ perpendicular(opening.axis)), float(error[2]))
        correction = np.arctan2(direction @ perpendicular(opening.axis), direction @ opening.axis)
        correction = Rotation.from_euler("z", np.radians(yaw) - correction)
        destination = nominal + inward * self.peg_tip_distance() - correction.apply(tip - tcp)
        # Сначала совмещаем оси на текущей глубине, затем двигаемся в отверстие.
        self.insertion_alignment = destination + inward * ((tcp - destination) @ inward)
        self.insertion_aligned = False
        self.previous_depth = None
        self.stall_steps = 0
        return destination, correction * rotation

    def peg_tip_distance(self):
        return np.linalg.norm(self.anchors["initial_tip"].position - self.anchors["peg_tail"].position)

    def measure_tip(self, observation, tcp):
        inward = self.anchors["opening"].axis
        half_height = self.anchors["peg_tail"].position[2]
        # Верхний ракурс сохраняет видимость даже когда захват перекрывает боковую камеру.
        for name in ("tip_camera", "base_camera"):
            if name in observation["sensor_data"]:
                tip = held_peg_tip(Camera(observation, name), tcp, inward, half_height)
                if tip is not None:
                    return tip
        return None

    @staticmethod
    def downward(closing, yaw):
        # Направляем захват вниз и добавляем поворот вокруг вертикали.
        approach = np.array([0, 0, -1])
        closing = Rotation.from_euler("z", yaw, degrees=True).apply(np.r_[closing, 0])
        return Rotation.from_matrix(np.column_stack((np.cross(closing, approach), closing, approach)))

    def action(self, command, target, observation):
        tcp, orientation = tcp_pose(observation)
        position, goal = target
        inserting = self.task.scene == "peg" and command["anchor"] == "insert"
        if inserting and not self.insertion_aligned:
            correction = self.insertion_alignment - tcp
            orientation_error = (goal * orientation.inv()).magnitude()
            # Порог перехода от совмещения к подаче задаётся в миллиметрах.
            threshold = command.get("align_mm", 2.5) / 1000
            self.insertion_aligned = bool(np.linalg.norm(correction) < threshold and orientation_error < 0.035)
            if not self.insertion_aligned:
                position = self.insertion_alignment
        # Ошибка позиции превращается в малый шаг контроллера.
        delta = (position - tcp) / 0.1
        if inserting:
            inward = np.r_[self.anchors["opening"].axis, 0]
            across = np.r_[perpendicular(inward[:2]), 0]
            advance = delta @ inward
            # Сначала разделяем осевое и поперечное движение, чтобы клиппинг не увёл захват с оси.
            side = delta @ across
            # При остановке подачи ищем просвет малым круговым движением.
            if command.get("probe_mm", 0) and self.insertion_aligned:
                depth = float(tcp @ inward)
                stuck = self.previous_depth is not None and depth - self.previous_depth < 0.001
                self.previous_depth = depth
                self.stall_steps = self.stall_steps + 1 if stuck else 0
                if self.stall_steps >= 2:
                    phase = (self.stall_steps - 2) * np.pi / 4
                    radius = command["probe_mm"] / 100
                    side += radius * np.cos(phase)
                    delta[2] += radius * np.sin(phase)
                    advance = min(advance, 0.04)
            vertical = np.clip(delta[2], -0.18, 0.18)
            limit = command.get("advance_mm", 18) / 100
            delta = across * np.clip(side, -0.18, 0.18) + inward * np.clip(advance, -limit, limit)
            delta[2] = vertical
        else:
            delta = np.clip(delta, -0.45, 0.45)
        if self.task.scene != "stack":
            turn = (goal * orientation.inv()).as_euler("XYZ") / -0.1
            turn /= max(1, np.linalg.norm(turn))
            delta = np.r_[delta, turn]
        return np.array([*delta, command["grip"]], dtype=np.float32)

    def inspect(self, block, target, observation, success):
        tcp, orientation = tcp_pose(observation)
        position, goal = target
        error = float(np.linalg.norm(tcp - position))
        angle = float((goal * orientation.inv()).magnitude()) if goal is not None else 0.0
        width = gripper_width(observation)
        # У каждого этапа своя проверка по наблюдениям или флагу успеха.
        check = self.task.checks[block]
        if check == "grip":
            passed = 0.009 <= width <= 0.072 and error < 0.04
            detail = "Finger opening suggests contact" if passed else "Finger opening or TCP error suggests a failed grasp"
        elif check in ("target", "approach"):
            tolerances = (0.06, 0.5) if check == "approach" else (0.035, 0.26)
            # В пирамиде ориентация может доворачиваться на следующем этапе захвата.
            check_angle = self.task.scene != "pyramid" or check != "approach"
            passed = error < tolerances[0] and (not check_angle or angle < tolerances[1])
            detail = "Reached the waypoint" if passed else "TCP did not reach the waypoint or requested orientation"
        else:
            passed = success
            detail = "Task succeeded" if passed else "Task remained incomplete after this block"
            if not passed and self.task.scene == "peg" and error > 0.035:
                detail = "TCP stopped short during insertion; inspect alignment and clearance"
        trace = {
            "block": block, "passed": bool(passed), "detail": detail,
            "tcp_error_m": round(error, 4), "rotation_error_rad": round(angle, 3),
            "finger_opening_m": round(width, 4),
        }
        if self.task.scene == "peg" and block == "align" and "opening" in self.anchors:
            opening = self.anchors["opening"]
            tip = self.measure_tip(observation, tcp)
            if tip is not None:
                error = tip[0] - opening.position
                trace["tip_offset_across_m"] = round(float(error[:2] @ perpendicular(opening.axis)), 4)
                trace["tip_offset_vertical_m"] = round(float(error[2]), 4)
            else:
                trace.update(passed=False, detail="The camera could not measure the held peg tip before insertion.")
        if self.task.scene == "peg" and block == "insert":
            trace["fine_alignment_reached"] = self.insertion_aligned
            if self.peg_tip_offset is not None:
                across, height = self.peg_tip_offset
                trace["tip_offset_before_correction_across_m"] = round(across, 4)
                trace["tip_offset_before_correction_vertical_m"] = round(height, 4)
            if not passed and not self.insertion_aligned:
                trace["detail"] = "The gripper did not finish aligning the peg before the insertion budget ran out."
        if self.task.scene == "stack" and block == "place" and "green" in self.anchors:
            offset = tcp[:2] - self.anchors["green"].position[:2]
            trace["release_offset_from_green_xy_m"] = offset.round(4).tolist()
            if not passed and np.linalg.norm(offset) > 0.005:
                trace["detail"] = (
                    "The gripper released beside the green cube. Center the horizontal offsets of both the lowering "
                    "and the opening commands on the green anchor. Preserve height, grip and step counts."
                )
        if self.task.scene == "pyramid" and block == "place_top" and "bridge" in self.anchors:
            bridge = self.anchors["bridge"]
            lateral = float(np.dot(tcp[:2] - bridge.position[:2], perpendicular(bridge.axis)))
            trace["release_offset_across_supports_m"] = round(lateral, 4)
            if not passed and abs(lateral) > 0.005:
                trace["detail"] = (
                    "The gripper released beside the midpoint between the two supports. Center the local Y offsets "
                    "on the bridge anchor in both the lowering and opening commands. Keep X, Z, grip and steps unchanged."
                )
        if block == "pull" and "behind_cube" in self.anchors:
            surface = blue_cube_surface(Camera(observation))
            if surface is not None:
                cube_start_x = self.anchors["behind_cube"].position[0] - TOOL_HOOK_TCP_OFFSET_X
                displacement = float(cube_start_x - center(surface)[0])
                trace["cube_travel_toward_robot_m"] = round(displacement, 4)
                if not passed and displacement < 0.025:
                    trace["detail"] = "Camera saw little cube motion during the pull; inspect hook placement"
        return trace
