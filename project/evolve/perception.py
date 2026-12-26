"""Geometry from calibrated RGB-D and known object shape."""

from dataclasses import dataclass

import cv2
import numpy as np

TOOL_HOOK_TCP_OFFSET_X = 0.034 - (0.20 - 0.05 - 0.034)


@dataclass
class Anchor:
    position: np.ndarray
    axis: np.ndarray | None = None
    closing: np.ndarray | None = None


class Camera:
    def __init__(self, observation, name="base_camera"):
        # Из наблюдения берём данные неподвижной RGB-D камеры и калибровку.
        data = observation["sensor_data"][name]
        calibration = observation["sensor_param"][name]
        self.rgb = data["rgb"][0].numpy().astype(float)
        self.depth = data["depth"][0, :, :, 0].numpy() / 1000  # Миллиметры переводим в метры.
        self.intrinsics = calibration["intrinsic_cv"][0].numpy()
        extrinsics = calibration["extrinsic_cv"][0].numpy()
        self.rotation = extrinsics[:, :3]
        self.translation = extrinsics[:, 3]

    def points(self, mask):
        # Восстанавливаем 3D-точки выбранных пикселей в координатах сцены.
        rows, cols = np.nonzero(mask & (self.depth > 0))
        pixels = np.column_stack((cols, rows, np.ones(len(rows))))
        points = (pixels @ np.linalg.inv(self.intrinsics).T) * self.depth[rows, cols, None]
        return (points - self.translation) @ self.rotation

    def depth_at(self, world):
        # Сравниваем глубину точки сцены с глубиной в том же пикселе.
        camera = world @ self.rotation.T + self.translation
        projected = camera @ self.intrinsics.T
        pixels = np.rint(projected[:, :2] / projected[:, 2, None]).astype(int)
        col, row = pixels.T
        valid = (
            (row >= 0) & (row < self.depth.shape[0])
            & (col >= 0) & (col < self.depth.shape[1]) & (camera[:, 2] > 0)
        )
        depth = np.zeros(len(camera))
        depth[valid] = self.depth[row[valid], col[valid]]
        return depth - camera[:, 2], valid & (depth > 0)

    def color_points(self, channel, minimum=70, ratio=1.5):
        chosen = self.rgb[:, :, channel]
        others = np.max(np.delete(self.rgb, channel, axis=2), axis=2)
        return self.points((chosen > minimum) & (chosen > ratio * others))

    def cube_surface(self, channel):
        points = self.color_points(channel)
        # Ищем верхнюю грань кубика высотой 4 см над столом.
        surface = points[
            (points[:, 2] > 0.031) & (points[:, 2] < 0.055)
            & (np.abs(points[:, 0]) < 0.27) & (np.abs(points[:, 1]) < 0.37)
        ]
        return upper_face(surface)


def upper_face(points, tolerance=0.007):
    if len(points) < 4:
        return None
    top = points[points[:, 2] > np.quantile(points[:, 2], 0.97) - tolerance]
    if len(top) < 4:
        return None
    return top


def center(points):
    return (points.min(axis=0) + points.max(axis=0)) / 2


def perpendicular(axis):
    return np.array([-axis[1], axis[0]])


def blue_cube_surface(camera):
    points = camera.color_points(2, minimum=35, ratio=1.6)
    return upper_face(points[points[:, 2] < 0.065])


def peg_geometry(camera):
    # По оранжевой части оцениваем ось детали и место захвата белого конца.
    points = orange_peg_points(camera)
    points = points[
        (points[:, 2] > 0.022) & (points[:, 2] < 0.065)
        & (np.abs(points[:, 0]) < 0.25) & (points[:, 1] > -0.4) & (points[:, 1] < 0.12)
    ]
    points = upper_face(points, 0.011)
    if points is None:
        return None
    xy = points[:, :2]
    axis = np.linalg.svd(xy - xy.mean(axis=0), full_matrices=False)[2][0]
    if axis[1] < 0:
        axis = -axis
    normal = perpendicular(axis)
    along, across = xy @ axis, xy @ normal
    length = np.clip(np.ptp(along) + 0.005, 0.085, 0.125)
    orange_tip = along.max() * axis + np.median(across) * normal
    tip_distance = 1.53 * length
    peg_z = np.clip(np.median(points[:, 2]) / 2, 0.015, 0.025)
    position = np.r_[orange_tip - tip_distance * axis, peg_z]
    return position, axis, tip_distance


def orange_peg_points(camera):
    red, green, blue = camera.rgb.transpose(2, 0, 1)
    return camera.points((red > 85) & (red > 1.36 * green) & (green > blue * 1.08))


def held_peg_tip(camera, tcp, inward, half_height):
    points = orange_peg_points(camera)
    delta = points - tcp
    along = delta[:, :2] @ inward
    across = delta[:, :2] @ perpendicular(inward)
    points = points[(along > 0.04) & (along < 0.24) & (np.abs(across) < 0.075) & (np.abs(delta[:, 2]) < 0.07)]
    top = upper_face(points, tolerance=0.005)
    if top is None or len(points) < 20:
        return None
    xy = points[:, :2]
    _, _, angle = cv2.minAreaRect(xy.astype(np.float32))
    edge = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    axis = max((edge, perpendicular(edge)), key=lambda vector: abs(vector @ inward))
    if axis @ inward < 0:
        axis = -axis
    # Короткий или частично закрытый силуэт даёт ненадёжный угол.
    if axis @ inward < np.cos(np.radians(6)):
        axis = inward
    along = xy @ axis
    if np.ptp(along) < 0.025:
        return None
    normal = perpendicular(axis)
    across = np.quantile(xy @ normal, [0.01, 0.99]).mean()
    tip = axis * np.quantile(along, 0.995) + normal * across
    front = top[top[:, :2] @ axis > (top[:, :2] @ axis).max() - 0.015]
    return np.r_[tip, np.median(front[:, 2]) - half_height], axis


def box_geometry(camera):
    red, green, blue = camera.rgb.transpose(2, 0, 1)
    gold = (red > 100) & (green > 0.64 * red) & (blue < 0.82 * green)
    points = camera.points(gold)
    points = points[
        (points[:, 1] > 0.09) & (points[:, 1] < 0.57) & (np.abs(points[:, 0]) < 0.27)
        & (points[:, 2] > 0.025) & (points[:, 2] < 0.27)
    ]
    top = upper_face(points, 0.012)
    if top is None or len(top) < 30:
        return None
    (x, y), sizes, angle = cv2.minAreaRect(top[:, :2].astype(np.float32))
    if min(sizes) < 0.11 or max(sizes) > 0.32:
        return None
    radians = np.radians(angle)
    axis = np.array([np.cos(radians), np.sin(radians)])
    depth, width = np.asarray(sizes) / 2
    if abs(axis[0]) > abs(axis[1]):
        axis = perpendicular(axis)
        depth, width = width, depth
    if axis[1] < 0:
        axis = -axis
    height = float(np.median(top[:, 2]) / 2)
    face = np.r_[np.array([x, y]) - axis * depth, height]
    inward = np.r_[axis, 0]
    normal = np.r_[perpendicular(axis), 0]
    wall_depth = (points - face) @ inward
    on_wall = (np.abs(wall_depth) < 0.012) & (np.abs((points - face) @ normal) < width * 0.85)
    if on_wall.sum() < 30:
        return None
    face += inward * np.median(wall_depth[on_wall])
    across = np.linspace(-width * 0.88, width * 0.88, 121)
    vertical = np.linspace(-height * 0.88, height * 0.88, 121)
    u, v = np.meshgrid(across, vertical)
    grid = face + u.ravel()[:, None] * normal + v.ravel()[:, None] * [0, 0, 1]
    # Берём и ближние внутренние стенки проёма, чтобы сохранить его видимый контур.
    gap, valid = camera.depth_at(grid)
    back = (valid & (gap > 0.0025)).reshape(u.shape).astype(np.uint8)
    back = cv2.morphologyEx(back, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(back)
    candidates = [
        index for index in range(1, count)
        if 120 <= stats[index, cv2.CC_STAT_AREA] <= 3600
        and stats[index, cv2.CC_STAT_LEFT] > 1 and stats[index, cv2.CC_STAT_TOP] > 1
        and stats[index, cv2.CC_STAT_LEFT] + stats[index, cv2.CC_STAT_WIDTH] < len(across) - 1
        and stats[index, cv2.CC_STAT_TOP] + stats[index, cv2.CC_STAT_HEIGHT] < len(vertical) - 1
    ]
    if not candidates:
        return None
    opening = max(candidates, key=lambda index: stats[index, cv2.CC_STAT_AREA])
    rows, cols = np.nonzero(labels == opening)
    opening_center = face + center(across[cols]) * normal
    opening_center[2] += center(vertical[rows])
    return opening_center, axis, depth


def peg_box_anchors(camera, tip_distance):
    box = box_geometry(camera)
    if box is None:
        return {}
    face, direction, half_depth = box
    inward = np.r_[direction, 0]
    closing = perpendicular(direction)
    return {
        "opening": Anchor(face, direction),
        "pre_insert": Anchor(face - inward * (tip_distance + 0.023), direction, closing),
        "insert": Anchor(face + inward * (half_depth - tip_distance + 0.006), direction, closing),
    }


def pyramid_anchors(camera):
    anchors = {}
    for name, channel in (("red", 0), ("green", 1), ("blue", 2)):
        surface = camera.cube_surface(channel)
        if surface is None:
            continue
        xy, _, angle = cv2.minAreaRect(surface[:, :2].astype(np.float32))
        angle = np.radians(angle)
        edge = np.array([np.cos(angle), np.sin(angle)])
        # Одну из симметричных сторон кубика выбираем по направлению оси Y.
        axis = max((edge, perpendicular(edge)), key=lambda vector: abs(vector[1]))
        if axis[1] < 0:
            axis = -axis
        anchors[name] = Anchor(np.r_[xy, np.median(surface[:, 2])], axis, axis)
    if "green" in anchors and "blue" in anchors:
        green, blue = anchors["green"], anchors["blue"]
        normal = perpendicular(green.axis)
        directions = (green.axis, -green.axis, normal, -normal)
        # Выбираем место для красного подальше от синего, а пальцы ведём по бокам опор.
        direction = max(directions, key=lambda d: np.linalg.norm(green.position[:2] + 0.044 * d - blue.position[:2]))
        closing = perpendicular(direction)
        if closing[1] < 0:
            closing = -closing
        base = green.position + 0.044 * np.r_[direction, 0]
        anchors["red_base"] = Anchor(base, direction, closing)
        anchors["bridge"] = Anchor((base + green.position) / 2, direction, closing)
    return anchors


def scene_anchors(observation, scene):
    # Для каждой задачи возвращаем словарь ориентиров по их именам.
    camera = Camera(observation)
    if scene == "pyramid":
        return pyramid_anchors(camera)
    if scene == "stack":
        anchors = {}
        for name, channel in (("red", 0), ("green", 1)):
            surface = camera.cube_surface(channel)
            if surface is not None:
                anchors[name] = Anchor(center(surface))
        return anchors

    if scene == "peg":
        peg = peg_geometry(camera)
        if peg is None:
            return {}
        position, axis, tip_distance = peg
        anchors = {"peg_tail": Anchor(position, axis, perpendicular(axis))}
        anchors["initial_tip"] = Anchor(position + tip_distance * np.r_[axis, 0])
        anchors.update(peg_box_anchors(camera, tip_distance))
        return anchors

    if scene == "tool":
        red, green, blue = camera.rgb.transpose(2, 0, 1)
        tool = camera.points((red > 14) & (red > 1.6 * np.maximum(green, blue)))
        tool = tool[
            (tool[:, 1] < 0.03) & (tool[:, 1] > -0.35) & (np.abs(tool[:, 0]) < 0.32)
            & (tool[:, 2] > 0.012) & (tool[:, 2] < 0.068)
        ]
        cube = blue_cube_surface(camera)
        if len(tool) < 15:
            return {}
        tool_x = np.quantile(tool[:, 0], 0.03)
        near = tool[tool[:, 0] < tool_x + 0.065]
        handle = np.array([tool_x + 0.034, np.median(near[:, 1]), 0.024])
        x_axis, y_axis = np.array([1, 0]), np.array([0, 1])
        anchors = {"handle": Anchor(handle, x_axis, y_axis)}
        if cube is not None:
            cube_position = center(cube)
            # Цель для захвата ставит ближнюю грань крюка за дальнюю грань кубика.
            hook_tcp = np.array([
                cube_position[0] + TOOL_HOOK_TCP_OFFSET_X, cube_position[1] - 0.057, 0.032
            ])
            anchors["behind_cube"] = Anchor(hook_tcp, x_axis, y_axis)
            anchors["pulled"] = Anchor(hook_tcp + [-0.28, 0, 0], x_axis, y_axis)
        return anchors
    raise ValueError(f"Unknown scene geometry: {scene}")
