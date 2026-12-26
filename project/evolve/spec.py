"""Shared task and program contracts."""

from dataclasses import dataclass
import json
import math
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMAND_FIELDS = {"anchor", "offset", "grip", "steps", "yaw"}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


@dataclass(frozen=True)
class Task:
    name: str
    env_id: str
    goal: str
    scene: str
    max_steps: int
    anchors: dict
    checks: dict
    camera: dict | None
    default_program: Path


def load_task(name):
    # Принимаем путь, короткое имя или идентификатор среды ManiSkill.
    task_path = Path(name)
    if task_path.suffix != ".json":
        task_path = ROOT / "tasks" / f"{name}.json"
        if not task_path.is_file():
            configs = [(path, read_json(path)) for path in sorted((ROOT / "tasks").glob("*.json"))]
            task_path = next((path for path, config in configs if config["env_id"] == name), None)
            if task_path is None:
                supported = ", ".join(config["env_id"] for _, config in configs)
                raise ValueError(f"Unknown task {name!r}. Supported ManiSkill environments: {supported}")
    raw = read_json(task_path)
    return Task(**raw, default_program=(task_path.parent / "../programs" / f"{raw['name']}.json").resolve())


def number(value, lower, upper):
    return type(value) in (int, float) and lower <= value <= upper and math.isfinite(value)


def validate_program(task, program, *, enforce_budget=True):
    # Конфигурация задачи задаёт имена и порядок блоков.
    if not isinstance(program, dict) or list(program) != list(task.checks):
        raise ValueError(f"Blocks must follow: {', '.join(task.checks)}")
    total_steps = 0
    for block, commands in program.items():
        if not isinstance(commands, list) or not 1 <= len(commands) <= 6:
            raise ValueError(f"{block}: expected between one and six commands")
        for command in commands:
            if not isinstance(command, dict):
                raise ValueError(f"{block}: command must be an object")
            optional = {}
            if task.scene == "peg" and command.get("anchor") == "insert":
                optional = {"align_mm": (1, 8), "advance_mm": (5, 25), "probe_mm": (0, 6)}
            if not COMMAND_FIELDS <= command.keys() <= COMMAND_FIELDS | set(optional):
                raise ValueError(f"{block}: expected fields {', '.join(sorted(COMMAND_FIELDS))}")
            for name, bounds in optional.items():
                if name in command and not number(command[name], *bounds):
                    raise ValueError(f"{block}: {name} must be in {bounds} mm")
            if not isinstance(command["anchor"], str) or command["anchor"] not in task.anchors:
                raise ValueError(f"{block}: unknown anchor")
            offset = command["offset"]
            if not isinstance(offset, list) or len(offset) != 3 or not all(
                number(value, -0.35, 0.35) for value in offset
            ):
                raise ValueError(f"{block}: expected three offsets in meters between -0.35 and 0.35")
            if type(command["grip"]) is not int or command["grip"] not in (-1, 1):
                raise ValueError(f"{block}: grip must be -1 (closed) or 1 (open)")
            if type(command["steps"]) is not int or not 1 <= command["steps"] <= 40:
                raise ValueError(f"{block}: steps must be an integer between 1 and 40")
            if not number(command["yaw"], -90, 90):
                raise ValueError(f"{block}: yaw must be between -90 and 90 degrees")
            if task.scene == "stack" and command["yaw"] != 0:
                raise ValueError(f"{block}: the position-only stack controller requires yaw=0")
            total_steps += command["steps"]
    if enforce_budget and total_steps > task.max_steps:
        raise ValueError(f"Total steps {total_steps} exceed task limit {task.max_steps}")
    return program


def fit_initial_steps(task, program):
    """Share a trial's step budget proportionally while keeping each command executable."""
    validate_program(task, program, enforce_budget=False)
    commands = [command for block in program.values() for command in block]
    requested = sum(command["steps"] for command in commands)
    if requested <= task.max_steps:
        return program, requested
    if len(commands) > task.max_steps:
        raise ValueError(f"At least one step per command is needed. There are {len(commands)} commands.")
    program = deepcopy(program)
    commands = [command for block in program.values() for command in block]
    budget = task.max_steps - len(commands)
    weight_sum = requested - len(commands)
    # Оставшиеся после округления шаги отдаём наибольшим остаткам.
    shares = [divmod((command["steps"] - 1) * budget, weight_sum) for command in commands]
    spare = budget - sum(whole for whole, _ in shares)
    largest_remainders = sorted(range(len(commands)), key=lambda index: -shares[index][1])
    extra_step = set(largest_remainders[:spare])
    for index, (command, (whole, _)) in enumerate(zip(commands, shares)):
        command["steps"] = 1 + whole + (index in extra_step)
    return validate_program(task, program), requested


def apply_patch(task, parent, patch, allowed):
    # Правка бывает заменой блока или изменением отдельных полей.
    if not isinstance(patch, dict) or not patch:
        raise ValueError("Expected one or more block replacements")
    if set(patch) == {"edits"}:
        edits = patch["edits"]
        if not isinstance(edits, list) or not 1 <= len(edits) <= 6:
            raise ValueError("Expected between one and six edits")
        replacements = {}
        for edit in edits:
            if not isinstance(edit, dict) or set(edit) != {"block", "index", "field", "value"}:
                raise ValueError("Each edit must have block, index, field, and value")
            block, index, field = edit["block"], edit["index"], edit["field"]
            if not isinstance(block, str) or block not in allowed:
                raise ValueError("Patch attempts to edit a block outside its allowed scope")
            if type(index) is not int or not 0 <= index < len(parent[block]):
                raise ValueError("Edit command index is out of bounds")
            if not isinstance(field, str) or field not in COMMAND_FIELDS:
                raise ValueError("Unknown command field in edit")
            if block not in replacements:
                replacements[block] = deepcopy(parent[block])
            replacements[block][index][field] = edit["value"]
        patch = replacements
    if not set(patch) <= set(allowed):
        raise ValueError("Patch attempts to replace a block outside its allowed scope")
    # Собираем нового кандидата из родителя и проверенных замен.
    candidate = parent | patch
    if candidate == parent:
        raise ValueError("Patch leaves the program unchanged")
    return validate_program(task, candidate)
