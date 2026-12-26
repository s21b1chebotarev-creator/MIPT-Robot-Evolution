"""Interchangeable Ollama and deterministic smoke-test mutation providers."""

from copy import deepcopy
import json
import os
import random
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .spec import encode, fit_initial_steps


def initial_prompt(task, feedback=None):
    # Для первого кандидата передаём цель и доступные команды.
    info = {
        "goal": task.goal,
        "anchor_meanings": task.anchors,
        "blocks_in_execution_order": list(task.checks),
        "maximum_total_steps": task.max_steps,
    }
    if feedback:
        info["previous_format_error"] = feedback
    yaw_rule = "For this controller yaw must be 0." if task.scene == "stack" else (
        "Each anchor supplies a nominal grasp orientation. yaw is an additional rotation in degrees."
    )
    return (
        "Write the initial executable robot program for the goal below. Output one JSON object. "
        "Include every named block in execution order, with a list of 1 or 2 motion commands per block. "
        'Each command uses this shape: {"anchor":"ANCHOR_NAME","offset":[0,0,0],"grip":1,"steps":5,"yaw":0}. '
        "Choose real anchor names and meaningful values. Offsets in meters are [along, across, height] "
        "relative to the anchor or in world axes for point-only anchors. Offset components are between -0.35 and 0.35. "
        "grip: 1 opens, -1 closes. steps is an integer from 1 to 40. Aim for 5 to 7 commands total. "
        "Divide the step budget among commands. If the total is larger, the runner will scale down the step counts. "
        "Yaw must be between -90 and 90. " + yaw_rule + " Return just the complete program object.\n" + encode(info)
    )


def initial_schema(task):
    # Схема ограничивает структуру ответа, который выдаёт модель.
    fields = {
        "anchor": {"type": "string", "enum": list(task.anchors)},
        "offset": {"type": "array", "items": {"type": "number", "minimum": -0.35, "maximum": 0.35},
                   "minItems": 3, "maxItems": 3},
        "grip": {"type": "integer", "enum": [-1, 1]},
        "steps": {"type": "integer", "minimum": 1, "maximum": 40},
        "yaw": {"type": "integer", "enum": [0]} if task.scene == "stack"
               else {"type": "number", "minimum": -90, "maximum": 90},
    }
    command = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    commands = {"type": "array", "items": command, "minItems": 1, "maxItems": 2}
    return {
        "type": "object", "properties": {block: commands for block in task.checks},
        "required": list(task.checks), "additionalProperties": False,
    }


def initialize_program(task, provider, seed, budget, record):
    totals = {"attempts": 0, "input_tokens": 0, "output_tokens": 0, "model_duration_s": 0}
    schema = initial_schema(task)
    feedback = None
    for attempt in range(1, budget + 1):
        trial_seed = (seed + attempt - 1) % (2**31)
        prompt = initial_prompt(task, feedback)
        event = {"attempt": attempt, "seed": trial_seed, "prompt": prompt}
        totals["attempts"] += 1
        try:
            response = provider.generate_program(prompt, trial_seed, schema)
        except (OSError, ValueError, RuntimeError) as error:
            record(event | {"error": str(error), "status": "provider_error"})
            raise RuntimeError(f"Model failed during initial generation: {error}") from error
        event |= response
        totals["input_tokens"] += response["input_tokens"] or 0
        totals["output_tokens"] += response["output_tokens"] or 0
        totals["model_duration_s"] += response["duration_s"]
        try:
            program = json.loads(response["text"])
            if isinstance(program, dict) and set(program) == set(task.checks):
                program = {block: program[block] for block in task.checks}
            # Если тактов слишком много, распределяем лимит между командами.
            program, requested_steps = fit_initial_steps(task, program)
        except ValueError as error:
            # В следующем запросе сообщаем, почему ответ был отклонён.
            feedback = str(error)
            record(event | {"error": feedback, "status": "rejected"})
        else:
            actual_steps = sum(command["steps"] for block in program.values() for command in block)
            record(event | {"status": "accepted", "requested_steps": requested_steps, "actual_steps": actual_steps})
            return {"program": program, **totals}
    raise RuntimeError(f"No valid initial program within {budget} model calls. Last rejection: {feedback}")


def geometry_request(task, program, score, diagnosis, allowed, history):
    """Модель выбирает команду, ось и величину смещения в миллиметрах."""
    sizes = [1, 2, 3, 5] if task.scene == "peg" else [4, 8, 16, 24]
    commands = {f"{block}/{i}": [cmd["anchor"], [round(x * 1000, 3) for x in cmd["offset"]],
                                  cmd["grip"], cmd["steps"], cmd["yaw"]]
                for block, items in program.items() for i, cmd in enumerate(items)}
    fields = {
        "target": {"type": "string", "enum": [k for k in commands if k.split("/")[0] in allowed]},
        "axis": {"type": "string", "enum": ["x", "y", "z"]},
        "mm": {"type": "integer", "enum": [-v for v in sizes] + sizes},
    }
    schema = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    info = {"goal": task.goal, "commands": commands,
            "score": [score["successes"], score["total"], round(score["progress"], 3)],
            "allowed": fields["target"]["enum"], "mm": fields["mm"]["enum"]}
    if diagnosis:
        info["diagnosis"] = diagnosis
    if history:
        info["already_tried_from_parent"] = history[-5:]
    prompt = (
        "Improve robot success. Return JSON target (block/index), axis and signed mm to ADD to one offset. "
        "Try a different change each time. Commands: [anchor, [x,y,z] mm, grip, steps, yaw]. "
        "Score: successes, trials, progress. Z up. X along anchor (into hole or away from robot), Y across. "
        "Prefer small adjustments for precise contacts.\n" + encode(info)
    )
    return prompt, schema


def shift_patch(program, response, schema):
    fields = schema["properties"]
    if (not isinstance(response, dict) or response.keys() != fields.keys()
            or type(response["mm"]) is not int
            or any(response[k] not in spec["enum"] for k, spec in fields.items())):
        raise ValueError("Invalid geometric edit")
    block, index = response["target"].split("/")
    offset = list(program[block][int(index)]["offset"])
    axis = "xyz".index(response["axis"])
    offset[axis] = round(offset[axis] + response["mm"] / 1000, 7)
    return {"edits": [{"block": block, "index": int(index), "field": "offset", "value": offset}]}


def prompt_for(task, program, score, diagnosis, allowed, feedback=None):
    # При мутации модель видит исполнявшуюся программу и её оценку.
    info = {
        "goal": task.goal,
        "anchor_meanings": task.anchors,
        "program": program,
        "score": {"successes": score["successes"], "episodes": score["total"], "progress": score["progress"]},
        "blocks_you_may_replace": allowed,
        "maximum_total_steps": task.max_steps,
        "current_total_steps": sum(command["steps"] for commands in program.values() for command in commands),
    }
    if diagnosis is not None:
        info["diagnosis_from_robot_observations"] = diagnosis
    if feedback is not None:
        info["previous_rejection_for_this_program"] = feedback
    yaw_rule = "Use yaw=0." if task.scene == "stack" else "Yaw is in degrees."
    return (
        'Improve the robot program. Prefer an object with an "edits" array. '
        'Each edit has "block", "index", "field", and "value". Use a real allowed block name, '
        "a zero-based command index, and a value DIFFERENT from its current value. "
        "Use multiple edits when the same correction is needed in consecutive commands. "
        "When given a previous rejection, correct it and check that the new values really change the program. "
        "Each offset is [x, y, z] in meters relative to its anchor. X follows the anchor "
        "axis when it has one, otherwise world X. grip: -1 closes, 1 opens. steps is a positive "
        "integer. Keep total steps within the limit; when it is full, change an offset or redistribute steps. "
        "For failed contact, try a few millimeters of grasp or approach offset. "
        f"{yaw_rule} Return only the JSON object.\n" + encode(info)
    )


def mutation_schema(program, allowed):
    fields = {
        "block": {"type": "string", "enum": allowed},
        "index": {"type": "integer", "minimum": 0, "maximum": max(len(program[block]) for block in allowed) - 1},
        "field": {"type": "string", "enum": ["anchor", "offset", "grip", "steps", "yaw"]},
        "value": {"anyOf": [
            {"type": "string"}, {"type": "number"},
            {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        ]},
    }
    edit = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
    return {
        "type": "object",
        "properties": {"edits": {"type": "array", "items": edit, "minItems": 1, "maxItems": 6}},
        "required": ["edits"],
        "additionalProperties": False,
    }


class Ollama:
    # Этот адаптер отправляет запрос установленной модели через HTTP.
    def __init__(self, model, timeout, cpu_only=False, url=None):
        self.model = model
        self.timeout = timeout
        self.cpu_only = cpu_only
        self.url = (url or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        if "://" not in self.url:
            self.url = "http://" + self.url

    def generate_program(self, prompt, seed, schema):
        return self.generate(prompt, seed, max_tokens=1024, format_spec=schema)

    def generate(self, prompt, seed, program=None, allowed=None, *, max_tokens=512, format_spec="json",
                 temperature=0.3):
        if program is not None and allowed:
            format_spec = mutation_schema(program, allowed)
        options = {"temperature": temperature, "seed": seed, "num_ctx": 2048, "num_predict": max_tokens}
        if self.cpu_only:
            options["num_gpu"] = 0
        if os.getenv("EVOLVE_THREADS"):
            options["num_thread"] = int(os.environ["EVOLVE_THREADS"])
        payload = {
            "model": self.model, "prompt": prompt, "format": format_spec, "stream": False,
            "think": False, "keep_alive": os.getenv("EVOLVE_KEEP_ALIVE", "1m"), "options": options,
        }
        request = Request(
            self.url + "/api/generate", data=encode(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        try:
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
        except HTTPError as error:
            detail = error.read(1024).decode(errors="replace")
            raise RuntimeError(f"Ollama HTTP {error.code}: {detail}") from error
        if "error" in result:
            raise RuntimeError(result["error"])
        return {
            "text": result["response"], "duration_s": round(time.perf_counter() - start, 3),
            "input_tokens": result.get("prompt_eval_count"), "output_tokens": result.get("eval_count"),
        }


class Heuristic:
    """Uses numeric perturbations to test the pipeline without an LLM."""

    def generate(self, _prompt, seed, program, allowed):
        rng = random.Random(seed)
        block = rng.choice(allowed)
        commands = deepcopy(program[block])
        command = rng.choice(commands)
        axis = rng.randrange(3)
        command["offset"][axis] = round(command["offset"][axis] + rng.choice((-0.008, 0.008)), 4)
        return {"text": encode({block: commands}), "duration_s": 0, "input_tokens": None, "output_tokens": None}
