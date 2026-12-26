"""Repeated, budget-matched block search. Freeze all selections before testing."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import time

from .evaluate import Evaluator, summary
from .mutator import Ollama
from .spec import encode, load_task, read_json, validate_program

SEARCH = tuple(range(700, 706))
VALIDATION = tuple(range(800, 808))
TEST = tuple(range(900, 924))
REPEATS = (11, 29, 47)
MODES = ("focused", "baseline", "diagnosis")
TASKS = ("peg_insertion", "pull_tool")
MODEL = "qwen3:4b-instruct"
ROUNDS = 3

# Параметр -> блок, индексы команд, ось/поле, четыре значения в мм.
# Смещения задаются прибавкой, параметры вставки — абсолютным значением.
PEG = {
    "align_mm": ("insert", (0,), "align_mm", (3, 4, 5, 6)),
    "advance_mm": ("insert", (0,), "advance_mm", (8, 12, 15, 22)),
    "probe_mm": ("insert", (0,), "probe_mm", (1, 2, 3, 5)),
    "insert_y": ("insert", (0,), 1, (-2, -1, 1, 2)),
    "insert_z": ("insert", (0,), 2, (-2, -1, 1, 2)),
    "stand_off": ("align", (1,), 0, (-20, -10, -5, 5)),
    "grasp_x": ("grasp", (0, 1), 0, (-10, -5, 5, 10)),
    "approach_z": ("approach", (0,), 2, (-30, -15, 15, 30)),
    "lift_z": ("lift", (0,), 2, (-30, -15, 15, 30)),
}
TOOL = {
    "hook_x": ("position_hook", (1,), 0, (-8, 4, 8, 16)),
    "hook_y": ("position_hook", (1,), 1, (-16, -8, 8, 16)),
    "hook_z": ("position_hook", (1,), 2, (-8, -4, 4, 8)),
    "pull_x": ("pull", (0,), 0, (-40, -20, 20, 40)),
    "pull_y": ("pull", (0,), 1, (-24, -12, 12, 24)),
    "grasp_x": ("grasp_tool", (0, 1), 0, (-12, -6, 6, 12)),
    "approach_z": ("approach", (0,), 2, (-30, -15, 15, 30)),
    "lift_z": ("lift", (0,), 2, (-30, -15, 15, 30)),
}


def offspring(task, parent, family):
    block, indices, field, values = family
    for value in values:
        child = deepcopy(parent)
        for i in indices:
            cmd = child[block][i]
            if isinstance(field, int):
                cmd["offset"][field] = round(cmd["offset"][field] + value / 1000, 6)
            else:
                cmd[field] = value
        yield value, validate_program(task, child)


def diagnose(score):
    failures = score["failures"]
    if not failures:
        return None, "All search scenes passed."
    block = Counter(f["block"] for f in failures).most_common(1)[0][0]
    if block == "insert":
        missed = sum(f.get("fine_alignment_reached") is False for f in failures)
        jam = sum(f.get("fine_alignment_reached") is True for f in failures)
        return block, f"Insert failures: {missed} never started advancing, {jam} stalled after alignment."
    if block == "pull" and any(f.get("cube_travel_toward_robot_m", 1) < 0.025 for f in failures):
        return "position_hook", "Cube barely moved. Check clearance beyond it (+X) as hook descends."
    return block, next(f["detail"] for f in failures if f["block"] == block)


def contact_evidence(episodes):
    """Если робот дошёл до замера детали, проверяем, началась ли подача."""
    traces = [e["trace"] for e in episodes if not e["success"]]
    insert = [t for trace in traces for t in trace if "fine_alignment_reached" in t]
    waiting = sum(not t["fine_alignment_reached"] for t in insert)
    if waiting:
        return ["align_mm", "stand_off"], f"Feed never started in {waiting} episodes. Check alignment tolerance or clearance."
    if insert:
        return ["probe_mm", "advance_mm"], "Feed started but stopped early. Check contact recovery or feed step."
    return [], ""


def request(task, mode, score, menu, tried, changes, rng, episodes=()):
    eligible = [name for name in menu if name not in tried]
    description = ""
    if mode != "baseline":
        block, description = diagnose(score)
        local = [name for name in eligible if menu[name][0] == block]
        if mode == "focused" and local:
            eligible = local
        if mode == "contact":
            relevant, observation = contact_evidence(episodes)
            if relevant:
                description = observation
                eligible = [name for name in relevant if name in eligible] or eligible
    rng.shuffle(eligible)
    goal = ("Insert peg. align_mm: tolerance before feeding; advance_mm: feed step; "
            "probe_mm: circular recovery when jammed; stand_off: approach distance."
            if task.scene == "peg" else "Get hook beyond cube, pull it towards robot. X points away, Z up.")
    prompt = (goal + " Select one parameter for a four-value sweep. "
              f"Success {score['successes']}/{score['total']}. Current overrides in mm: {changes}. "
              + description + " Choices: " + ", ".join(eligible))
    return prompt, eligible


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def append(path, record):
    with path.open("a") as out:
        out.write(encode(record) + "\n")


def records(path):
    if path.exists():
        with path.open() as file:
            for line in file:
                yield json.loads(line)


def program_id(program):
    return hashlib.sha256(encode(program).encode()).hexdigest()[:20]


class Archive:
    """Общая только оценка идентичной программы на одной сцене. Отбор изолирован."""
    def __init__(self, path, evaluator):
        self.path, self.ev = path, evaluator
        self.cache = {(r["key"], r["episode"]["seed"]): r["episode"]
                      for r in records(path / "episodes.jsonl")}
        self.programs = path / "programs"
        self.programs.mkdir(exist_ok=True)

    def evaluate(self, program, seeds):
        key = program_id(program)
        path = self.programs / (key + ".json")
        if not path.exists():
            write_json(path, program)
        elif read_json(path) != program:
            raise ValueError("Program key mismatch")
        episodes = []
        for seed in seeds:
            if (key, seed) not in self.cache:
                # Прерываемся до следующего эпизода при падении доступной памяти.
                check_memory()
                episode = self.ev.episode(program, seed)
                append(self.path / "episodes.jsonl", {"key": key, "episode": episode})
                self.cache[key, seed] = episode
            episodes.append(self.cache[key, seed])
        return summary(episodes, self.ev.task.checks)


def check_memory():
    available = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0])
    if available < 4 * 1024**2:
        raise RuntimeError("Less than 4 GiB available. Stop and resume later.")


def quality(score):
    return score["successes"], score["progress"]


def run_trial(archive, mode, seed, provider):
    task = archive.ev.task
    menu = PEG if task.scene == "peg" else TOOL
    folder = archive.path / f"{mode}-{seed}"
    folder.mkdir(exist_ok=True)
    if (folder / "selection.json").exists():
        return
    rng = random.Random(seed)
    start = read_json(task.default_program)
    trials, leaders, calls = [], [], []
    started = time.monotonic()
    count = len(archive.cache)

    def add(program, changes, parent):
        score = archive.evaluate(program, SEARCH)
        trials.append({"id": len(trials), "key": program_id(program), "parent": parent,
                       "changes_mm": changes, "score": score})

    def validate(round_id):
        leader = max(trials, key=lambda x: quality(x["score"]))
        program = read_json(archive.programs / (leader["key"] + ".json"))
        validation = archive.evaluate(program, VALIDATION)
        leaders.append(dict(leader, validation=validation, round=round_id))
        write_json(folder / "trials.json", trials)
        write_json(folder / "leaders.json", leaders)
        print(task.name, mode, seed, "round", round_id, "leader", leader["id"],
              "search", leader["score"]["successes"], "validation", validation["successes"],
              "simulated", len(archive.cache), flush=True)
        return program, leader

    add(start, {}, None)
    parent, leader = validate(0)
    tried = []
    for r in range(1, ROUNDS + 1):
        episodes = [archive.cache[leader["key"], s] for s in SEARCH]
        prompt, eligible = request(task, mode, leader["score"], menu, tried, leader["changes_mm"], rng, episodes)
        call_seed = rng.randrange(2**31)
        call_path = folder / f"call-{r}.json"
        if call_path.exists():
            call = read_json(call_path)
            if call["prompt"] != prompt or call["seed"] != call_seed:
                raise ValueError("Cannot resume a different experiment")
        else:
            check_memory()
            response = provider.generate(prompt, call_seed, max_tokens=20, temperature=0.8,
                                         format_spec={"type": "string", "enum": eligible})
            call = dict(response, prompt=prompt, seed=call_seed, eligible=eligible)
            write_json(call_path, call)
        name = json.loads(call["text"])
        if name not in eligible:
            raise ValueError("Model returned invalid parameter")
        calls.append(call)
        tried.append(name)
        for value, program in offspring(task, parent, menu[name]):
            add(program, leader["changes_mm"] | {name: value}, leader["id"])
        parent, leader = validate(r)
    # Отбор до первого обращения к тестовым сценам.
    winner = max(leaders, key=lambda x: (quality(x["validation"]), quality(x["score"]), -x["id"]))
    write_json(folder / "best_program.json", read_json(archive.programs / (winner["key"] + ".json")))
    write_json(folder / "selection.json", dict(winner=winner, seed=seed, mode=mode,
               elapsed_s=round(time.monotonic()-started, 3), new_episodes=len(archive.cache)-count,
               choices=tried, mutations=len(trials)-1, input_tokens=sum(c["input_tokens"] for c in calls),
               output_tokens=sum(c["output_tokens"] for c in calls),
               model_seconds=sum(c["duration_s"] for c in calls)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--out", type=Path, default=Path("series"))
    parser.add_argument("--contact-only", action="store_true", help="Extra peg study using the last measured contact")
    args = parser.parse_args()
    task = load_task(args.task)
    if args.contact_only and task.scene != "peg":
        parser.error("--contact-only is specific to peg insertion")
    folder = args.out / args.task
    folder.mkdir(exist_ok=True, parents=True)
    snapshot = asdict(task)
    del snapshot["default_program"]
    config = dict(model=MODEL, seeds=REPEATS, modes=MODES, rounds=ROUNDS,
                  search=SEARCH, validation=VALIDATION, test=TEST, temperature=0.8,
                  menu=PEG if task.scene == "peg" else TOOL, initial=read_json(task.default_program),
                  task=snapshot)
    if (folder / "config.json").exists() and read_json(folder / "config.json") != json.loads(encode(config)):
        raise ValueError("Experiment configuration changed")
    write_json(folder / "config.json", config)
    write_json(folder / "task.json", snapshot)
    with Evaluator(task) as ev:
        archive = Archive(folder, ev)
        provider = Ollama(MODEL, 180, cpu_only=True, url="http://127.0.0.1:11434")
        for repeat in REPEATS:
            for mode in (("contact",) if args.contact_only else MODES):
                run_trial(archive, mode, repeat, provider)


if __name__ == "__main__":
    main()
