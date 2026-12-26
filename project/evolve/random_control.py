"""Случайный выбор параметра при неизменном алгоритме оценки и отбора."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import random

from .evaluate import Evaluator
from .series import (Archive, PEG, TOOL, REPEATS, ROUNDS, SEARCH, VALIDATION, TEST, TASKS,
                     program_id, records, run_trial, write_json)
from .spec import encode, load_task, read_json

MODES = ("baseline", "focused")


class Uniform:
    """Тот же интерфейс выбора, что и у модели. Никаких запросов в Ollama."""

    def generate(self, prompt, seed, *, format_spec, **kwargs):
        choice = random.Random(seed).choice(format_spec["enum"])
        return dict(text=json.dumps(choice), selector="uniform", input_tokens=0,
                    output_tokens=0, duration_s=0.0)


def protocol(task):
    scene = asdict(task)
    del scene["default_program"]
    return json.loads(encode(dict(task=scene, initial=read_json(task.default_program),
                                  menu=PEG if task.scene == "peg" else TOOL, seeds=REPEATS,
                                  rounds=ROUNDS, search=SEARCH, validation=VALIDATION, test=TEST)))


def stage(root, name, testing, reuse):
    task = load_task(name)
    config = protocol(task)
    folder = root / name
    allowed = TEST if testing else SEARCH + VALIDATION
    if reuse:
        source = read_json(reuse / name / "config.json")
        if any(source[k] != v for k, v in config.items()):
            raise ValueError("Archived and current protocols differ")
    # Ни одна оценка с тестовых сцен не участвует в выборе программы.
    previous = {}
    if reuse:
        for record in records(reuse / name / "episodes.jsonl"):
            ep = record["episode"]
            if ep["seed"] in allowed:
                previous[record["key"], ep["seed"]] = ep
    with Evaluator(task) as ev:
        archive = Archive(folder, ev)
        archive.cache = {k: v for k, v in archive.cache.items() if k[1] in allowed}
        archive.cache.update(previous)
        if not testing:
            for seed in REPEATS:
                for mode in MODES:
                    run_trial(archive, mode, seed, Uniform())
            return
        frozen = read_json(root / "frozen.json")[name]
        for key in dict.fromkeys(frozen.values()):
            program = read_json(folder / "programs" / (key + ".json"))
            result = archive.evaluate(program, TEST)
            outcomes = {str(s): archive.cache[key, s]["success"] for s in TEST}
            write_json(folder / "test" / (key + ".json"), dict(result, key=key, outcomes=outcomes))
            print(name, key, result["successes"], "/", len(TEST), flush=True)


def freeze(root):
    plan = {}
    for name in TASKS:
        folder = root / name
        plan[name] = {"start": program_id(read_json(folder / "config.json")["initial"])}
        for mode in MODES:
            for seed in REPEATS:
                run = f"{mode}-{seed}"
                result = read_json(folder / run / "selection.json")
                key = program_id(read_json(folder / run / "best_program.json"))
                if result["winner"]["key"] != key or result["mutations"] != 4 * ROUNDS:
                    raise ValueError(f"Incomplete run {run}")
                plan[name][run] = key
    path = root / "frozen.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError("Control selection changed")
    write_json(path, plan)
    return plan


def report(root):
    rows = []
    for name, keys in freeze(root).items():
        folder = root / name
        for run, key in keys.items():
            if run == "start":
                continue
            selection = read_json(folder / run / "selection.json")
            result = read_json(folder / "test" / (key + ".json"))
            rows.append(dict(task=name, mode=selection["mode"], seed=selection["seed"],
                             key=key, choices=" ".join(selection["choices"]),
                             mutations=selection["mutations"], llm_calls=0,
                             test=result["successes"], total=len(TEST)))
    with (root / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/control"))
    parser.add_argument("--reuse", type=Path, help="Reuse identical program/scene pairs from this series")
    args = parser.parse_args()
    root = args.out
    for name in TASKS:
        folder = root / name
        config = dict(protocol(load_task(name)), modes=list(MODES), selector="uniform",
                      reuse=args.reuse is not None)
        path = folder / "config.json"
        if path.exists() and read_json(path) != config:
            raise ValueError("Choose a new directory for the control")
        (folder / "test").mkdir(parents=True, exist_ok=True)
        write_json(path, config)
    for name in TASKS:
        stage(root, name, False, args.reuse)
    freeze(root)
    for name in TASKS:
        stage(root, name, True, args.reuse)
    report(root)


if __name__ == "__main__":
    main()
