"""Freeze benchmark selections and evaluate untouched scenes once per unique program."""
import argparse
import csv
from pathlib import Path
import time

from .series import (Archive, MODES, REPEATS, ROUNDS, SEARCH, TASKS, TEST, VALIDATION,
                     program_id, quality, write_json)
from .spec import load_task, read_json
from .evaluate import Evaluator


def candidates(root, task):
    entries = []
    modes = MODES + ("contact",) if task == "peg_insertion" else MODES
    for mode in modes:
        for seed in REPEATS:
            folder = root / task / f"{mode}-{seed}"
            result = read_json(folder / "selection.json")
            program = read_json(folder / "best_program.json")
            if result["mutations"] != 4 * ROUNDS or program_id(program) != result["winner"]["key"]:
                raise ValueError(f"Incomplete search in {folder}")
            entries.append(result)
    return entries


def priority(entry):
    winner = entry["winner"]
    return quality(winner["validation"]), quality(winner["score"]), -winner["id"]


def freeze(root):
    # Режим и повтор для демонстрации выбираются строго до оценки на тесте.
    plan = {}
    for task in TASKS:
        entries = candidates(root, task)
        best = max(entries, key=priority)
        plan[task] = {"mode": best["mode"], "seed": best["seed"], "key": best["winner"]["key"],
                      "keys": [e["winner"]["key"] for e in entries],
                      "start": program_id(read_json(root / task / "config.json")["initial"])}
    path = root / "frozen.json"
    if path.exists() and read_json(path) != plan:
        raise ValueError("Selected programs changed after freezing")
    for task in TASKS:
        folder = root / task
        write_json(folder / "best_program.json", read_json(folder / "programs" / (plan[task]["key"] + ".json")))
    write_json(path, plan)
    return plan


def evaluate(root, task_name):
    plan = freeze(root)[task_name]
    folder = root / task_name
    task = load_task(folder / "task.json")
    with Evaluator(task) as ev:
        archive = Archive(folder, ev)
        for key in dict.fromkeys([plan["start"], plan["key"], *plan["keys"]]):
            start = time.monotonic()
            program = read_json(folder / "programs" / (key + ".json"))
            result = archive.evaluate(program, TEST)
            print(task_name, key, result["successes"], "/", len(TEST), round(time.monotonic()-start, 1), flush=True)
            out = folder / "test"
            out.mkdir(exist_ok=True)
            write_json(out / (key + ".json"), dict(result, key=key, outcomes={
                str(seed): archive.cache[key, seed]["success"] for seed in TEST}))


def report(root):
    plan = read_json(root / "frozen.json")
    rows = []
    for task in TASKS:
        folder = root / task
        initial = read_json(folder / "test" / (plan[task]["start"] + ".json"))
        for entry in candidates(root, task):
            winner = entry["winner"]
            test = read_json(folder / "test" / (winner["key"] + ".json"))
            gains = sum(ok and not initial["outcomes"][s] for s, ok in test["outcomes"].items())
            losses = sum(not ok and initial["outcomes"][s] for s, ok in test["outcomes"].items())
            rows.append(dict(task=task, mode=entry["mode"], seed=entry["seed"], key=winner["key"],
                             candidate=winner["id"], search=winner["score"]["successes"],
                             validation=winner["validation"]["successes"], start=initial["successes"],
                             test=test["successes"], total=len(TEST), gains=gains, losses=losses,
                             mutations=entry["mutations"], calls=len(entry["choices"]),
                             tokens=entry["input_tokens"] + entry["output_tokens"],
                             episode_requests=(1 + entry["mutations"])*len(SEARCH) + (1 + ROUNDS)*len(VALIDATION),
                             new_episodes=entry["new_episodes"], elapsed_s=entry["elapsed_s"]))
    with (root / "results.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=(*TASKS, "freeze", "report"))
    parser.add_argument("--out", type=Path, default=Path("series"))
    args = parser.parse_args()
    if args.action == "report":
        report(args.out)
    elif args.action == "freeze":
        freeze(args.out)
    else:
        evaluate(args.out, args.action)
