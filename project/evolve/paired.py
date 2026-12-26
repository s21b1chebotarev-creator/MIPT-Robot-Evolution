"""Re-select a validated candidate and score a frozen pair on fresh scenes."""

import argparse
import json
from pathlib import Path
import time

from .evaluate import Evaluator, summary
from .search import RunLog, validation_rank
from .spec import load_task, read_json, validate_program


def select(candidates, records):
    # При полной ничьей по валидации учитываем долю успехов поиска, затем старшинство.
    def key(record):
        return validation_rank(record, candidates, "search")
    return max(records, key=key)["id"]


def read_lines(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def record_examples(evaluator, log, initial, winner, selected, seeds):
    for seed in seeds:
        for label, p in ([("initial", initial)] if selected else []) + [("selected", winner)]:
            name = f"{label}-{seed}.mp4"
            replay = evaluator.episode(p, seed, log.directory / name)
            log.append("videos.jsonl", {"file": name, "seed": seed, "success": replay["success"],
                                         "steps": replay["steps"]})


def evaluate_pair(source, output, seeds, video):
    config = read_json(source / "config.json")
    used = set(config["search_seeds"] + config["validation_seeds"] + config["test_seeds"])
    if used.intersection(seeds):
        raise ValueError("Fresh seeds must be disjoint from all original splits")
    task = load_task(source / "task.json")
    candidates = {c["id"]: c for c in read_lines(source / "candidates.jsonl")}
    validated = [{"id": r["candidate"], "score": summary(r["episodes"], task.checks)}
                 for r in read_lines(source / "episodes.jsonl") if r["role"] == "validation"]
    selected = select(candidates, validated)
    initial = validate_program(task, candidates[0]["program"])
    winner = validate_program(task, candidates[selected]["program"])
    log = RunLog(output)
    log.save("task.json", read_json(source / "task.json"))
    log.save("best_program.json", winner)
    log.save("initial_program.json", initial)
    log.save("selection.json", {"source": source.name, "selected": selected, "seeds": seeds,
                                "original": read_json(source / "summary.json")["winning_candidate"]})
    started = time.perf_counter()
    before, after = [], []
    with Evaluator(task, video=video) as evaluator:
        for i, seed in enumerate(seeds):
            # Чередуем порядок. Идентичную программу исполняем один раз.
            programs = [initial, winner] if selected else [initial]
            if i % 2:
                programs.reverse()
            episodes = [evaluator.episode(p, seed) for p in programs]
            if i % 2:
                episodes.reverse()
            before.append(episodes[0])
            after.append(episodes[-1])
            log.append("pairs.jsonl", {"seed": seed, "initial": episodes[0], "selected": episodes[-1]})
        result = {
            "task": task.name, "candidate": selected, "initial": summary(before, task.checks),
            "selected": summary(after, task.checks), "episodes": len(seeds) * (2 if selected else 1),
            "gains": [a["seed"] for a, b in zip(before, after) if not a["success"] and b["success"]],
            "losses": [a["seed"] for a, b in zip(before, after) if a["success"] and not b["success"]],
            "duration_s": round(time.perf_counter() - started, 2),
        }
        log.save("paired.json", result)
        print(f"{task.name} #{selected}: {result['initial']['successes']} -> "
              f"{result['selected']['successes']} / {len(seeds)}", flush=True)
        if video:
            # Иллюстрации снимаем после теста. У повтора может отличаться исход.
            examples = [next((e for e in after if e["success"] == ok and e["steps"]), None)
                        for ok in (True, False)]
            seeds_to_record = result["gains"][:1] + result["losses"][:1]
            seeds_to_record.extend(e["seed"] for e in examples if e)
            record_examples(evaluator, log, initial, winner, selected, dict.fromkeys(seeds_to_record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    evaluate_pair(args.source, args.output, list(range(600, 620)), args.video)
