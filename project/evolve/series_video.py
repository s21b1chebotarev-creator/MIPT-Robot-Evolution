"""Record separate matched replays after every test program has been frozen."""
import argparse
from pathlib import Path

from .evaluate import Evaluator
from .series import TASKS, TEST, append, records
from .spec import load_task, read_json


def record(root, name):
    task_dir = root / name
    frozen = read_json(root / "frozen.json")[name]
    start, selected = [read_json(task_dir / "test" / (frozen[k] + ".json"))["outcomes"]
                       for k in ("start", "key")]
    # Показываем первое улучшение, регрессию и примеры остальных исходов.
    examples = []
    for initial, final in [(False, True), (True, False), (False, False), (True, True)]:
        matches = [s for s in TEST if (start[str(s)], selected[str(s)]) == (initial, final)]
        if matches:
            examples.append(matches[0])
    out = task_dir / "videos"
    out.mkdir(exist_ok=True)
    index = out / "index.jsonl"
    complete = {r["file"] for r in records(index)}
    with Evaluator(load_task(task_dir / "task.json"), video=True) as ev:
        for seed in examples:
            for label in (("start", "key") if frozen["start"] != frozen["key"] else ("key",)):
                key = frozen[label]
                file = f"{seed}-{'selected' if label == 'key' else 'initial'}.mp4"
                if file in complete:
                    continue
                program = read_json(task_dir / "programs" / (key + ".json"))
                episode = ev.episode(program, seed, out / file)
                append(index, dict(file=file, seed=seed, key=key, success=episode["success"],
                                   steps=episode["steps"], test_success=(selected if label == "key" else start)[str(seed)]))
                print(name, file, episode["success"], episode["steps"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--out", type=Path, default=Path("series"))
    args = parser.parse_args()
    record(args.out, args.task)
