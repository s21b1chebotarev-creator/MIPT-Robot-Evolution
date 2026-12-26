"""Cross-check the archived trials, model responses, and episode-level results without a GPU."""
import csv
import hashlib
import json
from pathlib import Path
import sys
from evolve.spec import encode, load_task, read_json, validate_program


def key(p):
    return hashlib.sha256(encode(p).encode()).hexdigest()[:20]


def verify(root):
    plan = read_json(root / "frozen.json")
    with (root / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    for task, chosen in plan.items():
        d = root / task
        cfg = read_json(d / "config.json")
        task_obj = load_task(d / "task.json")
        splits = [cfg["search"], cfg["validation"], cfg["test"]]
        assert len(set(sum(splits, []))) == sum(map(len, splits))
        episodes = {}
        for record in map(json.loads, (d / "episodes.jsonl").open()):
            k, ep = record["key"], record["episode"]
            index = k, ep["seed"]
            assert index not in episodes
            episodes[index] = ep["success"]
        programs = {p.stem: validate_program(task_obj, read_json(p)) for p in (d / "programs").glob("*.json")}
        assert all(key(value) == k for k, value in programs.items())
        assert key(read_json(d / "best_program.json")) == chosen["key"]
        assert key(cfg["initial"]) == chosen["start"]
        assert set(k for k, s in episodes if s in cfg["test"]) == set(chosen["keys"] + [chosen["start"]])
        for k in set(chosen["keys"] + [chosen["start"]]):
            result = read_json(d / "test" / (k + ".json"))
            assert result["outcomes"] == {str(s): episodes[k, s] for s in cfg["test"]}
            assert sum(result["outcomes"].values()) == result["successes"]
        relevant = [row for row in rows if row["task"] == task]
        modes = cfg["modes"] + (["contact"] if task == "peg_insertion" else [])
        assert len(relevant) == len(modes) * len(cfg["seeds"])
        for row in relevant:
            run = d / (row["mode"] + "-" + row["seed"])
            trials, leaders = read_json(run / "trials.json"), read_json(run / "leaders.json")
            assert len(trials) == 13 and len(set(t["key"] for t in trials)) == 13
            assert len(leaders) == 4 and len(list(run.glob("call-*.json"))) == 3
            assert all(t["score"]["successes"] == sum(episodes[t["key"], s] for s in cfg["search"]) for t in trials)
            assert all(t["validation"]["successes"] == sum(episodes[t["key"], s] for s in cfg["validation"]) for t in leaders)
            for i in range(1, 4):
                call = read_json(run / f"call-{i}.json")
                name = json.loads(call["text"])
                assert name in call["eligible"]
                block, indexes, field, values = cfg["menu"][name]
                parent = leaders[i-1]
                for t, value in zip(trials[4*i-3:4*i+1], values):
                    assert t["parent"] == parent["id"] and t["changes_mm"][name] == value
                    expected = json.loads(encode(programs[parent["key"]]))
                    for ix in indexes:
                        cmd = expected[block][ix]
                        if isinstance(field, int):
                            cmd["offset"][field] = round(cmd["offset"][field]+value/1000, 6)
                        else:
                            cmd[field] = value
                    assert expected == programs[t["key"]]
            def rank(t):
                return (t["validation"]["successes"], t["validation"]["progress"],
                        t["score"]["successes"], t["score"]["progress"], -t["id"])
            assert max(leaders, key=rank)["key"] == row["key"] == key(read_json(run / "best_program.json"))
            assert int(row["test"]) == sum(episodes[row["key"], s] for s in cfg["test"])
            assert int(row["test"]) - int(row["start"]) == int(row["gains"]) - int(row["losses"])
        print(task, len(relevant), "runs verified,", len(episodes), "unique episodes")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv)>1 else "series"))
