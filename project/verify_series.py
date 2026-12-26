"""Cross-check the archived trials, model responses, and episode-level results without a GPU."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

from evolve.spec import encode, load_task, read_json, validate_program


def key(p):
    return hashlib.sha256(encode(p).encode()).hexdigest()[:20]


def control_menu(menu, mode, tried, failures):
    """Восстановить допустимые параметры по журналу предыдущего лидера."""
    available = [k for k in menu if k not in tried]
    if mode == "focused" and failures:
        block = Counter(f["block"] for f in failures).most_common(1)[0][0]
        if block == "pull" and any(f.get("cube_travel_toward_robot_m", 1) < 0.025 for f in failures):
            block = "position_hook"
        local = [k for k in available if menu[k][0] == block]
        return local or available
    return available


def verify(root, reuse=None):
    if not __debug__:
        raise RuntimeError("Run without -O so that verification checks are enabled")
    plan = read_json(root / "frozen.json")
    with (root / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert set(plan) == {row["task"] for row in rows} == {"peg_insertion", "pull_tool"}
    for task, chosen in plan.items():
        d = root / task
        cfg = read_json(d / "config.json")
        control = cfg.get("selector") == "uniform"
        task_obj = load_task(task if control else d / "task.json")
        if control and cfg["reuse"]:
            if reuse is None:
                raise ValueError("Supply the source series as the second argument")
            source = read_json(reuse / task / "config.json")
            for field in ("task", "menu", "initial", "search", "validation", "test", "rounds", "seeds"):
                assert cfg[field] == source[field]
        splits = [cfg["search"], cfg["validation"], cfg["test"]]
        assert len(set(sum(splits, []))) == sum(map(len, splits))
        episodes = {}
        log = d / "episodes.jsonl"
        for record in map(json.loads, log.read_text().splitlines() if log.exists() else []):
            k, ep = record["key"], record["episode"]
            index = k, ep["seed"]
            assert index not in episodes
            episodes[index] = ep["success"]
        programs = {p.stem: validate_program(task_obj, read_json(p)) for p in (d / "programs").glob("*.json")}
        assert all(key(value) == k for k, value in programs.items())
        count = len(episodes)
        if control:
            test_keys = set(chosen.values())
            if cfg["reuse"]:
                for line in (reuse / task / "episodes.jsonl").read_text().splitlines():
                    rec = json.loads(line)
                    k, ep = rec["key"], rec["episode"]
                    if k in programs and (ep["seed"] not in cfg["test"] or k in test_keys):
                        index = k, ep["seed"]
                        assert index not in episodes
                        episodes[index] = ep["success"]
        else:
            assert key(read_json(d / "best_program.json")) == chosen["key"]
            test_keys = set(chosen["keys"] + [chosen["start"]])
        assert key(cfg["initial"]) == chosen["start"]
        assert set(k for k, s in episodes if s in cfg["test"]) == test_keys
        for k in test_keys:
            result = read_json(d / "test" / (k + ".json"))
            assert result["outcomes"] == {str(s): episodes[k, s] for s in cfg["test"]}
            assert sum(result["outcomes"].values()) == result["successes"]
        relevant = [row for row in rows if row["task"] == task]
        modes = cfg["modes"] + (["contact"] if not control and task == "peg_insertion" else [])
        assert len(relevant) == len(modes) * len(cfg["seeds"])
        expected_runs = {(mode, seed) for mode in modes for seed in cfg["seeds"]}
        assert {(r["mode"], int(r["seed"])) for r in relevant} == expected_runs
        for row in relevant:
            run = d / (row["mode"] + "-" + row["seed"])
            trials, leaders = read_json(run / "trials.json"), read_json(run / "leaders.json")
            assert len(trials) == 13 and len(set(t["key"] for t in trials)) == 13
            assert len(leaders) == 4 and len(list(run.glob("call-*.json"))) == 3
            assert all(t["score"]["successes"] == sum(episodes[t["key"], s] for s in cfg["search"]) for t in trials)
            assert all(t["validation"]["successes"] == sum(episodes[t["key"], s] for s in cfg["validation"]) for t in leaders)
            assert trials[0]["key"] == chosen["start"]
            for i, leader in enumerate(leaders):
                current = max(trials[:4*i+1], key=lambda t: (t["score"]["successes"], t["score"]["progress"]))
                assert current["key"] == leader["key"] and current["score"] == leader["score"]
            choices = []
            rng = random.Random(int(row["seed"]))
            for i in range(1, 4):
                call = read_json(run / f"call-{i}.json")
                name = json.loads(call["text"])
                assert name in call["eligible"] and name not in choices
                if control:
                    names = control_menu(cfg["menu"], row["mode"], choices, leaders[i-1]["score"]["failures"])
                    rng.shuffle(names)
                    assert call["eligible"] == names and call["seed"] == rng.randrange(2**31)
                    assert call["selector"] == "uniform" and random.Random(call["seed"]).choice(names) == name
                choices.append(name)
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
            selection = read_json(run / "selection.json")
            assert selection["winner"] == max(leaders, key=rank)
            assert choices == selection["choices"]
            assert int(row["test"]) == sum(episodes[row["key"], s] for s in cfg["test"])
            assert int(row["total"]) == len(cfg["test"]) and int(row["mutations"]) == 12
            if control:
                assert chosen[run.name] == row["key"] and int(row["llm_calls"]) == 0
                assert choices == row["choices"].split()
            else:
                pairs = [(episodes[chosen["start"], s], episodes[row["key"], s]) for s in cfg["test"]]
                assert int(row["start"]) == sum(a for a, b in pairs)
                assert int(row["gains"]) == pairs.count((False, True))
                assert int(row["losses"]) == pairs.count((True, False))
        print(task, len(relevant), "runs verified,", count, "new episodes" if control else "unique episodes")


if __name__ == "__main__":
    verify(Path(sys.argv[1] if len(sys.argv)>1 else "series"), Path(sys.argv[2]) if len(sys.argv)>2 else None)
