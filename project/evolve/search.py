"""Budgeted evolution, ablations, validation, and separate held-out evaluation."""

from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import random
import time

from .evaluate import Evaluator, summary
from .mutator import geometry_request, initialize_program, prompt_for, shift_patch
from .spec import apply_patch, encode, validate_program


MODES = ("baseline", "diagnosis", "focused")


class RunLog:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)

    def append(self, filename, record):
        with (self.directory / filename).open("a", encoding="utf-8") as handle:
            handle.write(encode(record) + "\n")

    def save(self, filename, record):
        path = self.directory / filename
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)


def choose_diagnosis(score, blocks, turn):
    failures = score["failures"]
    if not failures:
        return {"block": blocks[turn % len(blocks)], "detail": "No failed episode. Try improving robustness."}
    # Ищем этап, на котором чаще всего случался первый сбой.
    counts = Counter(record["block"] for record in failures)
    # При равенстве предпочитаем этап с измеренным отклонением при укладке.
    measured = {record["block"] for record in failures if
                "release_offset_from_green_xy_m" in record or "release_offset_across_supports_m" in record}
    block = max(blocks, key=lambda name: (counts[name], name in measured))
    example = next(record for record in failures if record["block"] == block)
    # Крюк мог промахнуться раньше, чем камера заметила отсутствие движения.
    if ("position_hook" in blocks and block == "pull"
            and example.get("cube_travel_toward_robot_m", 1) < 0.025):
        example = example | {"block": "position_hook", "observed_at": "pull",
                             "detail": "Cube barely moved. Check clearance beyond the cube (+X) as the hook descends."}
    return example | {"episodes_reporting_this_block": counts[block]}


def rank(candidate):
    score = candidate["score"]
    # При одинаковом успехе и прогрессе сохраняем более точную укладку.
    error = score.get("mean_placement_error_m", float("inf"))
    return score["success_rate"], score["progress"], -error, -candidate["id"]


def validation_rank(record, candidates, tie_break):
    # Поиск влияет только на ничью по всем валидационным метрикам.
    key = rank(record)
    if tie_break == "search":
        return (*key[:-1], candidates[record["id"]]["score"]["success_rate"], key[-1])
    return key


def prepare_initial(task, provider, search_seed, calls, log):
    log.save("status.json", {"status": "generating_initial_program"})
    started = time.perf_counter()
    try:
        initial = initialize_program(
            task, provider, search_seed, calls,
            lambda event: log.append("initialization.jsonl", event),
        )
    except RuntimeError as error:
        log.save("status.json", {"status": "initialization_failed", "error": str(error)})
        raise RuntimeError(f"{error}. See {log.directory}/initialization.jsonl") from error
    initial["duration_s"] = round(time.perf_counter() - started, 3)
    log.save("initialization.json", initial)
    return initial


def run(task, initial_program, provider, config, directory, shared_initial=None):
    log = RunLog(directory)
    task_snapshot = asdict(task)
    task_snapshot.pop("default_program")
    log.save("config.json", config | {"packages": {
        package: version(package) for package in ("mani_skill", "sapien", "torch", "numpy")
    }})
    log.save("task.json", task_snapshot)
    started = time.perf_counter()
    # Повтор сравнения может использовать общий сгенерированный старт.
    initial = shared_initial
    if initial is None and initial_program is None:
        print(f"{task.name} {config['mode']}: generating initial program", flush=True)
        initial = prepare_initial(task, provider, config["search_seed"], config["calls"], log)
    if initial is not None:
        initial_program = initial["program"]
        log.save("initialization.json", initial | {"shared": shared_initial is not None})
    validate_program(task, initial_program)
    log.save("status.json", {"status": "running"})
    blocks = list(task.checks)
    rng = random.Random(config["search_seed"])
    trials, validations, search_episodes, validation_episodes = [], [], 0, 0
    by_id = {}

    def selection_key(record):
        return validation_rank(record, by_id, config.get("tie_break", "earliest"))
    rejected_edits = {}
    history = {}
    # Первичная генерация расходует часть общего бюджета вызовов.
    initial_calls = initial["attempts"] if initial is not None else 0
    mutation_budget = config["calls"] - initial_calls
    totals = {
        "attempts": initial_calls, "initial_attempts": initial_calls,
        "mutation_attempts": 0, "valid": 0,
        **{field: initial[field] if initial is not None else 0
           for field in ("input_tokens", "output_tokens", "model_duration_s")},
    }

    record_videos = config.get("record_videos", False)
    search_video_seed = None
    if record_videos:
        print(f"{task.name} {config['mode']}: recording videos in {log.directory / 'videos'}", flush=True)
    with Evaluator(task, video=record_videos) as evaluator:
        def score(candidate, role, seeds, step):
            nonlocal search_video_seed
            if record_videos and role in ("search", "test"):
                kind = "candidate" if role == "search" else "final-winner"
                fixed_seed = search_video_seed if role == "search" else None
                video_directory = log.directory / "videos"
                temporary = video_directory / f"{kind}-{candidate['id']:04d}.tmp.mp4"
                episodes = []
                recorded = None
                try:
                    for seed in seeds:
                        # Для сравнения закрепляем первую сцену, где стартовая программа сделала ход.
                        capture = recorded is None or recorded["steps"] == 0
                        if fixed_seed is not None:
                            capture = seed == fixed_seed
                        episode = evaluator.episode(candidate["program"], seed, temporary if capture else None)
                        episodes.append(episode)
                        if capture:
                            recorded = episode
                    relative = Path("videos") / f"{kind}-{candidate['id']:04d}-seed-{recorded['seed']}.mp4"
                    temporary.replace(log.directory / relative)
                finally:
                    temporary.unlink(missing_ok=True)
                if role == "search":
                    search_video_seed = recorded["seed"]
                log.append("videos/index.jsonl", {
                    "file": relative.as_posix(), "role": role, "iteration": step, "candidate": candidate["id"],
                    "seed": recorded["seed"], "success": recorded["success"], "steps": recorded["steps"],
                })
            else:
                episodes = evaluator.run(candidate["program"], seeds)
            result = summary(episodes, blocks)
            log.append("episodes.jsonl", {"role": role, "iteration": step, "candidate": candidate["id"], "episodes": episodes})
            return result

        def evaluate_candidate(program, candidate_id, parent):
            nonlocal search_episodes
            candidate = {"id": candidate_id, "parent": parent, "program": program}
            candidate["score"] = score(candidate, "search", config["search_seeds"], candidate_id)
            search_episodes += len(config["search_seeds"])
            trials.append(candidate)
            by_id[candidate_id] = candidate
            log.append("candidates.jsonl", candidate)

        def validate(step):
            nonlocal validation_episodes
            # На валидацию отправляем лидера по поисковым сценам.
            candidate = max(trials, key=rank)
            result = score(candidate, "validation", config["validation_seeds"], step)
            validation_episodes += len(config["validation_seeds"])
            validations.append({"iteration": step, "id": candidate["id"], "score": result})
            best = max(validations, key=selection_key)
            log.append("curve.jsonl", {
                "iteration": step, "search_episodes": search_episodes,
                "validation_episodes": validation_episodes, "simulator_episodes": search_episodes + validation_episodes,
                "model_calls": totals["attempts"], "best_validation_success": best["score"]["success_rate"],
                "best_id": best["id"],
            })

        # Кандидат 0 задаёт исходный результат для сравнения.
        evaluate_candidate(initial_program, 0, None)
        validate(0)
        print(
            f"{task.name} {config['mode']}: initial search success "
            f"{trials[0]['score']['successes']}/{trials[0]['score']['total']}",
            flush=True,
        )
        for iteration in range(1, mutation_budget + 1):
            # Выбираем лучшего из двух случайных кандидатов в архиве.
            parent = max(rng.sample(trials, min(2, len(trials))), key=rank)
            seed = rng.randrange(2**31)
            # Три режима отличаются обратной связью и областью правки.
            diagnosis = None if config["mode"] == "baseline" else choose_diagnosis(parent["score"], blocks, iteration)
            allowed = [diagnosis["block"]] if config["mode"] == "focused" else blocks
            edit_context = (parent["id"], tuple(allowed))
            schema = None
            if task.scene in ("peg", "tool") and config["provider"] == "ollama":
                prompt, schema = geometry_request(task, parent["program"], parent["score"], diagnosis,
                                                  allowed, history.get(parent["id"]))
            else:
                prompt = prompt_for(task, parent["program"], parent["score"], diagnosis, allowed,
                                    feedback=rejected_edits.get(edit_context))
            event = {"iteration": iteration, "parent": parent["id"], "seed": seed, "allowed": allowed, "prompt": prompt}
            totals["attempts"] += 1
            totals["mutation_attempts"] += 1
            try:
                if schema:
                    event["schema"] = schema
                    generated = provider.generate(prompt, seed, format_spec=schema, max_tokens=64)
                else:
                    generated = provider.generate(prompt, seed, parent["program"], allowed)
            except (OSError, ValueError, RuntimeError) as error:
                log.append("mutations.jsonl", event | {"error": str(error), "status": "provider_error"})
                log.save("status.json", {"status": "provider_error", "iteration": iteration, "error": str(error)})
                raise RuntimeError(f"Mutation provider failed. See {log.directory}/status.json: {error}") from error
            event |= generated
            totals["input_tokens"] += generated["input_tokens"] or 0
            totals["output_tokens"] += generated["output_tokens"] or 0
            totals["model_duration_s"] += generated["duration_s"]
            # Проверяем ответ до того, как тратить эпизоды симуляции.
            try:
                edit = json.loads(generated["text"])
                if schema:
                    event["edit"] = shift_patch(parent["program"], edit, schema)
                    history.setdefault(parent["id"], []).append(edit)
                    edit = event["edit"]
                program = apply_patch(task, parent["program"], edit, allowed)
                if schema and any(t["program"] == program for t in trials):
                    raise ValueError("Candidate already evaluated")
            except ValueError as error:
                rejected_edits[edit_context] = str(error)
                log.append("mutations.jsonl", event | {"error": str(error), "status": "rejected"})
            else:
                rejected_edits.pop(edit_context, None)
                totals["valid"] += 1
                log.append("mutations.jsonl", event | {"status": "accepted"})
                evaluate_candidate(program, iteration, parent["id"])
            if iteration % config["validate_every"] == 0 or iteration == mutation_budget:
                validate(iteration)
            print(
                f"{task.name} {config['mode']}: mutation {iteration}/{mutation_budget}, "
                f"accepted={totals['valid']}, episodes={search_episodes + validation_episodes}",
                flush=True,
            )

        # Победителя выбираем до запуска на финальных сценах.
        selection = max(validations, key=selection_key)
        winner = next(candidate for candidate in trials if candidate["id"] == selection["id"])
        log.save("best_program.json", winner["program"])
        test_result = score(winner, "test", config["test_seeds"], mutation_budget)
        # После фиксации победителя проверяем старт на тех же сценах.
        initial_test = test_result if winner["id"] == 0 else score(
            trials[0], "initial_test", config["test_seeds"], mutation_budget
        )
        result = {
            "task": task.name, "mode": config["mode"], "provider": config["provider"],
            "initial_source": "model" if initial is not None else "file",
            "search_seed": config["search_seed"], "winning_candidate": winner["id"],
            "baseline_seed_program": trials[0]["score"], "winner_search": winner["score"],
            "validation": selection["score"],
            "test": test_result, "initial_test": initial_test,
            "extra_initial_test_episodes": 0 if winner["id"] == 0 else len(config["test_seeds"]),
            "search_episodes": search_episodes,
            "validation_episodes": validation_episodes, "final_episodes": len(config["test_seeds"]),
            "duration_s": round(time.perf_counter() - started, 2),
            "shared_initial_duration_s": shared_initial["duration_s"] if shared_initial is not None else 0,
            **totals,
        }
        log.save("summary.json", result)
        log.save("status.json", {"status": "complete"})
        return result
