"""Command-line entry points for evaluation, search, and comparison."""

import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from .mutator import Heuristic, Ollama
from .spec import load_task, read_json, validate_program


def seeds(value):
    try:
        parsed = [int(seed) for seed in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected comma-separated integer seeds") from error
    if not parsed or len(set(parsed)) != len(parsed) or any(seed < 0 for seed in parsed):
        raise argparse.ArgumentTypeError("Seeds must be unique nonnegative integers")
    return parsed


def model_options(parser):
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct"))
    parser.add_argument("--ollama-url")
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--ollama-gpu", action="store_true", help="Allow Ollama to use a GPU")


def search_options(parser, output_required=True):
    parser.add_argument("--provider", choices=["ollama", "heuristic"], default="ollama")
    model_options(parser)
    parser.add_argument("--calls", type=int, default=12, help="Budget of model calls")
    parser.add_argument("--validate-every", type=int, default=4)
    parser.add_argument("--tie-break", choices=("earliest", "search"), default="earliest",
                        help="Use search success to break exact validation ties before candidate ID")
    parser.add_argument("--search-seeds", type=seeds, default=[100, 101, 102, 103])
    parser.add_argument("--validation-seeds", type=seeds, default=list(range(200, 208)))
    parser.add_argument("--test-seeds", type=seeds, default=list(range(300, 320)))
    parser.add_argument("--record-videos", action=argparse.BooleanOptionalAction, default=False,
                        help="Save one MP4 per candidate and one from the final test")
    parser.add_argument("--output", type=Path, required=output_required)


def provider_for(args):
    if getattr(args, "provider", "ollama") == "heuristic":
        return Heuristic()
    return Ollama(args.model, args.timeout, not args.ollama_gpu, args.ollama_url)


def run_search(args, task, mode, seed, output, provider, shared_initial=None):
    from .search import run

    # По умолчанию берём готовую программу для выбранной задачи.
    program_path = getattr(args, "program", None)
    if program_path is None and not args.generate_start:
        program_path = task.default_program
    initial = read_json(program_path) if program_path is not None else None
    config = {
        "task": task.name, "env_id": task.env_id, "mode": mode, "search_seed": seed,
        "provider": args.provider, "model": args.model if args.provider == "ollama" else None,
        "ollama_cpu_only": not args.ollama_gpu if args.provider == "ollama" else None,
        "initial_source": "file" if initial is not None else "model",
        "calls": args.calls, "validate_every": args.validate_every,
        "tie_break": args.tie_break,
        "search_seeds": args.search_seeds, "validation_seeds": args.validation_seeds, "test_seeds": args.test_seeds,
        "record_videos": args.record_videos,
    }
    result = run(task, initial, provider, config, output, shared_initial=shared_initial)
    start_score = result["baseline_seed_program"]
    winner_score = result["winner_search"]
    print(
        f"{task.name} {mode} seed={seed} winner={result['winning_candidate']} "
        f"search={start_score['successes']}/{start_score['total']}->{winner_score['successes']}/{winner_score['total']} "
        f"test={result['initial_test']['successes']}/{result['initial_test']['total']}->"
        f"{result['test']['successes']}/{result['test']['total']} "
        f"valid_mutations={result['valid']}/{result['mutation_attempts']} output={output}",
        flush=True,
    )


def main():
    # Python запускает main() при вызове python -m evolve.
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate a saved program")
    evaluate.add_argument("--task")
    saved = evaluate.add_mutually_exclusive_group()
    saved.add_argument("--program", type=Path)
    saved.add_argument("--run", type=Path, help="Replay the selected program from a completed search")
    evaluate.add_argument("--seeds", type=seeds, default=[0])
    evaluate.add_argument("--video", type=Path, help="Record MP4 when evaluating one seed")
    search = commands.add_parser("search", help="Run one evolutionary search")
    search.add_argument("--task", default="stack_cube", help="ManiSkill environment ID or task alias")
    search.add_argument("--goal", help="Describe the requested behavior in natural language")
    start = search.add_mutually_exclusive_group()
    start.add_argument("--program", type=Path, help="Use a saved candidate as the initial program")
    start.add_argument("--manual-start", action="store_true", help="Use the bundled starter (default)")
    start.add_argument("--generate-start", action="store_true", help="Generate the initial program instead of loading it")
    search.add_argument("--mode", choices=["baseline", "diagnosis", "focused"], default="focused")
    search.add_argument("--search-seed", type=int, default=11)
    search_options(search, output_required=False)
    search.set_defaults(record_videos=True)
    comparison = commands.add_parser("compare", help="Compare the three modes at equal budgets")
    comparison.add_argument("--tasks", nargs="+", default=["peg_insertion", "pull_tool"])
    comparison.add_argument("--repeats", type=seeds, default=[11])
    comparison_start = comparison.add_mutually_exclusive_group()
    comparison_start.add_argument("--manual-start", action="store_true", help="Use the bundled starters (default)")
    comparison_start.add_argument("--generate-start", action="store_true", help="Generate one shared starter per task and repeat")
    search_options(comparison)
    report = commands.add_parser("report", help="Generate CSV results and a learning curve")
    report.add_argument("directory", type=Path)
    probe = commands.add_parser("probe", help="Check actual generation from the local model")
    model_options(probe)
    args = parser.parse_args()

    if args.command == "probe":
        answer = provider_for(args).generate('Return exactly this JSON: {"ok": true}', 11)
        if json.loads(answer["text"]) != {"ok": True}:
            raise ValueError(f"Unexpected test response: {answer['text']}")
        print(json.dumps(answer, ensure_ascii=False), flush=True)
        return
    if args.command == "report":
        from .report import create_report

        create_report(args.directory)
        return
    if args.command == "evaluate":
        from .evaluate import Evaluator, summary

        if args.video and len(args.seeds) != 1:
            parser.error("--video requires one seed")
        if args.run is not None:
            # Папка прогона содержит описание задачи и найденную программу.
            if args.task is not None:
                parser.error("--run already supplies the task")
            snapshot = args.run / "task.json"
            task = load_task(snapshot if snapshot.is_file() else read_json(args.run / "config.json")["task"])
            program_path = args.run / "best_program.json"
        else:
            task = load_task(args.task or "stack_cube")
            program_path = args.program or task.default_program
        program = validate_program(task, read_json(program_path))
        with Evaluator(task, video=bool(args.video)) as evaluator:
            episodes = [evaluator.episode(program, seed, args.video) for seed in args.seeds]
        print(json.dumps({"score": summary(episodes, task.checks), "episodes": episodes}, indent=2))
        return

    # Сцены для поиска, выбора победителя и финальной оценки должны различаться.
    splits = [args.search_seeds, args.validation_seeds, args.test_seeds]
    if sum(map(len, splits)) != len({seed for split in splits for seed in split}):
        parser.error("Search, validation and test seeds must be disjoint")
    if args.calls < 1 or args.validate_every < 1 or args.timeout <= 0:
        parser.error("Calls, validation frequency and timeout must be positive")
    if args.generate_start and args.provider != "ollama":
        parser.error("--generate-start requires the ollama provider")
    provider = provider_for(args)
    if args.command == "search":
        # ID выбирает среду, а текст цели передаётся модели.
        task = load_task(args.task)
        if args.goal is not None:
            if not args.goal.strip():
                parser.error("--goal must contain a task description")
            task = replace(task, goal=args.goal.strip())
        output = args.output or Path("runs") / (
            f"{task.name}-{args.mode}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        )
        run_search(args, task, args.mode, args.search_seed, output, provider)
        return

    from .report import create_report
    from .search import MODES, RunLog, prepare_initial

    tasks = [load_task(name) for name in args.tasks]
    if len({task.name for task in tasks}) != len(tasks):
        parser.error("Tasks must be unique")
    args.output.mkdir(parents=True, exist_ok=False)
    for task in tasks:
        for seed in args.repeats:
            # Все сравниваемые режимы получают одного первого кандидата.
            shared_initial = None
            if args.generate_start:
                log = RunLog(args.output / f"{task.name}-initial-{seed}")
                print(f"{task.name} seed={seed}: generating a shared initial program", flush=True)
                log.save("config.json", {"task": task.name, "goal": task.goal, "model": args.model, "seed": seed})
                shared_initial = prepare_initial(task, provider, seed, args.calls, log)
                shared_initial["log"] = log.directory.name
                log.save("status.json", {"status": "complete"})
            for mode in MODES:
                output = args.output / f"{task.name}-{mode}-{seed}"
                run_search(args, task, mode, seed, output, provider, shared_initial=shared_initial)
    create_report(args.output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        raise SystemExit(1)
