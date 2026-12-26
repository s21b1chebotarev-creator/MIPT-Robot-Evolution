"""Create a trial-level CSV and a validation learning curve from saved runs."""

import csv
import json

from .spec import read_json


def create_report(directory):
    directory = directory.resolve()
    # У завершённых прогонов есть итоговая сводка.
    summaries = sorted(directory.rglob("summary.json"))
    if not summaries:
        raise ValueError(f"No completed runs in {directory}")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = [(read_json(path), path.parent) for path in summaries]
    rows = []
    for result, _ in data:
        rows.append({
            "winner": result["winning_candidate"],
            "initial_test_successes": result.get("initial_test", {}).get("successes"),
            "extra_initial_test_episodes": result.get("extra_initial_test_episodes", 0),
            "task": result["task"], "mode": result["mode"], "seed": result["search_seed"],
            "provider": result["provider"], "test_successes": result["test"]["successes"],
            "test_episodes": result["test"]["total"], "test_success_rate": result["test"]["success_rate"],
            "validation_success_rate": result["validation"]["success_rate"],
            "search_episodes": result["search_episodes"],
            "validation_episodes": result["validation_episodes"],
            "calls": result["attempts"], "valid_mutations": result["valid"],
            "initial_source": result.get("initial_source", "file"),
            "initial_calls": result.get("initial_attempts", 0),
            "mutation_calls": result.get("mutation_attempts", result["attempts"]),
            "input_tokens": result["input_tokens"], "output_tokens": result["output_tokens"],
            "elapsed_seconds": result["duration_s"],
            "shared_initial_seconds": result.get("shared_initial_duration_s", 0),
        })
    with (directory / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Отдельный график для каждой задачи, отдельная линия для каждого запуска.
    tasks = sorted({result["task"] for result, _ in data})
    figure, axes = plt.subplots(1, len(tasks), figsize=(5 * len(tasks), 4), squeeze=False)
    colors = {"baseline": "#355d98", "diagnosis": "#b56718", "focused": "#258268"}
    for task, axis in zip(tasks, axes[0]):
        for result, path in data:
            if result["task"] != task:
                continue
            curve = [json.loads(line) for line in (path / "curve.jsonl").read_text().splitlines()]
            mode, repeat = result["mode"], result["search_seed"]
            axis.step(
                [point["simulator_episodes"] for point in curve],
                [point["best_validation_success"] for point in curve],
                where="post", marker="o", label=f"{mode}, seed {repeat}", color=colors.get(mode), alpha=0.8,
            )
        axis.set(title=task, xlabel="Simulation episodes (search + validation)", ylim=(-0.03, 1.03))
        axis.set_ylabel("Best validation success rate")
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(directory / "validation-curve.png", dpi=160)
    plt.close(figure)
    print(f"Saved {directory / 'results.csv'} and {directory / 'validation-curve.png'}")
