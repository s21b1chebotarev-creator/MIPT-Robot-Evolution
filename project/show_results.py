"""Rebuild the local, offline results page from evaluation logs (no simulator)."""
import csv
import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    "stack_cube": "Два кубика",
    "stack_pyramid": "Пирамида из трёх кубиков",
    "peg_insertion": "Вставка детали",
    "pull_tool": "Кубик и крюк",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def differences(before, after):
    changes = []
    for block, commands in before.items():
        for i, command in enumerate(commands):
            for key, value in command.items():
                new = after[block][i][key]
                if value != new:
                    changes.append(f"{block}[{i}].{key} &nbsp; {value} → {new}")
    return "<br>".join(changes) or "Осталась исходная программа."


def main():
    rows, sections = [], []
    for name, title in TASKS.items():
        folder = ROOT / "pairs" / name
        result = read(folder / "paired.json")
        selection = read(folder / "selection.json")
        log = ROOT / "study"
        if name.startswith("stack"):
            log = log / "warmups"
        log = log / selection["source"]
        records = lines(folder / "videos.jsonl")
        records.sort(key=lambda r: r["seed"] not in result["gains"])
        before, after = result["initial"], result["selected"]
        rows.append(dict(task=name, candidate=selection["selected"], initial=before["successes"],
                         selected=after["successes"], total=after["total"], gained=len(result["gains"]),
                         lost=len(result["losses"])))
        changes = differences(read(folder / "initial_program.json"), read(folder / "best_program.json"))
        videos = []
        for record in records:
            label = "Старт" if record["file"].startswith("initial") else "Выбор поиска"
            outcome = "успех" if record["success"] else "неудача"
            videos.append(f'<figure><video controls preload="metadata" src="pairs/{name}/{escape(record["file"])}"></video>'
                          f'<figcaption>{label} · seed {record["seed"]} · {outcome} · {record["steps"]} шагов</figcaption></figure>')
        sections.append(f'''<section id="{name}"><h2>{title}</h2>
<p>Кандидат №{selection["selected"]}. В исходном запуске победил №{selection["original"]}.</p>
<code>{changes}</code><p><a href="pairs/{name}/best_program.json">Программа</a> ·
<a href="pairs/{name}/pairs.jsonl">Все эпизоды</a> · <a href="{log.relative_to(ROOT)}/mutations.jsonl">Ответы Qwen</a></p>
<div class="videos">{"".join(videos)}</div></section>''')
    with (ROOT / "pairs/results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    table = "".join(f'<tr><td><a href="#{r["task"]}">{TASKS[r["task"]]}</a></td><td>{r["initial"]}/{r["total"]}</td>'
                    f'<td><b>{r["selected"]}/{r["total"]}</b></td><td>+{r["gained"]} / −{r["lost"]}</td></tr>' for r in rows)
    html = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Panda · Результаты</title>
<style>body{font:17px/1.5 system-ui,sans-serif;color:#142c40;background:#f6f7f6;max-width:970px;margin:auto;padding:3vw}
h1,h2{line-height:1.15}h1{font-size:clamp(28px,5vw,46px)} a{color:#00675e}section{border-top:2px solid #becfce;margin-top:3em}
table{width:100%;border-collapse:collapse;background:white}td,th{padding:.75em;text-align:right;border-bottom:1px solid #dfe4ea}
td:first-child,th:first-child{text-align:left}figure{margin:0}figcaption{font-size:.87em}video{width:100%;background:#102030;display:block}
.videos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1em}code{font-size:.9em;overflow-wrap:anywhere}
@media(max-width:640px){.videos{grid-template-columns:1fr}td,th{padding:.4em;font-size:.81em}}</style>
<p><a href="../index.html">← Основная серия</a></p><h1>Разминки и пилотный эксперимент</h1>
<p>Здесь собраны предварительные результаты. В основной серии для вставки и крюка используются другие сцены и бюджет. Сравнивать проценты напрямую между сериями нельзя.</p><p>ManiSkill · Qwen3 4B · 20 сцен на задачу · seed 600–619</p>
<p>Дополнительная проверка режима focused. При равной оценке на валидации учитываем долю успехов на поиске.
Правило выбрано после первого эксперимента. Для проверки взяли новые сцены. На разминке специально внесены ошибки в укладку.</p>
<table><tr><th>Задача</th><th>Старт</th><th>Итог</th><th>Выиграно / потеряно</th></tr>""" + table + """</table>
<p>Последний столбец показывает, на скольких сценах неудача сменилась успехом и наоборот.
Видео сняты отдельным повтором, в подписях указан фактический исход повтора.</p>
<p><a href="../report.pdf">Научный отчёт</a> · <a href="study/results.csv">Первый эксперимент</a>
· <a href="pairs/results.csv">Парный тест</a></p>""" + "".join(sections) + "</html>"
    (ROOT / "pilot.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
