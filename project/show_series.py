"""Generate an offline comparison page with links to the original evidence."""
import csv
from html import escape
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
DIR = ROOT / "series"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def render(folder, plan, rows, controls):
    task = folder.name
    title = "Вставка детали" if task == "peg_insertion" else "Кубик и крюк"
    chosen = next(r for r in rows if r["mode"] == plan["mode"] and int(r["seed"]) == plan["seed"])
    body = []
    for mode in dict.fromkeys(r["mode"] for r in rows):
        entries = [r for r in rows if r["mode"] == mode]
        scores = [int(r["test"]) for r in entries]
        columns = "".join(f'<td><a href="project/series/{task}/{mode}-{r["seed"]}/selection.json">{r["test"]}</a></td>'
                          for r in entries)
        body.append(f'<tr><td>{mode}</td>{columns}<td>{mean(scores)/int(chosen["total"]):.1%}</td></tr>')
    for mode, label in [("baseline", "Случайно, все параметры"), ("focused", "Случайно, с ограничением")]:
        runs = [r for r in controls if r["mode"] == mode]
        columns = "".join(f'<td><a href="project/control/{task}/{mode}-{r["seed"]}/selection.json">{r["test"]}</a></td>'
                          for r in runs)
        fraction = mean(int(r["test"]) / int(r["total"]) for r in runs)
        body.append(f'<tr><td>{label}</td>{columns}<td>{fraction:.1%}</td></tr>')
    directory = folder / (plan["mode"] + "-" + str(plan["seed"]))
    winner = read(directory / "selection.json")["winner"]
    changes = ", ".join(f"{k} = {v} мм" for k,v in winner["changes_mm"].items()) or "осталась стартовая программа"
    videos = []
    for line in (folder / "videos/index.jsonl").read_text().splitlines():
        vid = json.loads(line)
        label = "Старт" if "initial" in vid["file"] else "Выбранная программа"
        outcome = "успех" if vid["success"] else "неудача"
        if vid["steps"]:
            videos.append(f'<figure><video controls preload="metadata" src="project/series/{task}/videos/{vid["file"]}"></video>'
                          f'<figcaption>{label} · seed {vid["seed"]} · {outcome}</figcaption></figure>')
    return f'''<section id="{task}"><h2>{title}</h2><strong>{chosen["start"]}/24 → {chosen["test"]}/24</strong>
<p>Программа, зафиксированная до теста, получена в режиме {plan["mode"]}, seed {plan["seed"]}.
Сцен с улучшением — {chosen["gains"]}, с потерей успеха — {chosen["losses"]}.</p>
<code>{escape(changes)}</code>
<p><a href="project/series/{task}/best_program.json">Программа</a> ·
<a href="project/series/{task}/config.json">Настройки</a> ·
<a href="project/series/{task}/test/{plan["key"]}.json">Исходы по сценам</a></p>
<h3>Сколько из 24 сцен прошёл победитель каждого поиска</h3>
<table><tr><th>Режим</th><th>seed 11</th><th>29</th><th>47</th><th>Среднее</th></tr>
{"".join(body)}</table><div class="grid">{"".join(videos)}</div></section>'''


def main():
    plan = read(DIR / "frozen.json")
    with (DIR / "results.csv").open() as file:
        data = list(csv.DictReader(file))
    with (ROOT / "control/results.csv").open() as file:
        controls = list(csv.DictReader(file))
    articles = [render(DIR / task, selected, [r for r in data if r["task"] == task],
                       [r for r in controls if r["task"] == task])
                for task, selected in plan.items()]
    header = """<!doctype html><html lang="ru"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1"><title>ManiSkill · Повторные поиски</title>
    <style>body{font:17px/1.48 system-ui,sans-serif;color:#142c40;background:#f6f7f6;max-width:970px;margin:auto;padding:3vw}
    h1,h2{line-height:1.15}h1{font-size:clamp(28px,5vw,46px)} a{color:#00675e}section{border-top:2px solid #becfce;margin-top:3em}
    table{width:100%;border-collapse:collapse;background:white}td,th{padding:.75em;text-align:right;border-bottom:1px solid #dfe4ea}
    td:first-child,th:first-child{text-align:left}figure{margin:0}figcaption{font-size:.87em}video{width:100%;background:#102030;display:block}
    .grid{margin-top:1.5em;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1em}strong{font-size:1.7em;color:#00675e}
    @media(max-width:640px){.grid{grid-template-columns:1fr}td,th{padding:.35em;font-size:.81em}}</style>
    <h1>Поиск программ управления роботом в ManiSkill</h1>
    <p><a href="report.pdf">Отчёт PDF</a> · <a href="#peg_insertion">Вставка</a> · <a href="#pull_tool">Крюк</a> · <a href="project/pilot.html">Разминки и пилот</a></p>
    <p>На новых сценах обе выбранные программы дали по четыре дополнительных успеха без потерь.
    Эти же правки находил и базовый поиск. Гипотеза о преимуществе ограничения правок первым проблемным этапом не подтвердилась.</p>
    <p>21 запуск с Qwen и 12 контрольных запусков · 12 мутаций за запуск · 24 тестовые сцены на задачу</p>
    <p>Qwen3 4B три раза выбирает параметр, для которого алгоритм проверяет четыре значения.
    Baseline получает общую оценку. Diagnosis получает ещё и диагноз сбоя.
    Focused ограничивает выбор этапом сбоя, пока там остаются параметры.
    В дополнительном режиме Contact для вставки учитывается, началась ли подача детали.</p>
    <p>После основной серии мы повторили поиск без Qwen. В двух нижних строках каждой таблицы
    параметр выбирается случайно из всех доступных или из списка, ограниченного диагностикой.
    При свободном выборе без подсказки Qwen опередила случайный выбор в среднем на 2,8 процентного пункта в каждой задаче. При ограничении средние совпали. Три повтора на уже изученных сценах не позволяют установить устойчивое преимущество.</p>
    <p>Крупные числа показывают парный тест стартовой и одной заранее выбранной программы.
    В таблицах собраны все повторы. Нажмите на число, чтобы открыть журнал выбора программы. Одинаковые программы на одинаковых сценах используют общий результат.
    Ролики записаны отдельными повторами.</p>
    <p><a href="project/series/frozen.json">Выбор до теста</a> · <a href="project/series/results.csv">С Qwen (CSV)</a> · <a href="project/control/results.csv">Без модели (CSV)</a> ·
    <a href="project/README.md">Воспроизведение эксперимента</a></p>"""
    (ROOT.parent / "index.html").write_text(header + "".join(articles) + "</html>", encoding="utf-8")


if __name__ == "__main__":
    main()
