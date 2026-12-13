# ЛР №2 (вариант 17): перевозки с выбором вида транспорта

Студент: N=30, группа 507 (Q=0), Y=26 → V=17, seed=10030.

## Установка
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Запуск (одна команда)
    python run_lab2.py                # данные создаются при первом запуске
    python run_lab2.py --regen        # пересоздать данные (seed 10030)
    python run_lab2.py --method highs-ipm   # метод внутренней точки
    python run_lab2.py --no-presolve

## Результаты (outputs/)
REPORT.md (отчёт), solver.log, flows_*.csv (решения), verification_*.csv (независимая проверка),
bottlenecks.csv (узкие места + теневые цены), shadow_scan.csv, scenarios.csv, conflicts_*.csv,
figures/*.png (схема сети, потоки, сравнение сценариев).

## Структура
data/ — CSV данных; lab2/model.py — модель; solve.py — HiGHS; verify.py — проверка на NumPy;
greedy.py — эвристика; analysis.py — сценарии/теневые цены; viz.py — графики.