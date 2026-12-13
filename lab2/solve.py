"""Вызов HiGHS через scipy.optimize.linprog, лог солвера, интерпретация статуса."""
from __future__ import annotations
import contextlib
import os
import sys
import time
from scipy.optimize import linprog

STATUS = {
    0: ("optimal", "Найден оптимальный план: баланс и границы выполнены, "
                   "цель минимальна (проверяется независимо)."),
    1: ("iteration/time limit", "Лимит итераций/времени: решение не доказано оптимальным."),
    2: ("infeasible", "Допустимого плана нет: спрос не покрывается при данных запасах, "
                      "парке, терминалах и лимитах дуг. Нужна диагностика (elastic)."),
    3: ("unbounded", "Цель не ограничена снизу — ошибка модели (для затрат невозможно)."),
    4: ("numerical difficulties", "Численные трудности: проверить масштаб данных."),
}


def _flush_c_stdio():
    try:
        import ctypes
        libc = ctypes.cdll.msvcrt if os.name == "nt" else ctypes.CDLL(None)
        libc.fflush(None)
    except Exception:
        pass


def _stdout_is_win_console() -> bool:
    """В консоли Windows перенаправление fd ломает sys.stdout — там его не делаем."""
    if os.name != "nt":
        return False
    try:
        return type(sys.stdout.buffer.raw).__name__ == "WinConsoleIO"
    except AttributeError:
        return False


@contextlib.contextmanager
def _capture_stdout_fd(path, header):
    """Пишет заголовок в лог и (если безопасно) перенаправляет fd=1 в файл лога,
    чтобы поймать вывод C++-кода HiGHS."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(header + "\n")
    if _stdout_is_win_console():
        # вывод HiGHS пойдёт в консоль, в файле останется заголовок и итоговая строка
        yield
        return
    sys.stdout.flush()
    saved = os.dup(1)
    f = open(path, "a", encoding="utf-8")
    try:
        os.dup2(f.fileno(), 1)
        yield
    finally:
        _flush_c_stdio()
        os.dup2(saved, 1)
        os.close(saved)
        f.close()


def solve_lp(model, log_path=None, method="highs-ds", presolve=True,
             tag="", time_limit=60.0) -> dict:
    kw = dict(c=model["c"], A_ub=model["A_ub"], b_ub=model["b_ub"],
              A_eq=model["A_eq"], b_eq=model["b_eq"],
              bounds=model["bounds"], method=method)
    opts = {"presolve": presolve, "time_limit": time_limit}
    t0 = time.perf_counter()
    if log_path:
        opts["disp"] = True
        header = f"\n===== [{tag}] method={method} presolve={presolve} ====="
        with _capture_stdout_fd(log_path, header):
            res = linprog(options=opts, **kw)
    else:
        res = linprog(options=opts, **kw)
    dt = time.perf_counter() - t0

    name, text = STATUS.get(res.status, ("unknown", ""))
    out = dict(status=res.status, status_name=name, status_text=text,
               message=res.message, time_s=dt, nit=getattr(res, "nit", None),
               x=None, fun=None, eq=None, ub=None, upper=None)
    if res.status == 0:
        out.update(x=res.x, fun=float(res.fun),
                   eq=res.eqlin.marginals, ub=res.ineqlin.marginals,
                   upper=res.upper.marginals)
    if log_path:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{tag}] status={res.status} ({name}); nit={out['nit']}; "
                    f"time={dt:.4f}s; fun={out['fun']}; msg={res.message}\n")
    return out