# --------------------------- Импорты ---------------------------
from __future__ import annotations

import itertools
import logging
import math
import random
import sys
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import pygame

# -------------------------- Константы --------------------------
GRID_SIZE = 40
CELL_PX = 15
FPS = 240

ROBOT_COUNT = 4
CAPACITY = 4

# геометрия стеллажей
SHELF_LEN = 4          # длина в клетках
SHELF_GAP = 2          # горизонтальный / вертикальный зазор
CENTER_GAP = 8         # центральный продольный проход

ROWS = 16              # 4 × 10 = 40 стеллажей
COLS_PER_SIDE = 2

UNLOAD_REQUEST_FREQ = 16
TICKS_BEFORE_QUIT = 20000
TICK_DURATION = 0.005

# алгоритм маршрутизации: "a_star" | "nn" | "nn2opt" | "gi" | "gi2opt" | "ci" | "ci2opt" | "ri" | "ri2opt" | "fi" | "fi2opt" |
ACTIVE_PLANNER = "a_star"

# параметры планировщиков
MAX_BATCH_CANDIDATES = CAPACITY * 2          # общее число pick и drop точек
OPT_ITER_LIMIT = 1000

# --- цвета
CLR_BG = (40, 40, 40)
CLR_GRID = (70, 70, 70)
CLR_ROBOT = (0, 120, 215)
CLR_CARGO = (102, 68, 33)
CLR_CARGO_REQ = (220, 50, 0)
CLR_SHELF = (200, 180, 40)
CLR_LOAD = (0, 160, 60)
CLR_UNLOAD = (200, 30, 30)

FONT_NAME = pygame.font.get_default_font()

Cell = Tuple[int, int]

def log_t(sim: "Simulation", level: int, msg: str) -> None:
    """Логируем сообщение, дописывая номер тика."""
    logging.log(level, f"Тик:{sim.tick}. {msg}")

def manhattan(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def cell_to_px(c: Cell) -> Tuple[int, int]:
    return c[0] * CELL_PX, c[1] * CELL_PX


# --------------------------------- TwoOpt ----------------------------------
class TwoOpt:
    """
    Классический локальный 2-Opt для *открытого* маршрута (Open-TSP с Precedence & Capacity).

    Работает поверх уже построенного порядка `tasks` (List[Task]), используя:
      - dist_fn(a, b) → float: точная A*-дистанция между целями задач a и b;
      - checker_fn(route) → bool: проверка precedence (Pick→Drop) и capacity.
    Сохраняет first-improvement (можно легко переключить на best-improvement).
    """

    def __init__(self, iter_limit: int = OPT_ITER_LIMIT) -> None:
        self.iter_limit = iter_limit

    def improve(
        self,
        tour: List["Task"],
        dist_fn,       # callable(Task, Task) -> float
        checker_fn     # callable(List[Task]) -> bool
    ) -> List["Task"]:
        """
        Запустить до `iter_limit` итераций 2-Opt над входным `tour`.
        Если находит любой допустимый swap, сразу его применяет (first-improvement)
        и возвращается к началу. Останавливается, когда ни одна перестановка не улучшает маршрут.
        """
        # Если слишком мало точек, нечего крутить
        if len(tour) < 4:
            return tour

        for _ in range(self.iter_limit):
            improved = False
            n = len(tour)
            # i, j — индексы, определяющие «разрываемые» рёбра (i-1,i) и (j,j+1)
            for i in range(1, n - 2):
                for j in range(i + 1, n - 1):
                    a, b = tour[i - 1], tour[i]
                    c, d = tour[j], tour[j + 1]
                    old_cost = dist_fn(a, b) + dist_fn(c, d)
                    new_cost = dist_fn(a, c) + dist_fn(b, d)
                    # Если экономии нет (с учётом плавающей точности) — пропускаем
                    if new_cost + 1e-6 >= old_cost:
                        continue

                    # Формируем кандидат-путь с инверсией сегмента [i..j]
                    candidate = tour[:i] + list(reversed(tour[i:j + 1])) + tour[j + 1:]
                    # Проверяем Precedence & Capacity
                    if not checker_fn(candidate):
                        continue

                    # Принимаем изменение и выходим из вложенных циклов
                    tour = candidate
                    improved = True
                    break
                if improved:
                    break

            if not improved:
                # Больше не удаётся улучшить
                break

        return tour
        
        
# -------------------- Интерфейс планировщика -------------------
class PathPlanner(ABC):
    """
    Абстрактный интерфейс любого алгоритма прокладки маршрута.

    Атрибуты-контракты
    ------------------
    supports_batch : bool
        • False — планировщик работает с одиночными задачами (A*, и др.);
        • True  — реализует plan_batch() и готов вернуть пакет Task-ов.

    Общие параметры
    ---------------
    grid   : Grid
    start  : Cell      – текущая клетка робота
    goal   : Cell      – конечная клетка (для одиночного пути)
    allow  : Optional[Set[Cell]]
        Множество клеток-слотов, которые *для данного* робота следует
        считать проходимыми (обычно цели unload/pickup его плана).
        Одиночные планировщики вправе игнорировать параметр.
    """

    supports_batch: bool = False

    @abstractmethod
    def plan(
        self,
        grid: "Grid",
        start: Cell,
        goal: Cell,
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[List[Cell]]:
        ...

    @abstractmethod
    def plan_batch(
        self,
        grid: "Grid",
        start: Cell,
        candidates: List["Task"],
        allow: Optional[Set[Cell]] = None
    ) -> Optional[Tuple[List["Task"], List[Cell]]]:
        ...


class AStarPlanner(PathPlanner):
    """Простой A* под Манхэттен-метрику и 4-соседство."""
    supports_batch = False
    
    def plan(
        self,
        grid: Grid,
        start: Cell,
        goal: Cell,
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[List[Cell]]:
        if start == goal:
            return []

        open_set: List[Tuple[int, Cell]] = [(0, start)]
        g: Dict[Cell, int] = {start: 0}
        came: Dict[Cell, Cell] = {}
        closed: Set[Cell] = set()

        while open_set:
            open_set.sort(key=lambda t: t[0])
            _, cur = open_set.pop(0)
            if cur == goal:
                path: List[Cell] = []
                while cur in came:
                    path.append(cur)
                    cur = came[cur]
                path.reverse()
                return path

            if cur in closed:
                continue
            closed.add(cur)

            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nb = (cur[0] + dx, cur[1] + dy)
                if not grid.is_free(nb, allow):
                    continue
                tentative = g[cur] + 1
                if tentative < g.get(nb, math.inf):
                    came[nb] = cur
                    g[nb] = tentative
                    f = tentative + manhattan(nb, goal)
                    open_set.append((f, nb))

        return None
        
    def plan_batch(  # type: ignore[override]
        self,
        grid: "Grid",
        start: Cell,
        candidates: List["Task"],
        allow: Optional[Set[Cell]] = None
    ) -> Optional[Tuple[List["Task"], List[Cell]]]:
        raise NotImplementedError(
            "AStarPlanner не поддерживает пакетное планирование (supports_batch=False)"
        )


# --- Общие утилиты для всех пакетных планировщиков ---
def filter_load_and_shelf(candidates: List[Task], capacity: int
                         ) -> Tuple[List[Task], List[Task], List[Task]]:
    """
    1) Оставляет только либо capacity загрузок из зоны load (каждая с соответствующим unload),
       либо убирает все load.
    2) Если есть хоть один pickup_shelf, но их + load < capacity, убирает все pickup_shelf.
    Возвращает (новый список кандидатов, список shelf_picks, список zone_loads).
    """
    shelf_picks = [t for t in candidates if t.kind == "pickup_shelf"]
    zone_loads  = [t for t in candidates if t.kind == "load"]
    if zone_loads:
        load_ids = {t.cargo_id for t in zone_loads}
        unloadables = {
            t.cargo_id for t in candidates
            if t.kind == "unload" and t.cargo_id in load_ids
        }
        if len(load_ids) < capacity or len(unloadables) < capacity:
            candidates = [t for t in candidates if t.kind != "load"]
            zone_loads.clear()
    if shelf_picks and len(shelf_picks) + len(zone_loads) < capacity:
        candidates = [t for t in candidates if t.kind != "pickup_shelf"]
        shelf_picks.clear()
    return candidates, shelf_picks, zone_loads


def build_task_dicts(candidates: List[Task]
                   ) -> Tuple[Dict[int, Task], Dict[int, Task], Optional[Task]]:
    """
    Разбивает candidates на три структуры:
      pick_tasks[cargo_id], drop_tasks[cargo_id], единичный unload_to_zone.
    """
    pick_tasks: Dict[int, Task] = {}
    drop_tasks: Dict[int, Task] = {}
    unload_to_zone: Optional[Task] = None
    for t in candidates:
        if t.kind in ("load", "pickup_shelf") and t.cargo_id is not None:
            pick_tasks[t.cargo_id] = t
        elif t.kind == "unload" and t.cargo_id is not None:
            drop_tasks[t.cargo_id] = t
        elif t.kind == "unload_to_zone":
            unload_to_zone = t
    return pick_tasks, drop_tasks, unload_to_zone


def process_full_requests(
    pick_tasks: Dict[int, Task],
    unload_to_zone: Optional[Task],
    start: Cell,
    capacity: int,
    a_star_plan,
    grid: "Grid"
) -> Optional[Tuple[List[Task], List[Cell]]]:
    """
    Если есть pickup_shelf-запросов >= capacity, строит полный маршрут:
      nearest → unload_to_zone, собирает full_path и возвращает (route, full_path).
    Если есть pickup_shelf-запросов < capacity, удаляет их из pick_tasks и сбрасывает unload_to_zone.
    Иначе (если запросов нет) — ничего не делает.
    """
    requested = {
        cid for cid, t in pick_tasks.items()
        if t.kind == "pickup_shelf"
    }
    if not requested:
        return None

    if len(requested) >= capacity:
        nearest = sorted(
            requested,
            key=lambda cid: manhattan(start, pick_tasks[cid].goal)
        )[:capacity]
        route = [pick_tasks[cid] for cid in nearest] + [
            Task("unload_to_zone", unload_to_zone.goal, cargo_id=cid)
            for cid in nearest
        ]
        full_path: List[Cell] = []
        pos = start
        for step in route:
            allow = {step.goal} if step.kind == "pickup_shelf" else None
            seg = a_star_plan(grid, pos, step.goal, allow)
            if seg is None:
                return None
            full_path.extend(seg)
            pos = step.goal
        return route, full_path

    # иначе — недостаточно запросов, убираем все pickup_shelf
    for cid in requested:
        pick_tasks.pop(cid, None)
    return None


def build_pairs(
    pick_tasks: Dict[int, Task],
    drop_tasks: Dict[int, Task],
    unload_to_zone: Optional[Task]
) -> List[Tuple[int, Task, Task]]:
    """
    Формирует список всех (cid, pick_task, drop_task/unload_to_zone).
    """
    pairs: List[Tuple[int, Task, Task]] = []
    for cid, pick in pick_tasks.items():
        if cid in drop_tasks:
            drop = drop_tasks[cid]
        elif unload_to_zone is not None:
            drop = Task("unload_to_zone", unload_to_zone.goal, cargo_id=cid)
        else:
            continue
        pairs.append((cid, pick, drop))
    return pairs


def check_route(
    route: List[Task],
    initial_carried: Set[int],
    capacity: int
) -> bool:
    """
    Проверка precedence & capacity: не перегружаем и не сбрасываем незагруженное.
    """
    load_cnt = len(initial_carried)
    carried = set(initial_carried)
    for x in route:
        if x.kind in ("load", "pickup_shelf"):
            load_cnt += 1
            if load_cnt > capacity:
                return False
            carried.add(x.cargo_id)
        elif x.kind == "unload":
            if x.cargo_id not in carried:
                return False
            load_cnt -= 1
            carried.remove(x.cargo_id)
        else:  # unload_to_zone
            carried.clear()
            load_cnt = 0
        if load_cnt < 0:
            return False
    return True


def apply_optimizers(
    route: List[Task],
    optimizers: List[TwoOpt],
    grid: "Grid",
    a_star_plan,
    initial_carried: Set[int],
    capacity: int
) -> List[Task]:
    """
    Последовательно применяет все TwoOpt-оптимизаторы к route.
    """
    if not optimizers:
        return route
    dist_cache: Dict[Tuple[Cell, Cell], int] = {}
    def dist_fn(a: Task, b: Task) -> float:
        key = (a.goal, b.goal)
        if key not in dist_cache:
            path = a_star_plan(grid, a.goal, b.goal, {b.goal})
            d = len(path) if path is not None else math.inf
            dist_cache[key] = d
            dist_cache[(b.goal, a.goal)] = d
        return dist_cache[key]

    def _check(r: List[Task]) -> bool:
        return check_route(r, initial_carried, capacity)

    for opt in optimizers:
        route = opt.improve(route, dist_fn, _check)
    return route


def assemble_full_path(
    route: List[Task],
    start: Cell,
    grid: "Grid",
    a_star_plan
) -> Optional[List[Cell]]:
    """
    По готовому route собирает полный список Cell через A*.
    """
    full_path: List[Cell] = []
    pos = start
    for t in route:
        allow = {t.goal} if t.kind in ("pickup_shelf", "unload") else None
        seg = a_star_plan(grid, pos, t.goal, allow)
        if seg is None:
            return None
        full_path.extend(seg)
        pos = t.goal
    return full_path


# ----------------------- NN (Nearest Neighbour) ----------------
class NNPlanner(PathPlanner):
    """
    Усиленный пакетный планировщик «Nearest Neighbour с учётом d(pick→drop)»
    + возможность локального улучшения маршрута через 2-Opt.
    Поддерживает batch-планирование (supports_batch=True).
    """
    supports_batch = True

    def __init__(
        self,
        max_points: int = MAX_BATCH_CANDIDATES,
        optimizers: Optional[List[TwoOpt]] = None
    ) -> None:
        self.max_points = max_points
        self._a_star_plan = AStarPlanner().plan
        self._start_free_cap = CAPACITY
        self.optimizers = optimizers or []
        self._initial_carried: Set[int] = set()

    def set_initial_carried(self, carried: List[int]) -> None:
        self._initial_carried = set(carried)

    def set_free_cap(self, cap: int) -> None:
        self._start_free_cap = cap

    def plan(
        self,
        grid: "Grid",
        start: Cell,
        goal: Cell,
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[List[Cell]]:
        return self._a_star_plan(grid, start, goal, allow)

    def plan_batch(
        self,
        grid: "Grid",
        start: Cell,
        candidates: List["Task"],
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[Tuple[List["Task"], List[Cell]]]:
        capacity = self._start_free_cap

        # 1) Общая фильтрация load_zone / pickup_shelf
        candidates, shelf_picks, zone_loads = filter_load_and_shelf(candidates, capacity)

        # 2) Построение словарей задач
        pick_tasks, drop_tasks, unload_to_zone = build_task_dicts(candidates)

        # 3) Обработка «полнопакетного» случая pickup_shelf ≥ capacity
        full = process_full_requests(
            pick_tasks, unload_to_zone, start,
            capacity, self._a_star_plan, grid
        )
        if full:
            return full

        # 4) NN–логика: сначала берём только те pick, для которых есть drop
        requested_ids = {cid for cid, t in pick_tasks.items() if t.kind == "pickup_shelf"}
        pick_candidates = {
            cid for cid in pick_tasks
            if cid in requested_ids or cid in drop_tasks
        }

        # ограничение числа пар
        max_pairs = self.max_points // 2
        if len(pick_candidates) > max_pairs:
            costs = []
            for cid in pick_candidates:
                pick_goal = pick_tasks[cid].goal
                drop_goal = (unload_to_zone.goal if cid in requested_ids else drop_tasks[cid].goal)
                costs.append((
                    manhattan(start, pick_goal) + manhattan(pick_goal, drop_goal),
                    cid
                ))
            pick_candidates = {cid for _, cid in sorted(costs)[:max_pairs]}

        route: List[Task] = []
        pos: Cell = start
        rem_cap = capacity
        carried = set(self._initial_carried)
        picked_req = False
        did_drop = False

        # 5) Жадный цикл NN
        while len(route) < self.max_points:
            available_picks = pick_candidates.copy() if rem_cap > 0 else set()
            available_drops = {cid for cid in carried if cid in drop_tasks}
            zone_ready = (
                unload_to_zone is not None
                and picked_req
                and not any(cid in requested_ids for cid in available_picks)
            )

            if zone_ready:
                # возвращаем всё в зону
                for cid in list(carried):
                    if cid in requested_ids:
                        route.append(Task("unload_to_zone", unload_to_zone.goal, cargo_id=cid))
                        did_drop = True
                        pos = unload_to_zone.goal
                break

            if not available_picks and not available_drops:
                break

            # подобрать лучшие варианты
            # — лучший pick
            best_pick = min(
                (
                    (
                        manhattan(pos, pick_tasks[c].goal)
                        + manhattan(
                            pick_tasks[c].goal,
                            unload_to_zone.goal if c in requested_ids else drop_tasks[c].goal
                        ),
                        c
                    )
                    for c in available_picks
                ),
                default=(math.inf, None)
            )[1]
            # — лучший drop
            best_drop = min(
                ((manhattan(pos, drop_tasks[c].goal), c) for c in available_drops),
                default=(math.inf, None)
            )[1]

            # составляем список затрат
            choices = []
            if best_pick is not None:
                pick_cost = (
                    manhattan(pos, pick_tasks[best_pick].goal)
                    + manhattan(
                        pick_tasks[best_pick].goal,
                        unload_to_zone.goal if best_pick in requested_ids else drop_tasks[best_pick].goal
                    )
                )
                choices.append(("pick", best_pick, pick_cost))
            if best_drop is not None:
                drop_cost = manhattan(pos, drop_tasks[best_drop].goal)
                choices.append(("drop", best_drop, drop_cost))
            if zone_ready:
                zone_cost = manhattan(pos, unload_to_zone.goal)
                choices.append(("zone", None, zone_cost))

            if not choices:
                break

            kind, cid, _ = min(choices, key=lambda x: x[2])

            if kind == "pick":
                task = pick_tasks[cid]
                route.append(task)
                pick_candidates.discard(cid)
                carried.add(cid)
                rem_cap -= 1
                pos = task.goal
                if cid in requested_ids:
                    picked_req = True

            elif kind == "drop":
                task = drop_tasks[cid]
                route.append(task)
                carried.remove(cid)
                rem_cap += 1
                did_drop = True
                pos = task.goal

            else:  # zone
                route.append(unload_to_zone)
                did_drop = True
                pos = unload_to_zone.goal
                break

            # если дошли до max_points, но остались задачи
            if len(route) == self.max_points:
                more = bool(
                    pick_candidates
                    or {c for c in carried if c in drop_tasks}
                    or (zone_ready and did_drop)
                )
                if more:
                    if did_drop:
                        break
                    return None

        # 6) Обрезаем «висячие» pick в конце и проверяем баланс
        while route and route[-1].kind in ("load", "pickup_shelf"):
            route.pop()
        if not route or not check_route(route, self._initial_carried, capacity):
            return None

        # 7) Локальная оптимизация 2-Opt
        route = apply_optimizers(
            route, self.optimizers,
            grid, self._a_star_plan,
            self._initial_carried, capacity
        )

        # 8) Сборка полного пути через A*
        full_path = assemble_full_path(route, start, grid, self._a_star_plan)
        return route, full_path

# --------------------- Greedy Insertion Planner ---------------------
class GIPlanner(PathPlanner):
    """
    Greedy Insertion для Open-TSP с precedence & capacity,
    + опция локального улучшения через 2-Opt.
    """
    supports_batch = True

    def __init__(
        self,
        max_points: int = MAX_BATCH_CANDIDATES,
        optimizers: Optional[List[TwoOpt]] = None
    ) -> None:
        self.max_points = max_points
        self._a_star_plan = AStarPlanner().plan
        self._start_free_cap = CAPACITY
        self.optimizers = optimizers or []
        self._initial_carried: Set[int] = set()

    def set_initial_carried(self, carried: List[int]) -> None:
        self._initial_carried = set(carried)

    def set_free_cap(self, cap: int) -> None:
        self._start_free_cap = cap

    def plan(
        self,
        grid: "Grid",
        start: Cell,
        goal: Cell,
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[List[Cell]]:
        return self._a_star_plan(grid, start, goal, allow)

    def plan_batch(
        self,
        grid: "Grid",
        start: Cell,
        candidates: List["Task"],
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[Tuple[List["Task"], List[Cell]]]:
        capacity = self._start_free_cap

        # 1) Фильтрация load_zone / pickup_shelf
        candidates, _, _ = filter_load_and_shelf(candidates, capacity)

        # 2) Словари задач
        pick_tasks, drop_tasks, unload_to_zone = build_task_dicts(candidates)

        # 3) Полный пакет pickup_shelf
        full = process_full_requests(
            pick_tasks, unload_to_zone, start,
            capacity, self._a_star_plan, grid
        )
        if full:
            return full

        # 4) Сборка всех пар для вставки
        pairs = build_pairs(pick_tasks, drop_tasks, unload_to_zone)

        # ограничиваем пары
        max_pairs = self.max_points // 2
        if len(pairs) > max_pairs:
            costs = [
                (manhattan(start, p.goal) + manhattan(p.goal, d.goal), cid, p, d)
                for cid, p, d in pairs
            ]
            pairs = [(cid, p, d) for _, cid, p, d in sorted(costs)[:max_pairs]]

        # 5) Проверка precedence & capacity
        def check(rt: List[Task]) -> bool:
            return check_route(rt, self._initial_carried, capacity)

        # 6) Основной цикл Greedy Insertion
        route: List[Task] = []
        def route_cost(rt: List[Task]) -> int:
            c = 0
            pos = start
            for t in rt:
                c += manhattan(pos, t.goal)
                pos = t.goal
            return c

        while pairs and len(route) < self.max_points:
            base = route_cost(route)
            best_inc = math.inf
            best_ins = None
            for cid, pick, drop in pairs:
                for i in range(len(route) + 1):
                    for j in range(i + 1, len(route) + 2):
                        if len(route) + 2 > self.max_points:
                            continue
                        cand = route[:i] + [pick] + route[i:]
                        cand = cand[:j] + [drop] + cand[j:]
                        if not check(cand):
                            continue
                        inc = route_cost(cand) - base
                        if inc < best_inc:
                            best_inc = inc
                            best_ins = (i, j, cid, pick, drop)
            if best_ins is None:
                break
            i, j, cid, pick, drop = best_ins
            route.insert(i, pick)
            route.insert(j, drop)
            pairs = [(c2, p2, d2) for (c2, p2, d2) in pairs if c2 != cid]

        if not route:
            return None

        # 7) 2-Opt
        route = apply_optimizers(
            route, self.optimizers,
            grid, self._a_star_plan,
            self._initial_carried, capacity
        )

        # 8) Полный путь
        full_path = assemble_full_path(route, start, grid, self._a_star_plan)
        return route, full_path

# ------------------ Cheapest Insertion Planner ------------------
class CIPlanner(PathPlanner):
    """
    Cheapest Insertion для Open-TSP с precedence & capacity,
    + опция локального улучшения через 2-Opt.
    """
    supports_batch = True

    def __init__(
        self,
        max_points: int = MAX_BATCH_CANDIDATES,
        optimizers: Optional[List[TwoOpt]] = None
    ) -> None:
        self.max_points = max_points
        self._a_star_plan = AStarPlanner().plan
        self._start_free_cap = CAPACITY
        self.optimizers = optimizers or []
        self._initial_carried: Set[int] = set()

    def set_initial_carried(self, carried: List[int]) -> None:
        self._initial_carried = set(carried)

    def set_free_cap(self, cap: int) -> None:
        self._start_free_cap = cap

    def plan(
        self,
        grid: "Grid",
        start: Cell,
        goal: Cell,
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[List[Cell]]:
        return self._a_star_plan(grid, start, goal, allow)

    def plan_batch(
        self,
        grid: "Grid",
        start: Cell,
        candidates: List["Task"],
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[Tuple[List["Task"], List[Cell]]]:
        capacity = self._start_free_cap

        # 1) Фильтрация
        candidates, _, _ = filter_load_and_shelf(candidates, capacity)

        # 2) Задачи
        pick_tasks, drop_tasks, unload_to_zone = build_task_dicts(candidates)

        # 3) Полный пакет
        full = process_full_requests(
            pick_tasks, unload_to_zone, start,
            capacity, self._a_star_plan, grid
        )
        if full:
            return full

        # 4) Пары
        pairs = build_pairs(pick_tasks, drop_tasks, unload_to_zone)

        # ограничиваем по cost
        max_pairs = self.max_points // 2
        if len(pairs) > max_pairs:
            costs = [
                (manhattan(start, p.goal) + manhattan(p.goal, d.goal), cid, p, d)
                for cid, p, d in pairs
            ]
            pairs = [(cid, p, d) for _, cid, p, d in sorted(costs)[:max_pairs]]

        if not pairs:
            return None

        # 5) Проверка
        def check(rt: List[Task]) -> bool:
            return check_route(rt, self._initial_carried, capacity)

        # 6) Начальная пара cheapest
        cid0, pick0, drop0 = min(
            pairs,
            key=lambda tpl: manhattan(start, tpl[1].goal)
                       + manhattan(tpl[1].goal, tpl[2].goal)
        )
        route = [pick0, drop0]
        pairs = [(c, p, d) for (c, p, d) in pairs if c != cid0]

        # 7) Cheapest Insertion
        def route_cost(rt: List[Task]) -> int:
            cost = 0
            pos = start
            for t in rt:
                cost += manhattan(pos, t.goal)
                pos = t.goal
            return cost

        while pairs and len(route) + 2 <= self.max_points:
            base = route_cost(route)
            best_inc = math.inf
            best_ins = None
            for cid, pick, drop in pairs:
                for i in range(len(route) + 1):
                    for j in range(i + 1, len(route) + 2):
                        if len(route) + 2 > self.max_points:
                            continue
                        cand = route[:i] + [pick] + route[i:]
                        cand = cand[:j] + [drop] + cand[j:]
                        if not check(cand):
                            continue
                        inc = route_cost(cand) - base
                        if inc < best_inc:
                            best_inc = inc
                            best_ins = (i, j, cid, pick, drop)
            if best_ins is None:
                break
            i, j, cid, pick, drop = best_ins
            route.insert(i, pick)
            route.insert(j, drop)
            pairs = [(c2, p2, d2) for (c2, p2, d2) in pairs if c2 != cid]

        if not route:
            return None

        # 8) 2-Opt
        route = apply_optimizers(
            route, self.optimizers,
            grid, self._a_star_plan,
            self._initial_carried, capacity
        )

        # 9) Полный путь
        full_path = assemble_full_path(route, start, grid, self._a_star_plan)
        return route, full_path

# ----------------------- Random Insertion Planner -----------------------
class RIPlanner(PathPlanner):
    """
    Random Insertion для Open-TSP с precedence & capacity,
    + опция локального улучшения через 2-Opt.
    """
    supports_batch = True

    def __init__(
        self,
        max_points: int = MAX_BATCH_CANDIDATES,
        optimizers: Optional[List[TwoOpt]] = None
    ) -> None:
        self.max_points = max_points
        self._a_star_plan = AStarPlanner().plan
        self._start_free_cap = CAPACITY
        self.optimizers = optimizers or []
        self._initial_carried: Set[int] = set()

    def set_initial_carried(self, carried: List[int]) -> None:
        self._initial_carried = set(carried)

    def set_free_cap(self, cap: int) -> None:
        self._start_free_cap = cap

    def plan(
        self,
        grid: "Grid",
        start: Cell,
        goal: Cell,
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[List[Cell]]:
        return self._a_star_plan(grid, start, goal, allow)

    def plan_batch(
        self,
        grid: "Grid",
        start: Cell,
        candidates: List["Task"],
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[Tuple[List["Task"], List[Cell]]]:
        capacity = self._start_free_cap

        # 1) Фильтрация
        candidates, _, _ = filter_load_and_shelf(candidates, capacity)

        # 2) Словари
        pick_tasks, drop_tasks, unload_to_zone = build_task_dicts(candidates)

        # 3) Полный пакет
        full = process_full_requests(
            pick_tasks, unload_to_zone, start,
            capacity, self._a_star_plan, grid
        )
        if full:
            return full

        # 4) Пары
        pairs = build_pairs(pick_tasks, drop_tasks, unload_to_zone)

        # ограничение случайным выбором
        max_pairs = self.max_points // 2
        if len(pairs) > max_pairs:
            pairs = random.sample(pairs, max_pairs)

        # 5) Проверка
        def check(rt: List[Task]) -> bool:
            return check_route(rt, self._initial_carried, capacity)

        # 6) Random Insertion
        random.shuffle(pairs)
        route: List[Task] = []
        for cid, pick, drop in pairs:
            if len(route) + 2 > self.max_points:
                break
            max_trials = len(route)**2 if route else 1
            for _ in range(max_trials):
                i = random.randint(0, len(route))
                j = random.randint(i+1, len(route)+1)
                cand = route[:i] + [pick] + route[i:]
                cand = cand[:j] + [drop] + cand[j:]
                if check(cand):
                    route = cand
                    break

        # убираем «висячие» pick
        while route and route[-1].kind in ("load", "pickup_shelf"):
            route.pop()
        if not route:
            return None

        # 7) 2-Opt
        route = apply_optimizers(
            route, self.optimizers,
            grid, self._a_star_plan,
            self._initial_carried, capacity
        )

        # 8) Полный путь
        full_path = assemble_full_path(route, start, grid, self._a_star_plan)
        return route, full_path

# -------------------- Farthest Insertion Planner --------------------
class FIPlanner(PathPlanner):
    """
    Farthest Insertion для Open-TSP с precedence & capacity,
    + опция локального улучшения через 2-Opt.
    """
    supports_batch = True

    def __init__(
        self,
        max_points: int = MAX_BATCH_CANDIDATES,
        optimizers: Optional[List[TwoOpt]] = None
    ) -> None:
        self.max_points = max_points
        self._a_star_plan = AStarPlanner().plan
        self._start_free_cap = CAPACITY
        self.optimizers = optimizers or []
        self._initial_carried: Set[int] = set()

    def set_initial_carried(self, carried: List[int]) -> None:
        self._initial_carried = set(carried)

    def set_free_cap(self, cap: int) -> None:
        self._start_free_cap = cap

    def plan(
        self,
        grid: "Grid",
        start: Cell,
        goal: Cell,
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[List[Cell]]:
        return self._a_star_plan(grid, start, goal, allow)

    def plan_batch(
        self,
        grid: "Grid",
        start: Cell,
        candidates: List["Task"],
        allow: Optional[Set[Cell]] = None,
    ) -> Optional[Tuple[List["Task"], List[Cell]]]:
        capacity = self._start_free_cap

        # 1) Фильтрация
        candidates, _, _ = filter_load_and_shelf(candidates, capacity)

        # 2) Словари
        pick_tasks, drop_tasks, unload_to_zone = build_task_dicts(candidates)

        # 3) Полный пакет
        full = process_full_requests(
            pick_tasks, unload_to_zone, start,
            capacity, self._a_star_plan, grid
        )
        if full:
            return full

        # 4) Пары
        pairs = build_pairs(pick_tasks, drop_tasks, unload_to_zone)

        # trim to max_pairs
        max_pairs = self.max_points // 2
        if len(pairs) > max_pairs:
            pairs = pairs[:max_pairs]

        if not pairs:
            return None

        # 5) Проверка
        def check(rt: List[Task]) -> bool:
            return check_route(rt, self._initial_carried, capacity)

        # 6) Инициализация farthest
        cid0, pick0, drop0 = max(
            pairs,
            key=lambda tpl: manhattan(start, tpl[1].goal)
        )
        route = [pick0, drop0]
        pairs = [(c, p, d) for (c, p, d) in pairs if c != cid0]

        def route_cost(rt: List[Task]) -> int:
            c = 0
            pos = start
            for t in rt:
                c += manhattan(pos, t.goal)
                pos = t.goal
            return c

        # 7) Farthest Insertion
        while pairs and len(route) + 2 <= self.max_points:
            farthest = max(
                pairs,
                key=lambda tpl: min(
                    manhattan(t.goal, tpl[1].goal) for t in route
                )
            )
            cid_f, pick_f, drop_f = farthest
            base = route_cost(route)
            best_inc = math.inf
            best_ins = None
            for i in range(len(route) + 1):
                for j in range(i + 1, len(route) + 2):
                    if len(route) + 2 > self.max_points:
                        continue
                    cand = route[:i] + [pick_f] + route[i:]
                    cand = cand[:j] + [drop_f] + cand[j:]
                    if not check(cand):
                        continue
                    inc = route_cost(cand) - base
                    if inc < best_inc:
                        best_inc = inc
                        best_ins = (i, j)
            if best_ins is None:
                break
            i, j = best_ins
            route.insert(i, pick_f)
            route.insert(j, drop_f)
            pairs = [(c, p, d) for (c, p, d) in pairs if c != cid_f]

        # очистка висячих pick
        while route and route[-1].kind in ("load", "pickup_shelf"):
            route.pop()
        if not route:
            return None

        # 8) 2-Opt
        route = apply_optimizers(
            route, self.optimizers,
            grid, self._a_star_plan,
            self._initial_carried, capacity
        )

        # 9) Полный путь
        full_path = assemble_full_path(route, start, grid, self._a_star_plan)
        return route, full_path


def make_planner(name: str) -> PathPlanner:
    """
    Фабрика выбора планировщика.
    Планировщики, умеющие пакетное планирование, объявляют
    class-атрибут supports_batch = True.
    """
    if name == "a_star":
        return AStarPlanner()
    if name == "nn":
        return NNPlanner()
    if name == "nn2opt":
        return NNPlanner(optimizers=[TwoOpt()])
    if name == "gi":
        return GIPlanner()
    if name == "gi2opt":
        return GIPlanner(optimizers=[TwoOpt()])
    if name == "ci":
        return CIPlanner()
    if name == "ci2opt":
        return CIPlanner(optimizers=[TwoOpt()])
    if name == "ri":
        return RIPlanner()
    if name == "ri2opt":
        return RIPlanner(optimizers=[TwoOpt()])
    if name == "fi":
        return FIPlanner()
    if name == "fi2opt":
        return FIPlanner(optimizers=[TwoOpt()])
    logging.warning(f"Unknown planner '{name}', defaulting to A*")
    return AStarPlanner()

# ------------------------------- Карта -------------------------
class Grid:
    """Геометрия склада: стены, стеллажи, зоны."""
    def __init__(self) -> None:
        self.blocks: Set[Cell] = set()
        self.load_cells: List[Cell] = []
        self.unload_cells: List[Cell] = []
        self.shelf_bases: List[Cell] = []
        self.shelf_slots: Set[Cell] = set()
        self._build()

    def _build(self) -> None:
        # стены
        for i in range(GRID_SIZE):
            self.blocks.update({(i, -1), (i, GRID_SIZE), (-1, i), (GRID_SIZE, i)})

        # стеллажи: пары по 2 полки по вертикали, затем вертикальный зазор SHELF_GAP
        start_x = 5
        # две колонки слева
        left_cols = [start_x + c * (SHELF_LEN + SHELF_GAP) for c in range(COLS_PER_SIDE)]
        # две колонки справа через CENTER_GAP
        right_start = start_x + COLS_PER_SIDE * (SHELF_LEN + SHELF_GAP) + CENTER_GAP
        right_cols = [right_start + c * (SHELF_LEN + SHELF_GAP) for c in range(COLS_PER_SIDE)]
        xs = left_cols + right_cols

        # разбиваем  ROWS строк на пары по 2
        initial_y = 4
        ys = [
            initial_y + grp * (2 + SHELF_GAP) + dy
            for grp in range(ROWS // 2)
            for dy in (0, 1)
        ]

        for x in xs:
            for y in ys:
                # база каждой полки
                self.shelf_bases.append((x, y))
                # её слоты
                for dx in range(SHELF_LEN):
                    self.shelf_slots.add((x + dx, y))
                    
        # зоны погрузки / выгрузки
        start_x = (GRID_SIZE - 1 - (ROBOT_COUNT - 1) * 2) // 2
        self.load_cells = [(start_x + 2 * i, GRID_SIZE - 1) for i in range(ROBOT_COUNT)]
        self.unload_cells = [(start_x + 2 * i, 0) for i in range(ROBOT_COUNT)]

    def is_free(self, cell: Cell, allow: Optional[Set[Cell]] = None) -> bool:
        """
        True — клетка проходима для алгоритма планирования.

        • стены        → всегда False;  
        • slot полки   → False, **кроме** случая, когда
          - в `allow` передано явное разрешение (клетка находится
            в списке goal-точек активного робота).
        """
        x, y = cell
        if not (0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE):
            return False
        if cell in self.blocks:
            return False
        if cell in self.shelf_slots and (allow is None or cell not in allow):
            return False
        return True
        
# --------------------------- Полка -----------------------------
class Shelf:
    """Одноуровневая полка из 4 слотов (индекс слева направо)."""

    def __init__(self, base: Cell):
        self.base = base
        self.slots: List[Optional[int]] = [None] * 4           # cargo-id, если груз лежит
        self.reserved: List[Optional[int]] = [None] * 4         # cargo-id, «текущий» резерв
        self.reserved_future: List[Optional[int]] = [None] * 4  # cargo-id, резерв под будущее

    def slot_cell(self, idx: int) -> Cell:
        return self.base[0] + idx, self.base[1]

    def free_slots(self, allow_future: bool = False) -> List[int]:
        """
        Вернуть список *всех* свободных индексов.

        Параметр `allow_future` управляет учётом `reserved_future`
        (аналогично старому free_slot()).
        """
        res: List[int] = []
        for i in range(4):
            if self.slots[i] is not None:
                continue
            if self.reserved[i] is not None:
                continue
            if not allow_future and self.reserved_future[i] is not None:
                continue
            res.append(i)
        return res

    # --- обратная совместимость --------------------------------
    def free_slot(self, allow_future: bool = False) -> Optional[int]:
        """Вернуть *первый* найденный свободный слот."""
        slots = self.free_slots(allow_future)
        return slots[0] if slots else None

# ---------------------------- Груз -----------------------------
@dataclass
class Cargo:
    cid: int
    state: str = "free"                        # free / on_robot / stored / requested
    reserved_by: Optional[int] = None
    future_reserved_by: Optional[int] = None
    request_time: Optional[int] = None         # тик, когда груз стал requested
    operation_start_time: Optional[int] = None # тик, когда груз был поднят (load/pickup)

# ---------------------------- Задача ---------------------------
@dataclass
class Task:
    """
    Базовая атомарная операция робота.

    kind : {'load', 'unload', 'pickup_shelf', 'unload_to_zone'}

    • 'load'  — Pick из Load-Zone  
    • 'pickup_shelf' – Pick с полки  
    • 'unload'       – Drop на полку  
    • 'unload_to_zone' – Drop в Unload-Zone (финальная точка Open-TSP
      маршрута; появляется только в пакетных планах)

    goal  — координата клетки, где выполняется операция.
    Остальные поля нужны только для операций с полкой или грузом.
    """
    kind: str
    goal: Cell
    cargo_id: Optional[int] = None
    shelf: Optional["Shelf"] = None
    slot: Optional[int] = None

# --------------------------- Робот -----------------------------
class Robot:
    _ids = itertools.count(1)

    def __init__(self,
                 start: Cell,
                 load_cell: Cell,
                 unload_cell: Cell,
                 planner: PathPlanner):
        self.rid = next(self._ids)
        self.cell = start
        self.load_cell = load_cell
        self.unload_cell = unload_cell
        self.planner = planner

        # --- «старые» поля -------------------------------------
        self.carried: List[int] = []
        self.path: deque[Cell] = deque()           # маршрут одиночной задачи
        self.task: Optional[Task] = None
        self.busy_to = 0
        self.reserved_slots: Dict[int, Tuple[Shelf, int]] = {}

        # --- новые для пакетного режима ------------------------
        self.plan_tasks: deque[Task] = deque()     # очередь задач batch-плана
        self.plan_path:  deque[Cell] = deque()     # сквозной маршрут batch-плана

    # ---------- состояние --------------------------------------
    def idle(self, tick: int) -> bool:
        """
        Робот считается свободным, только если:
          • не ждёт busy_to,
          • нет активной atomic-задачи (task),
          • ни единой клетки в `path`,
          • ни единой задачи в `plan_tasks` и ни одного шага в `plan_path`,
          • **и** при этом не несёт никакого груза (`carried` пуст).
        Именно в этом состоянии можно строить новый batch-план.
        """
        return (
            self.busy_to <= tick and
            self.task is None and
            not self.path and
            not self.plan_path and
            not self.plan_tasks and
            not self.carried
        )
        
    # ---------- пакетный план ----------------------------------
    def enqueue_plan(
        self,
        tasks: List[Task],
        path: List[Cell],
        sim: "Simulation"
    ) -> None:
        """
        Принимает готовую цепочку задач + сквозной маршрут.

        Первый элемент path может совпадать с текущей позицией – мы
        корректируем это автоматически.
        """
        # защита от дублирующей первой клетки
        if path and path[0] == self.cell:
            path = path[1:]

        self.plan_tasks = deque(tasks)
        self.plan_path  = deque(path)
        self.task = None            # старые одиночные данные обнуляем
        self.path.clear()

        # статистика
        sim.stats["total_route_len"] += len(path)
        sim.stats["routes_done"]     += 1
        sim.stats["tasks_done"]      += len(tasks)

        log_t(sim, logging.DEBUG,
              f"[R{self.rid}] Принят batch-план: {len(tasks)} задач, {len(path)} клеток")

    # ---------- дополнительные утилиты -------------------------
    def route_allow_set(self, tasks: List["Task"]) -> Set[Cell]:
        """
        Сформировать множество slot-клеток, через которые
        *данный* робот имеет право прокладывать маршрут.
        Используется batch-планировщиками.
        """
        allow: Set[Cell] = set()

        # goal-слоты из поступающего пакета задач
        for t in tasks:
            if t.kind in ("unload", "pickup_shelf"):
                allow.add(t.goal)

        # уже забронированные слоты под грузы на роботе
        for _, (sh, idx) in self.reserved_slots.items():
            allow.add(sh.slot_cell(idx))

        return allow

    def free_capacity(self) -> int:
        """
        Остаточная грузоподъёмность робота.

        Используется пакетными планировщиками, чтобы не строить маршрут
        с количеством Pick-операций, превышающим свободные места.
        """
        return CAPACITY - len(self.carried)

    def _abort_plan(self, sim: "Simulation") -> None:
        """
        Полностью отменяет текущий batch-план со всеми резервациями.
        Вызывается при любой нештатной ситуации (перегруз, занятый слот,
        пропавший груз и т.д.).
        """
        # откат резервов, выставленных планировщиком
        for t in list(self.plan_tasks):
            self._rollback_reservations(t, sim)

        self.plan_tasks.clear()
        self.plan_path.clear()
        log_t(sim, logging.WARNING,
              f"[R{self.rid}] Batch-план сброшен из-за ошибки выполнения")

    def _rollback_reservations(self, task: Task, sim: "Simulation") -> None:
        """Сбросить все резервы, выставленные перед планированием."""
        if task.kind == "load":
            if task.cargo_id is not None:
                sim.cargos[task.cargo_id].future_reserved_by = None

        elif task.kind == "pickup_shelf":
            if task.cargo_id is not None:
                sim.cargos[task.cargo_id].reserved_by = None
            if task.shelf and task.slot is not None:
                task.shelf.reserved[task.slot] = None
                task.shelf.reserved_future[task.slot] = None

        elif task.kind == "unload":
            if task.cargo_id is not None:
                self.reserved_slots.pop(task.cargo_id, None)
            if task.shelf and task.slot is not None:
                task.shelf.reserved[task.slot] = None
                task.shelf.reserved_future[task.slot] = None
                
    # --- назначение
    def assign(self, task: Task, sim: "Simulation", use_plan_stats: bool = True, skip_plan: bool = False) -> None:
        self.task = task
        self.path.clear()

        # Лог назначения задачи; теперь для load будет видно cargo_id
        log_t(sim, logging.DEBUG,
              f"[R{self.rid}] Назначена задача: '{task.kind}'. "
              f"Цель: {task.goal}. "
              f"{('Груз:' + str(task.cargo_id)) if task.cargo_id is not None else ''}")

        # выставляем первичные резервы -------------------------
        if task.kind == "unload":
            task.shelf.reserved_future[task.slot] = None
            task.shelf.reserved[task.slot] = task.cargo_id
            self.reserved_slots[task.cargo_id] = (task.shelf, task.slot)
        elif task.kind == "pickup_shelf":
            sim.cargos[task.cargo_id].reserved_by = self.rid
            task.shelf.reserved_future[task.slot] = None
            task.shelf.reserved[task.slot] = task.cargo_id

        if skip_plan:
            return

        # прокладываем маршрут ---------------------------------
        if self.cell != task.goal:
            allow = {task.goal} if task.kind in ("unload", "pickup_shelf") else None
            path = self.planner.plan(sim.grid, self.cell, task.goal, allow)
            if path is None:
                log_t(sim, logging.WARNING, f"[R{self.rid}] НЕТ ПУТИ ДО {task.goal}!")
                # откат 
                self._rollback_reservations(task, sim)
                self.task = None
                return

            self.path.extend(path)
            if use_plan_stats:
                sim.stats["total_route_len"] += len(path)
                sim.stats["routes_done"] += 1
                sim.stats["tasks_done"] += 1

    # ---------- исполнение атомарной операции ------------------
    def _exec_task(self, sim: "Simulation") -> None:
        """
        Выполняет self.task, **предполагая**, что робот уже
        находится в точке task.goal. В конце обнуляет self.task.
        """
        if self.task is None:
            return
        if self.cell != self.task.goal:
            log_t(sim, logging.WARNING,
                  f"[R{self.rid}] Попытка выполнить '{self.task.kind}' вне цели "
                  f"(robot:{self.cell} task:{self.task.goal})")
            return

        k = self.task.kind

        # -------------------- LOAD -----------------------------
        if k == "load":
            if len(self.carried) >= CAPACITY:
                # откат резерва
                if self.task.cargo_id is not None:
                    sim.cargos[self.task.cargo_id].future_reserved_by = None
                log_t(sim, logging.WARNING,
                      f"[R{self.rid}] load – ПРОВАЛ! Предел грузоподъёмности")
                self.busy_to = sim.tick + 1
                self.task = None
                self._abort_plan(sim)
                return

            buf = sim.load_buffers[self.load_cell]
            cid_task = self.task.cargo_id
            cid_picked: Optional[int] = None

            if cid_task is not None and cid_task in buf:
                buf.remove(cid_task)
                cid_picked = cid_task
            elif buf:
                cid_picked = buf.pop(0)

            if cid_picked is None:
                # буфер пуст – снять резерв
                if cid_task is not None:
                    sim.cargos[cid_task].future_reserved_by = None
                log_t(sim, logging.WARNING,
                      f"[R{self.rid}] load – ПРОВАЛ! Буфер пуст")
                self.busy_to = sim.tick + 1
                self.task = None
                self._abort_plan(sim)
                return

            # штатная загрузка
            sim.cargos[cid_picked].state = "on_robot"
            sim.cargos[cid_picked].future_reserved_by = None
            self.carried.append(cid_picked)
            # начало операции
            sim.cargos[cid_picked].operation_start_time = sim.tick
            sim.stats["loaded"] += 1
            self.busy_to = sim.tick + 1
            log_t(sim, logging.DEBUG,
                  f"[R{self.rid}] load – успех: груз {cid_picked}")

        # ------------------- UNLOAD ----------------------------
        elif k == "unload":
            cid, sh, sl = self.task.cargo_id, self.task.shelf, self.task.slot

            if cid not in self.carried:
                # откат резерва
                sh.reserved[sl] = None
                self.reserved_slots.pop(cid, None)
                log_t(sim, logging.WARNING,
                      f"[R{self.rid}] unload – груз {cid} нет на роботе, отмена")
                self.task = None
                self._abort_plan(sim)
                return

            if sh.slots[sl] is not None:
                # слот уже занят – снять резерв
                sh.reserved[sl] = None
                self.reserved_slots.pop(cid, None)
                log_t(sim, logging.WARNING,
                      f"[R{self.rid}] unload – слот {sh.base}[{sl}] занят, отмена")
                self.task = None
                self._abort_plan(sim)
                return

            # штатная выгрузка
            sh.slots[sl] = cid
            sh.reserved[sl] = None
            self.reserved_slots.pop(cid, None)
            sim.cargos[cid].state = "stored"
            self.carried.remove(cid)
            # измеряем время операции
            if sim.cargos[cid].operation_start_time is not None:
                duration = sim.tick - sim.cargos[cid].operation_start_time
                sim.stats["operation_time_total"] += duration
                sim.stats["operation_time_count"] += 1
            sim.stats["to_shelf"] += 1
            self.busy_to = sim.tick + 1
            log_t(sim, logging.DEBUG,
                  f"[R{self.rid}] unload – успех: груз {cid} в слот {sh.base}[{sl}]")

        # --------------- PICKUP_SHELF --------------------------
        elif k == "pickup_shelf":
            cid, sh, sl = self.task.cargo_id, self.task.shelf, self.task.slot

            if len(self.carried) >= CAPACITY:
                # откат резерва
                sh.reserved[sl] = None
                sim.cargos[cid].reserved_by = None
                log_t(sim, logging.WARNING,
                      f"[R{self.rid}] pickup – предел грузоподъёмности, отмена")
                self.busy_to = sim.tick + 1
                self.task = None
                self._abort_plan(sim)
                return

            # --- штатный захват
            if sh.slots[sl] != cid:
                # груз уже исчез – откат резерва и warning
                sh.reserved[sl] = None
                sim.cargos[cid].reserved_by = None
                log_t(sim, logging.WARNING,
                      f"[R{self.rid}] pickup – груз {cid} уже отсутствует в {sh.base}[{sl}]")
                self.busy_to = sim.tick + 1
                self.task = None
                self._abort_plan(sim)
                return
            sh.slots[sl] = None
            sh.reserved[sl] = None
            sim.cargos[cid].state = "on_robot"
            sim.cargos[cid].reserved_by = None
            self.carried.append(cid)
            # начало операции
            sim.cargos[cid].operation_start_time = sim.tick
            self.busy_to = sim.tick + 1
            log_t(sim, logging.DEBUG,
                  f"[R{self.rid}] pickup – успех: груз {cid} с {sh.base}[{sl}]")

        # --------------- UNLOAD_TO_ZONE ------------------------
        elif k == "unload_to_zone":
            delivered = 0
            if self.task.cargo_id is not None:
                cid = self.task.cargo_id
                if cid in self.carried and cid in sim.requested_ids:
                    # измеряем жизнь requested-груза
                    req_time = sim.cargos[cid].request_time
                    if req_time is not None:
                        lifetime = sim.tick - req_time
                        sim.stats["requested_lifetime_total"]   += lifetime
                        sim.stats["requested_delivered_count"]  += 1
                        sim.stats["max_requested_lifetime"]      = max(
                            sim.stats["max_requested_lifetime"], lifetime
                        )
                    # измеряем время операции
                    op_start = sim.cargos[cid].operation_start_time
                    if op_start is not None:
                        duration = sim.tick - op_start
                        sim.stats["operation_time_total"] += duration
                        sim.stats["operation_time_count"] += 1
                        sim.stats["max_operation_time"]   = max(
                            sim.stats["max_operation_time"], duration
                        )
                    # удаляем груз
                    self.carried.remove(cid)
                    sim.cargos.pop(cid, None)
                    sim.requested_ids.remove(cid)
                    delivered = 1
            else:
                for cid in list(self.carried):
                    if cid in sim.requested_ids:
                        req_time = sim.cargos[cid].request_time
                        if req_time is not None:
                            lifetime = sim.tick - req_time
                            sim.stats["requested_lifetime_total"]  += lifetime
                            sim.stats["requested_delivered_count"] += 1
                            sim.stats["max_requested_lifetime"]     = max(
                                sim.stats["max_requested_lifetime"], lifetime
                            )
                        op_start = sim.cargos[cid].operation_start_time
                        if op_start is not None:
                            duration = sim.tick - op_start
                            sim.stats["operation_time_total"]   += duration
                            sim.stats["operation_time_count"]   += 1
                            sim.stats["max_operation_time"]     = max(
                                sim.stats["max_operation_time"], duration
                            )
                        self.carried.remove(cid)
                        sim.cargos.pop(cid, None)
                        sim.requested_ids.remove(cid)
                        delivered += 1

            sim.stats["delivered"] += delivered
            self.busy_to = sim.tick + 1
            log_t(sim, logging.DEBUG,
                  f"[R{self.rid}] unload_to_zone – доставлено {delivered}")

        # --------------- финал ---------------------------------
        self.task = None

        # хвостовой путь после пакета – ошибка планировщика
        if not self.plan_tasks and self.plan_path:
            log_t(sim, logging.WARNING,
                  f"[R{self.rid}] Остался хвостовой plan_path "
                  f"({len(self.plan_path)} клеток) – отброшен")
            self.plan_path.clear()

    # ---------- тик --------------------------------------------
    def tick(self, sim: "Simulation") -> None:
        # 0) пауза после операции
        if self.busy_to > sim.tick:
            return

        # 1) активная задача завершена?
        if self.task is not None and self.cell == self.task.goal:
            self._exec_task(sim)
            return

        # 2) маршрут одиночной задачи
        if self.path:
            self.cell = self.path.popleft()
            sim.stats["cells_moved"] += 1
            return

        # 3) работа с batch-планом
        if self.task is None:
            # 3-a) ещё есть задачи пакета
            if self.plan_tasks:
                # уже стоим на цели следующей операции
                if self.cell == self.plan_tasks[0].goal:
                    nxt = self.plan_tasks.popleft()
                    self.assign(nxt, sim, use_plan_stats=False, skip_plan=True)
                    self._exec_task(sim)
                    return

                # движемся по сквозному пути
                if self.plan_path:
                    self.cell = self.plan_path.popleft()
                    sim.stats["cells_moved"] += 1
                    return

                # задач-то есть, а пути нет – ошибка планировщика
                log_t(sim, logging.WARNING,
                      f"[R{self.rid}] plan_tasks не пуст, а plan_path пуст – сбрасываю пакет")
                self.plan_tasks.clear()
                return

            # 3-b) задач пакета уже нет; хвостового пути быть не должно
            if self.plan_path:
                log_t(sim, logging.WARNING,
                      f"[R{self.rid}] Остался plan_path без задач – маршрут отброшен")
                self.plan_path.clear()

        # 4) есть активная задача, но маршрута нет – критическая ошибка
        if self.task is not None:
            log_t(sim, logging.WARNING,
                  f"[R{self.rid}] Нет маршрута до активной задачи '{self.task.kind}'")


# -------------------------- Диспетчер --------------------------
class Dispatcher:
    def __init__(self, sim: "Simulation"):
        self.sim = sim

    # --- helpers
    def _d(self, r: Robot, c: Cell) -> int:
        return manhattan(r.cell, c)

    def _nearest_requested(self, r: Robot):
        best = None
        best_d = math.inf
        for sh in self.sim.shelves:
            for idx, cid in enumerate(sh.slots):
                if cid is None:
                    continue
                cg = self.sim.cargos[cid]
                if cg.state != "requested" or cg.reserved_by is not None:
                    continue
                d = self._d(r, sh.slot_cell(idx))
                if d < best_d:
                    best_d, best = d, (cg, sh, idx)
        return (*best, best_d) if best else None

    def _free_slot(self, r: Robot) -> List[Tuple[int, Cell, Shelf, int, float]]:
        """
        Вернуть сведения об unload-кандидатах ТОЛЬКО для грузов,
        которые уже находятся на данном роботе и не зарезервированы.

        Формат кортежа:
            (cid, slot_cell, shelf, slot_idx, dist_from_robot)
        """
        outs: List[Tuple[int, Cell, Shelf, int, float]] = []
        for cid in r.carried:
            if cid in r.reserved_slots or cid in self.sim.requested_ids:
                continue
            for sh in self.sim.shelves:
                for idx in sh.free_slots():
                    cell = sh.slot_cell(idx)
                    dist = self._d(r, cell)
                    outs.append((cid, cell, sh, idx, dist))
        return outs

    # --------- генератор кандидатов для batch-планера ----------
    def _collect_batch_candidates(self, r: Robot) -> List[Task]:
        """
        Вернуть полный пул Pick/Drop-кандидатов для пакетного планировщика.
        Содержит:
            1) unload — Drop на полки для уже несёмых грузов
            2a) load   — Pick из Load-Zone
            2b) unload — Drop на полки для *будущих* load-грузов
            3) pickup_shelf — Pick запрошенных грузов
            4) unload_to_zone — Drop в Unload-Zone при нужных условиях
        """
        cand: List[Task] = []

        # --- 1) unload для каждого груза на роботе --------------
        for cid in r.carried:
            if cid in r.reserved_slots or cid in self.sim.requested_ids:
                continue
            for sh in self.sim.shelves:
                for idx in sh.free_slots():
                    cand.append(Task("unload", sh.slot_cell(idx), cid, sh, idx))
        for cid, (sh, sl) in r.reserved_slots.items():
            cand.append(Task("unload", sh.slot_cell(sl), cid, sh, sl))

        # --- 2a) load из собственной зоны ------------------------
        if r.free_capacity():
            for cid in self.sim.load_buffers[r.load_cell]:
                if self.sim.cargos[cid].future_reserved_by is None:
                    cand.append(Task("load", r.load_cell, cid))

        # --- 2b) unload для *будущих* load-грузов ------------------
        if r.planner.supports_batch and r.free_capacity():
            # только что добавленные load-кандидаты
            future_loads = [
                t for t in cand
                if t.kind == "load" and t.cargo_id in self.sim.load_buffers[r.load_cell]
            ]

            max_extra = max(0, MAX_BATCH_CANDIDATES - len(cand))
            # стартовый набор уже занятых ячеек
            used_cells = {t.goal for t in cand if t.kind == "unload"}

            for t_load in future_loads[:max_extra]:
                cid = t_load.cargo_id
                best_slot = None
                best_d = math.inf

                # ищем свободный слот с минимальным расстоянием от Load-Zone
                for sh in self.sim.shelves:
                    for idx in sh.free_slots():
                        cell = sh.slot_cell(idx)
                        if cell in used_cells:
                            continue
                        d = manhattan(r.load_cell, cell)
                        if d < best_d:
                            best_d = d
                            best_slot = (sh, idx, cell)

                # если нашли
                if best_slot:
                    sh, idx, cell = best_slot
                    used_cells.add(cell)
                    cand.append(Task("unload", cell, cid, sh, idx))

        # --- 3) pickup запрошенных грузов -----------------------
        if r.free_capacity():
            for sh in self.sim.shelves:
                for idx, cid in enumerate(sh.slots):
                    if cid is None:
                        continue
                    cg = self.sim.cargos[cid]
                    if cg.state != "requested" or cg.reserved_by is not None:
                        continue
                    cand.append(Task("pickup_shelf", sh.slot_cell(idx), cid, sh, idx))

        # --- 4) unload_to_zone, если уже везём requested-груз 
        #     или есть pickup_shelf в пуле ---
        has_req_pick = any(
            t.kind == "pickup_shelf" and t.cargo_id in self.sim.requested_ids
            for t in cand
        )
        if any(cid in self.sim.requested_ids for cid in r.carried) or has_req_pick:
            cand.append(Task("unload_to_zone", r.unload_cell))

        return cand

    # --- главное ------------------------------------------------
    def dispatch(self) -> None:
        for r in self.sim.robots:
            # --------------------- BATCH-режим ---------------------
            if r.planner.supports_batch:
                if not r.idle(self.sim.tick):
                    continue

                batch_candidates = self._collect_batch_candidates(r)
                if not batch_candidates:
                    continue

                allow = r.route_allow_set(batch_candidates)
                if hasattr(r.planner, "set_free_cap"):
                    r.planner.set_free_cap(r.free_capacity())
                if hasattr(r.planner, "set_initial_carried"):
                    r.planner.set_initial_carried(r.carried)

                try:
                    result = r.planner.plan_batch(
                        self.sim.grid, r.cell, batch_candidates, allow
                    )
                except NotImplementedError:
                    result = None

                if result is None:
                    continue

                tasks_chain, full_path = result
                for t in tasks_chain:
                    if t.kind == "load":
                        self.sim.cargos[t.cargo_id].future_reserved_by = r.rid
                    elif t.kind == "unload":
                        t.shelf.reserved_future[t.slot] = t.cargo_id
                    elif t.kind == "pickup_shelf":
                        self.sim.cargos[t.cargo_id].reserved_by = r.rid
                        t.shelf.reserved[t.slot] = t.cargo_id

                r.enqueue_plan(tasks_chain, full_path, self.sim)
                continue

            # --------------------- SINGLE-режим --------------------
            # если есть активная задача или маршрут — пропускаем
            if r.busy_to > self.sim.tick or r.task is not None or r.path:
                continue

            # 1) расстояния
            dist_load = self._d(r, r.load_cell)
            req_info = self._nearest_requested(r)
            dist_req = req_info[3] if req_info else math.inf
            requested_on_robot = any(cid in self.sim.requested_ids for cid in r.carried)
            dist_unload_zone = self._d(r, r.unload_cell) if requested_on_robot else math.inf

            # 2) зарезервированные слоты
            reserved = None
            dist_reserved = math.inf
            for cid in r.carried:
                if cid not in r.reserved_slots:
                    continue
                sh, sl = r.reserved_slots[cid]
                d = self._d(r, sh.slot_cell(sl))
                if d < dist_reserved:
                    reserved, dist_reserved = (cid, sh, sl), d

            # 3) свободные-unload кандидаты
            free_candidates = self._free_slot(r)
            dist_free = min((t[4] for t in free_candidates), default=math.inf)

            # --- ограничиваем load только при наличии места ---
            total_free_slots = sum(len(sh.free_slots()) for sh in self.sim.shelves)
            non_req_on_robots = sum(
                1
                for robot in self.sim.robots
                for cid in robot.carried
                if cid not in self.sim.requested_ids
            )
            slots_for_new = total_free_slots - non_req_on_robots

            # 4) собираем простые «load/pickup/drop» варианты
            options: List[Tuple[str, float]] = []
            if not r.carried:
                if slots_for_new > 0:
                    options.append(("load", dist_load))
                if req_info:
                    options.append(("pickup", dist_req))
            else:
                if reserved:
                    options.append(("reserved_unload", dist_reserved))
                if free_candidates:
                    options.append(("free_unload", dist_free))
                if req_info and r.free_capacity():
                    options.append(("pickup", dist_req))
                if r.free_capacity() and slots_for_new > 0:
                    options.append(("load", dist_load))
                if requested_on_robot:
                    options.append(("to_unload_zone", dist_unload_zone))

            if not options:
                # нет ни одной допустимой операции
                continue

            # 5) выбираем ближайшую опцию
            job = min(options, key=lambda x: x[1])[0]
            if job == "load":
                buf = self.sim.load_buffers[r.load_cell]
                for cid in buf:
                    if self.sim.cargos[cid].future_reserved_by is None:
                        self.sim.cargos[cid].future_reserved_by = r.rid
                        r.assign(Task("load", r.load_cell, cid), self.sim)
                        break

            elif job == "pickup":
                cg, sh, idx, _ = req_info
                r.assign(Task("pickup_shelf", sh.slot_cell(idx), cg.cid, sh, idx), self.sim)

            elif job == "reserved_unload":
                cid, sh, sl = reserved
                r.assign(Task("unload", sh.slot_cell(sl), cid, sh, sl), self.sim)

            elif job == "free_unload":
                cid_min, cell_min, sh_min, sl_min, _ = min(free_candidates, key=lambda t: t[4])
                r.assign(Task("unload", cell_min, cid_min, sh_min, sl_min), self.sim)

            elif job == "to_unload_zone":
                for cid in list(r.carried):
                    if cid in self.sim.requested_ids:
                        r.assign(Task("unload_to_zone", r.unload_cell, cargo_id=cid), self.sim)
                        break


# --------------------------- Симуляция -------------------------
class Simulation:
    def __init__(self) -> None:
        self.grid = Grid()
        self.tick = 0

        # полки
        self.shelves = [Shelf(b) for b in self.grid.shelf_bases]

        # --- грузы и генератор ID
        self.cargos: Dict[int, Cargo] = {}
        self._cid = itertools.count(1)

        # --- буферы Load-Zone: cell → [cargo_id, …] (макс. 4)
        self.load_buffers: Dict[Cell, List[int]] = {lc: [] for lc in self.grid.load_cells}
        for cell in self.load_buffers:
            self._fill_load_cell(cell)  # первичное наполнение

        self.requested_ids: Set[int] = set()

        # роботы
        self.robots = []
        for i in range(ROBOT_COUNT):
            lc, uc = self.grid.load_cells[i], self.grid.unload_cells[i]
            # стартовые позиции на 1 клетку над load_cell
            start_pos = (lc[0], lc[1] - 1)
            planner = make_planner(ACTIVE_PLANNER)
            self.robots.append(Robot(start_pos, lc, uc, planner))

        self.dispatcher = Dispatcher(self)

        self.stats = dict(
            ticks=0,
            loaded=0,
            to_shelf=0,
            delivered=0,
            total_route_len=0,
            routes_done=0,
            cells_moved=0,
            tasks_done=0,
            requested_lifetime_total=0,
            requested_delivered_count=0,
            operation_time_total=0,
            operation_time_count=0,
            max_requested_lifetime=0,
            max_operation_time=0,
        )

    def _fill_load_cell(self, cell: Cell) -> None:
        """Дозаполнить буфер клетки погрузки до 4 грузов (free)."""
        buf = self.load_buffers[cell]
        while len(buf) < 4:
            cid = next(self._cid)
            self.cargos[cid] = Cargo(cid)  # состояние 'free'
            buf.append(cid)

    # --- тик
    def step(self) -> None:
        # 1) Перед началом тика каждый load_buffer пополняем до 4
        for cell in self.load_buffers:
            self._fill_load_cell(cell)

        # 2) Каждые UNLOAD_REQUEST_FREQ тиков UnloadZone запрашивает случайный stored-груз
        if self.tick % UNLOAD_REQUEST_FREQ == 0:
            stored = [c for c in self.cargos.values() if c.state == "stored"]
            if stored:
                c = random.choice(stored)
                c.state = "requested"
                c.request_time = self.tick
                self.requested_ids.add(c.cid)
                log_t(self, logging.DEBUG,
                      f"UnloadZone запросила груз: {c.cid}")
            else:
                log_t(self, logging.DEBUG,
                      "UnloadZone: нет stored-грузов для запроса")

        # 3) Диспетчер назначает (или не назначает) новую задачу каждому свободному роботу
        self.dispatcher.dispatch()

        # 4) Каждый робот «тик» отрабатывает свою логику (идёт по path или исполняет задачу)
        for r in self.robots:
            r.tick(self)

        # 5) Инкремент тика и сохранение в статистику
        self.tick += 1
        self.stats["ticks"] = self.tick

# ----------------------------- GUI -----------------------------
class GUI:
    def __init__(self, sim: Simulation):
        pygame.init()
        self.sim = sim
        w = GRID_SIZE * CELL_PX + 260
        h = GRID_SIZE * CELL_PX + 140
        self.scr = pygame.display.set_mode((w, h))
        pygame.display.set_caption("Warehouse robots")
        self.font = pygame.font.Font(FONT_NAME, 14)
        self.font_big = pygame.font.Font(FONT_NAME, 16)

        self.btn_start = pygame.Rect(w - 250, GRID_SIZE * CELL_PX + 10, 80, 26)
        self.btn_pause = pygame.Rect(w - 160, GRID_SIZE * CELL_PX + 10, 80, 26)
        self.btn_exit = pygame.Rect(w - 70, GRID_SIZE * CELL_PX + 10, 60, 26)

        self.paused = True
        self.running = True

    def _avg_route(self) -> float:
        s = self.sim.stats
        return s["total_route_len"] / s["tasks_done"] if s["tasks_done"] else 0.0

    def events(self) -> None:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                self.running = False
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                if self.btn_start.collidepoint(e.pos):
                    self.paused = False
                elif self.btn_pause.collidepoint(e.pos):
                    self.paused = not self.paused
                elif self.btn_exit.collidepoint(e.pos):
                    self.running = False

    def draw(self) -> None:
        s = self.sim
        self.scr.fill(CLR_BG)

        # 1) Сетка
        for x in range(GRID_SIZE):
            for y in range(GRID_SIZE):
                pygame.draw.rect(
                    self.scr, CLR_GRID,
                    (*cell_to_px((x, y)), CELL_PX, CELL_PX), 1
                )

        # 2) Стеллажи и грузы на полках
        for sh in s.shelves:
            pygame.draw.rect(
                self.scr, CLR_SHELF,
                (*cell_to_px(sh.base), CELL_PX * SHELF_LEN, CELL_PX)
            )
            for idx, cid in enumerate(sh.slots):
                if cid:
                    col = CLR_CARGO_REQ if cid in s.requested_ids else CLR_CARGO
                    pygame.draw.rect(
                        self.scr, col,
                        (*cell_to_px(sh.slot_cell(idx)), CELL_PX, CELL_PX)
                    )

        # 3) Зоны (Load / Unload)
        for c in s.grid.load_cells:
            pygame.draw.rect(
                self.scr, CLR_LOAD,
                (*cell_to_px(c), CELL_PX, CELL_PX)
            )
        for c in s.grid.unload_cells:
            pygame.draw.rect(
                self.scr, CLR_UNLOAD,
                (*cell_to_px(c), CELL_PX, CELL_PX)
            )

        # 4) Грузы в Load-Zone (до 4 на каждую клетку)
        offs = [(2, 2), (CELL_PX - 8, 2), (2, CELL_PX - 8), (CELL_PX - 8, CELL_PX - 8)]
        for cell in s.grid.load_cells:
            buf = s.load_buffers[cell]
            base_px = cell_to_px(cell)
            for i, cid in enumerate(buf[:4]):
                ox, oy = offs[i]
                pygame.draw.rect(
                    self.scr, CLR_CARGO,
                    (base_px[0] + ox, base_px[1] + oy, 6, 6)
                )

        # 5) Роботы и грузы на них
        for r in s.robots:
            px = cell_to_px(r.cell)
            pygame.draw.rect(self.scr, CLR_ROBOT, (*px, CELL_PX, CELL_PX))
            self.scr.blit(
                self.font.render(str(r.rid), True, (255, 255, 255)),
                (px[0] + 3, px[1] + 1)
            )
            for i, cid in enumerate(r.carried[:CAPACITY]):
                ox, oy = offs[i]
                col = CLR_CARGO_REQ if cid in s.requested_ids else CLR_CARGO
                pygame.draw.rect(
                    self.scr, col,
                    (px[0] + ox, px[1] + oy, 6, 6)
                )

        # 6) Статистика
        bx = GRID_SIZE * CELL_PX + 10
        y = 10
        self.scr.blit(
            self.font_big.render("Статистика", True, (230, 230, 230)),
            (bx, y)
        )
        y += 22
        avg_req = (s.stats["requested_lifetime_total"] / s.stats["requested_delivered_count"]
                   if s.stats["requested_delivered_count"] else 0.0)
        avg_op  = (s.stats["operation_time_total"]   / s.stats["operation_time_count"]
                   if s.stats["operation_time_count"]   else 0.0)
        max_req = s.stats["max_requested_lifetime"]
        max_op  = s.stats["max_operation_time"]

        lines = [
            f"Тики: {s.stats['ticks']}",
            f"Загружено: {s.stats['loaded']}",
            f"На полки: {s.stats['to_shelf']}",
            f"На полках: {len([c for c in s.cargos.values() if c.state=='stored'])}",
            f"В выгрузку: {s.stats['delivered']}",
            f"СР. маршрут: {self._avg_route():.1f}",
            f"СР. жизнь req: {avg_req:.1f}",
            f"MAX жизнь req: {max_req}",
            f"СР. время опер.: {avg_op:.1f}",
            f"MAX время опер.: {max_op}",
            f"Клеток: {s.stats['cells_moved']}",
        ]
        for ln in lines:
            self.scr.blit(self.font.render(ln, True, (230, 230, 230)), (bx, y))
            y += 18

        # 7) Информация о роботах
        y += 6
        self.scr.blit(self.font_big.render("Роботы", True, (230, 230, 230)), (bx, y))
        y += 22
        for r in s.robots:
            desc = f"R{r.rid}: {r.carried} | {r.task.kind if r.task else '-'}"
            self.scr.blit(self.font.render(desc, True, (230, 230, 230)), (bx, y))
            y += 18

        # 8) Кнопки управления
        for rect, txt in ((self.btn_start, "Запуск"), 
                          (self.btn_pause, "Пауза"), 
                          (self.btn_exit, "Выход")):
            pygame.draw.rect(self.scr, (90, 90, 90), rect)
            self.scr.blit(self.font.render(txt, True, (255, 255, 255)), (rect.x + 8, rect.y + 6))

        pygame.display.flip()

# ----------------------------- main ----------------------------
def main() -> None:
    logging.basicConfig(level=logging.DEBUG,
                        format="%(asctime)s %(levelname)s: %(message)s",
                        datefmt="%H:%M:%S")
    sim = Simulation()
    gui = GUI(sim)
    clk = pygame.time.Clock()
    acc = 0.0

    while gui.running and sim.tick < TICKS_BEFORE_QUIT:
        dt = clk.tick(FPS) / 1000.0
        gui.events()
        if not gui.paused:
            acc += dt
            while acc >= TICK_DURATION:
                sim.step()
                acc -= TICK_DURATION
        gui.draw()

    pygame.quit()
    print("=========== STATS ===========")
    print(f"========== {ACTIVE_PLANNER} ==========")
    for k, v in sim.stats.items():
        if k == "total_route_len":
            print(f"{k}: {v} (avg={gui._avg_route():.1f})")
        else:
            print(f"{k}: {v}")
    if sim.stats["requested_delivered_count"]:
        avg_req = sim.stats["requested_lifetime_total"] / sim.stats["requested_delivered_count"]
        print(f"СР. время жизни requested-груза: {avg_req:.1f} тиков")
    if sim.stats["operation_time_count"]:
        avg_op = sim.stats["operation_time_total"] / sim.stats["operation_time_count"]
        print(f"СР. время операции: {avg_op:.1f} тиков")
    if sim.stats["requested_delivered_count"]:
        print(f"MAX время жизни requested-груза: {sim.stats['max_requested_lifetime']} тиков")
    if sim.stats["operation_time_count"]:
        print(f"MAX время операции: {sim.stats['max_operation_time']} тиков")
    print("=============================")
    sys.exit(0)

if __name__ == "__main__":
    main()