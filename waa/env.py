"""Grid-world layouts: 15x15 counter, 10 attributed objects in two clusters, blocked cells.

Coordinates are (row, col) with row 0 at the top. The person starts near the bottom edge,
at least 6 grid steps from every object; the robot has a fixed home cell on the bottom row.
"""
from collections import deque
import numpy as np
from .config import GRID, N_OBJECTS, TYPES, COLORS, SIDES

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))   # up, down, left, right
MOVE_NAMES = ("up", "down", "left", "right")
ROBOT_HOME = (14, 7)


def bfs(grid_free, src):
    """Shortest-path distance (4-connected) from src to every free cell; inf where unreachable."""
    d = np.full((GRID, GRID), np.inf)
    d[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID and 0 <= nc < GRID and grid_free[nr, nc] and d[nr, nc] == np.inf:
                d[nr, nc] = d[r, c] + 1
                q.append((nr, nc))
    return d


class Layout:
    """One randomized scene. Holds objects, attributes, blocked cells and precomputed distances."""

    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.seed = seed
        while True:
            if self._try_build(rng):
                break

    def _try_build(self, rng):
        free = np.ones((GRID, GRID), dtype=bool)
        # Blocked cells in the middle band (rows 7-10) so paths are not trivial
        for _ in range(6):
            free[rng.integers(7, 11), rng.integers(2, 13)] = False
        # Two clusters of 5 objects each (rows 1-6): left cols 1-5, right cols 9-13
        cells = []
        for cols in ((1, 6), (9, 14)):
            pool = [(r, c) for r in range(1, 7) for c in range(*cols)]
            idx = rng.choice(len(pool), 5, replace=False)
            cells += [pool[i] for i in idx]
        # Attributes: 8 distinct (type, color) combos + 2 duplicates = exactly two look-alike pairs.
        combos = [(t, c) for t in TYPES for c in COLORS]
        order = rng.permutation(len(combos))[:8]
        distinct = [combos[i] for i in order]
        # Pair A: both copies in the same cluster (only motion can separate them);
        # Pair B: one copy per cluster (the side question can separate them).
        a, b = distinct[0], distinct[1]
        left_attrs = [a, a, b] + distinct[2:4]
        right_attrs = [b] + distinct[4:8]
        left_attrs = [left_attrs[i] for i in rng.permutation(5)]
        right_attrs = [right_attrs[i] for i in rng.permutation(5)]
        attrs = left_attrs + right_attrs
        self.objects = cells
        self.types = [t for t, _ in attrs]
        self.colors = [c for _, c in attrs]
        self.sides = [SIDES[0]] * 5 + [SIDES[1]] * 5
        self.free = free
        # Distances from every object cell (used for the person's Q-values and robot travel)
        self.dist = np.stack([bfs(free, o) for o in cells])          # (10, 15, 15)
        if not np.isfinite(self.dist[:, ROBOT_HOME[0], ROBOT_HOME[1]]).all():
            return False
        # Person start: bottom rows, not the robot home, >= 6 steps from every object, all reachable
        starts = [(r, c) for r in (13, 14) for c in range(GRID)
                  if free[r, c] and (r, c) != ROBOT_HOME
                  and np.isfinite(self.dist[:, r, c]).all() and (self.dist[:, r, c] >= 6).all()]
        if not starts:
            return False
        self.start_cells = starts
        self.travel = self.dist[:, ROBOT_HOME[0], ROBOT_HOME[1]].astype(int)  # robot home -> object
        self._lik_cache = {}
        return True

    def valid_moves(self, cell):
        r, c = cell
        out = []
        for i, (dr, dc) in enumerate(MOVES):
            nr, nc = r + dr, c + dc
            if 0 <= nr < GRID and 0 <= nc < GRID and self.free[nr, nc]:
                out.append((i, (nr, nc)))
        return out

    def move_likelihoods(self, beta):
        """Table L[g, r, c, a] = P(a | s=(r,c), goal g) for a Boltzmann-rational person.

        P(a | s, g) is proportional to exp(beta * Q_g(s, a)) with Q_g(s, a) = -(1 + d_g(s')).
        Invalid moves get probability 0. Cached per beta.
        """
        key = round(float(beta), 6)
        if key in self._lik_cache:
            return self._lik_cache[key]
        L = np.zeros((N_OBJECTS, GRID, GRID, 4))
        for r in range(GRID):
            for c in range(GRID):
                if not self.free[r, c]:
                    continue
                vm = self.valid_moves((r, c))
                if not vm:
                    continue
                idx = [i for i, _ in vm]
                nxt = np.array([self.dist[:, nr, nc] for _, (nr, nc) in vm]).T   # (10, n_valid)
                q = -beta * (1.0 + nxt)
                q -= q.max(axis=1, keepdims=True)
                p = np.exp(q)
                p /= p.sum(axis=1, keepdims=True)
                L[:, r, c, idx] = p
        self._lik_cache[key] = L
        return L

    def describe(self, g):
        return f"{self.colors[g]} {self.types[g]} ({self.sides[g]})"


# Question templates: 3 types + 3 colors + 2 sides = 8 yes/no questions
QUESTIONS = [("type", t) for t in TYPES] + [("color", c) for c in COLORS] + [("side", s) for s in SIDES]


def question_text(q):
    kind, val = q
    if kind == "type":
        return f"Is it a {val}?"
    if kind == "color":
        return f"Is it {val}?"
    return f"Is it on the {val}?"


def truth_matrix(layout):
    """T[q, g] = True if the honest answer to question q is 'yes' when the goal is g."""
    T = np.zeros((len(QUESTIONS), N_OBJECTS), dtype=bool)
    for qi, (kind, val) in enumerate(QUESTIONS):
        attr = {"type": layout.types, "color": layout.colors, "side": layout.sides}[kind]
        T[qi] = [a == val for a in attr]
    return T


def make_layouts(n, base_seed):
    return [Layout(base_seed + i) for i in range(n)]
