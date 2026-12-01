"""Simulated person: hidden target, Boltzmann-rational movement, noisy yes/no answers.

Separate random streams are used for movement, answers and goal switches, so the person's
trajectory is identical across policies until the episode ends (paired comparisons).
"""
import numpy as np
from .config import N_OBJECTS


class SimHuman:
    def __init__(self, layout, goal, start, beta, eps, p_switch, seed):
        self.layout, self.goal, self.pos = layout, goal, start
        self.beta, self.eps, self.p_switch = beta, eps, p_switch
        ss = np.random.SeedSequence(seed)
        m, a, s = ss.spawn(3)
        self.move_rng = np.random.default_rng(m)
        self.ans_rng = np.random.default_rng(a)
        self.sw_rng = np.random.default_rng(s)
        self.L = layout.move_likelihoods(beta)
        self.force_wrong_first = False
        self.n_answers = 0

    def step(self):
        """Possibly switch goal, then take one Boltzmann-rational move. Returns the move index."""
        if self.p_switch > 0 and self.sw_rng.random() < self.p_switch:
            others = [g for g in range(N_OBJECTS) if g != self.goal]
            self.goal = others[self.sw_rng.integers(len(others))]
        r, c = self.pos
        p = self.L[self.goal, r, c]
        a = int(self.move_rng.choice(4, p=p))
        dr, dc = ((-1, 0), (1, 0), (0, -1), (0, 1))[a]
        self.pos = (r + dr, c + dc)
        return a

    def arrived(self):
        return self.pos == self.layout.objects[self.goal]

    def answer(self, truth_row):
        """Truthful answer with probability 1 - eps, flipped with probability eps."""
        honest = bool(truth_row[self.goal])
        flip = self.ans_rng.random() < self.eps
        if self.force_wrong_first and self.n_answers == 0:
            flip = True          # conflicting-evidence stress test: first answer is wrong
        self.n_answers += 1
        return (not honest) if flip else honest
