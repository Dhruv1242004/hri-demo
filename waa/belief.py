"""Robot belief over the 10 objects: HMM prediction + Bayesian ToM motion update + answer update,
expected information gain for question selection, and the compact belief summary (MDP state)."""
import numpy as np
from .config import N_OBJECTS, EPS_FLOOR, CONF_LOW, CONF_HIGH, PLAUSIBLE, MAX_QUESTIONS


def entropy(b):
    p = b[b > 0]
    return float(-(p * np.log2(p)).sum())


class Belief:
    """b(g) over goals, using the robot's ASSUMED beta_hat, eps_hat and switch probability."""

    def __init__(self, layout, beta_hat, eps_hat, p_switch_hat=0.0):
        self.layout = layout
        self.L = layout.move_likelihoods(beta_hat)
        self.eps_hat = max(eps_hat, EPS_FLOOR)
        self.p_sw = p_switch_hat
        self.b = np.full(N_OBJECTS, 1.0 / N_OBJECTS)

    def predict(self):
        """HMM transition: stay with prob 1-p, switch uniformly to another goal with prob p."""
        if self.p_sw > 0:
            self.b = (1 - self.p_sw) * self.b + self.p_sw * (1 - self.b) / (N_OBJECTS - 1)

    def update_motion(self, cell, a):
        r, c = cell
        self.b = self.b * self.L[:, r, c, a]
        self._norm()

    def answer_lik(self, truth_row, yes):
        match = truth_row == yes
        return np.where(match, 1 - self.eps_hat, self.eps_hat)

    def update_answer(self, truth_row, yes):
        self.b = self.b * self.answer_lik(truth_row, yes)
        self._norm()

    def _norm(self):
        s = self.b.sum()
        self.b = self.b / s if s > 0 else np.full(N_OBJECTS, 1.0 / N_OBJECTS)

    # ---- information gain ------------------------------------------------------------
    def info_gain(self, truth_row):
        """IG(q) = H(b) - sum_y P(y | b, q) H(b | y, q)."""
        h0 = entropy(self.b)
        exp_h = 0.0
        for yes in (True, False):
            lik = self.answer_lik(truth_row, yes)
            joint = self.b * lik
            py = joint.sum()
            if py > 0:
                exp_h += py * entropy(joint / py)
        return h0 - exp_h

    def best_question(self, T, exclude=()):
        gains = np.array([self.info_gain(T[q]) if q not in exclude else -1 for q in range(len(T))])
        q = int(np.argmax(gains))
        return q, float(gains[q])

    # ---- summary --------------------------------------------------------------------
    def top(self):
        return int(np.argmax(self.b)), float(self.b.max())


def proximity(layout, b, cell):
    """Urgency feature: grid distance from the person to the current top object.
    far (>= 8 steps) = 0, mid (4-7) = 1, near (<= 3) = 2. Without it the policy cannot tell an
    early low-confidence moment from one just before the person reaches the goal."""
    d = layout.dist[int(np.argmax(b)), cell[0], cell[1]]
    return 0 if d >= 8 else (1 if d >= 4 else 2)


def summarize(b, n_questions, prox):
    """Compact MDP state: confidence (3) x plausible count (3) x questions asked (4) x
    proximity (3) = 108 states. Not all are reachable (e.g. high confidence with >= 4
    plausible objects is impossible)."""
    top = b.max()
    conf = 0 if top < CONF_LOW else (1 if top <= CONF_HIGH else 2)
    n_pl = int((b >= PLAUSIBLE).sum())
    plaus = 0 if n_pl >= 4 else (1 if n_pl >= 2 else 2)
    qn = min(n_questions, MAX_QUESTIONS)
    return ((conf * 3 + plaus) * 4 + qn) * 3 + prox


N_STATES = 108
CONF_NAMES = ("low", "med", "high")
PLAUS_NAMES = ("many", "few", "one")
PROX_NAMES = ("far", "mid", "near")


def state_parts(s):
    """Returns (conf, plaus, questions, proximity)."""
    prox = s % 3
    s //= 3
    qn = s % 4
    s //= 4
    return s // 3, s % 3, qn, prox
