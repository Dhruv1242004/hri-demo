"""Belief-summary MDP: estimate transitions from training-layout rollouts, solve with value
iteration; plus a tabular Q-learning check that learns in the simulator directly."""
import numpy as np
from .config import (R_CORRECT, P_WRONG, W_STEP, L_LATE, MAX_QUESTIONS, GAMMA, T_MAX)
from .env import truth_matrix
from .human import SimHuman
from .belief import Belief, summarize, proximity, N_STATES, state_parts

LATE = N_STATES          # absorbing terminal index used in the transition counts
A_WATCH, A_ASK, A_ACT = 0, 1, 2
ANAMES = np.array(["watch", "ask", "act"])
BUCKET_P = (0.30, 0.68, 0.92)    # fallback P(correct) for an unvisited state's act value


class SummaryModel:
    """Counts N[s, a, s'] for watch/ask, plus counterfactual act outcomes at every visited state."""

    def __init__(self):
        self.N = np.zeros((N_STATES, 2, N_STATES + 1))
        self.act_sum = np.zeros(N_STATES)     # sum of (correct?R:-P) - w*travel
        self.act_n = np.zeros(N_STATES)

    def collect(self, layouts, n_episodes, beta, eps, p_switch, seed, ask_prob=0.35,
                behavior=None, explore=0.3):
        """Rollouts in the robot's ASSUMED world (beta, eps). At each visited state we record what
        fetching the top object would have earned (counterfactual act sample).

        behavior=None: pure exploration - choose watch or ask at random and never act, so every
        action is tried in every reachable state.
        behavior=table: follow the current policy (acting ends the rollout) but take a random
        watch/ask action with probability `explore`; this matches the state-visit distribution
        the policy actually produces (iterated model estimation)."""
        rng = np.random.default_rng(seed)
        for ep in range(n_episodes):
            lay = layouts[rng.integers(len(layouts))]
            T = truth_matrix(lay)
            goal = int(rng.integers(10))
            start = lay.start_cells[rng.integers(len(lay.start_cells))]
            h = SimHuman(lay, goal, start, beta, eps, p_switch, int(rng.integers(1 << 31)))
            bel = Belief(lay, beta, eps, p_switch)
            nq, t = 0, 0
            while True:
                s = summarize(bel.b, nq, proximity(lay, bel.b, h.pos))
                top, _ = bel.top()
                self.act_sum[s] += (R_CORRECT if top == h.goal else -P_WRONG) - W_STEP * lay.travel[top]
                self.act_n[s] += 1
                if behavior is not None and rng.random() >= explore:
                    choice = behavior[s]
                    if choice == "act":
                        break
                    a = A_ASK if (choice == "ask" and nq < MAX_QUESTIONS) else A_WATCH
                else:
                    a = A_ASK if (nq < MAX_QUESTIONS and rng.random() < ask_prob) else A_WATCH
                cell = h.pos
                mv = h.step()
                bel.predict()
                bel.update_motion(cell, mv)
                if a == A_ASK:
                    q, _ = bel.best_question(T)
                    bel.update_answer(T[q], h.answer(T[q]))
                    nq += 1
                t += 1
                if h.arrived() or t >= T_MAX:
                    self.N[s, a, LATE] += 1
                    break
                self.N[s, a, summarize(bel.b, nq, proximity(lay, bel.b, h.pos))] += 1
        return self

    def merged(self, other, w_other):
        """Counts of self plus w_other * counts of other (used to keep exploration data as a prior)."""
        m = SummaryModel()
        m.N = self.N + w_other * other.N
        m.act_sum = self.act_sum + w_other * other.act_sum
        m.act_n = self.act_n + w_other * other.act_n
        return m

    def solve(self, c, gamma=GAMMA, iters=500):
        """Value iteration for ask cost c. Returns (policy table of action names, Q array)."""
        Q = np.full((N_STATES, 3), -np.inf)
        r_act = np.empty(N_STATES)
        mean_travel_cost = W_STEP * 14
        for s in range(N_STATES):
            if self.act_n[s] > 0:
                r_act[s] = self.act_sum[s] / self.act_n[s]
            else:
                p = BUCKET_P[state_parts(s)[0]]
                r_act[s] = R_CORRECT * p - P_WRONG * (1 - p) - mean_travel_cost
        tot = self.N.sum(-1)                       # (S, 2)
        P = np.divide(self.N, tot[..., None], out=np.zeros_like(self.N), where=tot[..., None] > 0)
        V = np.zeros(N_STATES + 1)                 # V[LATE] = 0 (terminal)
        for _ in range(iters):
            Vn = V.copy()
            for s in range(N_STATES):
                qn = state_parts(s)[2]
                q = [-np.inf, -np.inf, r_act[s]]
                for a in (A_WATCH, A_ASK):
                    if tot[s, a] == 0 or (a == A_ASK and qn >= MAX_QUESTIONS):
                        continue
                    cost = -W_STEP - ((qn + 1) * c if a == A_ASK else 0.0)
                    q[a] = cost + P[s, a, LATE] * L_LATE + gamma * (P[s, a, :N_STATES] @ V[:N_STATES])
                Q[s] = q
                Vn[s] = max(q)
            if np.max(np.abs(Vn - V)) < 1e-8:
                V = Vn
                break
            V = Vn
        return ANAMES[np.argmax(Q, axis=1)], Q


def q_learning(layouts, n_episodes, beta, eps, c, seed, alpha=0.1, p_switch=0.0):
    """Tabular Q-learning over the same 36 summary states, with decaying epsilon-greedy
    exploration and real (terminal) act outcomes. Model-free check on value iteration."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((N_STATES, 3))
    for ep in range(n_episodes):
        explore = max(0.05, 1.0 - ep / (0.7 * n_episodes))
        lay = layouts[rng.integers(len(layouts))]
        T = truth_matrix(lay)
        goal = int(rng.integers(10))
        start = lay.start_cells[rng.integers(len(lay.start_cells))]
        h = SimHuman(lay, goal, start, beta, eps, p_switch, int(rng.integers(1 << 31)))
        bel = Belief(lay, beta, eps, p_switch)
        nq, t = 0, 0
        s = summarize(bel.b, nq, proximity(lay, bel.b, h.pos))
        while True:
            allowed = [A_WATCH, A_ACT] + ([A_ASK] if nq < MAX_QUESTIONS else [])
            if rng.random() < explore:
                a = allowed[rng.integers(len(allowed))]
            else:
                a = max(allowed, key=lambda x: Q[s, x])
            if a == A_ACT:
                top, _ = bel.top()
                r = (R_CORRECT if top == h.goal else -P_WRONG) - W_STEP * lay.travel[top]
                Q[s, a] += alpha * (r - Q[s, a])
                break
            r = -W_STEP
            cell = h.pos
            mv = h.step()
            bel.predict()
            bel.update_motion(cell, mv)
            if a == A_ASK:
                q, _ = bel.best_question(T)
                bel.update_answer(T[q], h.answer(T[q]))
                nq += 1
                r -= nq * c
            t += 1
            if h.arrived() or t >= T_MAX:
                Q[s, a] += alpha * (r + L_LATE - Q[s, a])
                break
            s2 = summarize(bel.b, nq, proximity(lay, bel.b, h.pos))
            nxt = [A_WATCH, A_ACT] + ([A_ASK] if nq < MAX_QUESTIONS else [])
            Q[s, a] += alpha * (r + GAMMA * max(Q[s2, x] for x in nxt) - Q[s, a])
            s = s2
    table = ANAMES[np.argmax(np.where(_mask(), Q, -np.inf), axis=1)]
    return table, Q


def _mask():
    m = np.ones((N_STATES, 3), dtype=bool)
    for s in range(N_STATES):
        if state_parts(s)[2] >= MAX_QUESTIONS:
            m[s, A_ASK] = False
    return m


def learn_policy(layouts, beta, eps, c, n_explore, n_iter, seed, rounds=2, p_switch=0.0,
                 base=None):
    """Iterated model estimation: exploration model -> solve -> re-collect under the current
    policy (30% exploration) -> merge with the exploration data -> re-solve; repeat."""
    base = base or SummaryModel().collect(layouts, n_explore, beta, eps, p_switch, seed)
    table, Q = base.solve(c)
    model = base
    for k in range(rounds):
        on = SummaryModel().collect(layouts, n_iter, beta, eps, p_switch, seed + 1000 * (k + 1),
                                    behavior=table)
        model = on.merged(base, 0.25)
        table, Q = model.solve(c)
    return table, Q, model, base
