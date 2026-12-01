"""Run one episode of the Watch / Ask / Act loop and return its metrics."""
import numpy as np
from .config import (R_CORRECT, P_WRONG, W_STEP, L_LATE, ASK_WHICH_MULT, MAX_QUESTIONS, T_MAX)
from .questions import template_set
from .human import SimHuman
from .belief import Belief, summarize, proximity


class Ctx:
    """Everything a policy may look at. The true goal is NOT exposed (except to the oracle)."""
    def __init__(self, layout, T, belief, c, rng):
        self.layout, self.T, self.belief, self.c, self.rng = layout, T, belief, c, rng
        self.n_questions, self.t, self.asked = 0, 0, []
        self.person_cell = None

    @property
    def state(self):
        return summarize(self.belief.b, self.n_questions,
                         proximity(self.layout, self.belief.b, self.person_cell))


def run_episode(policy, layout, goal, start, *, beta, eps, c, beta_hat=None, eps_hat=None,
                p_switch=0.0, p_switch_hat=None, seed=0, force_wrong_first=False, trace=False,
                qset=None):
    """Simulate one episode. Ask takes one time step: the person keeps moving and the answer
    arrives at the end of that step. Any fetch ends the episode. If the person reaches their
    target first, the episode ends as 'late' (help came too late).

    qset: the question set (default: the 8 templates). The robot ranks questions and updates
    its belief with qset.T_robot; the person answers from qset.T_true."""
    beta_hat = beta if beta_hat is None else beta_hat
    eps_hat = eps if eps_hat is None else eps_hat
    p_switch_hat = p_switch if p_switch_hat is None else p_switch_hat
    qset = qset or template_set(layout)
    T, T_true = qset.T_robot, qset.T_true
    human = SimHuman(layout, goal, start, beta, eps, p_switch, seed)
    human.force_wrong_first = force_wrong_first
    belief = Belief(layout, beta_hat, eps_hat, p_switch_hat)
    ctx = Ctx(layout, T, belief, c, np.random.default_rng([seed, 7919]))
    ctx.person_cell = human.pos
    policy.reset(ctx)

    reward, igs, t_correct, tr = 0.0, [], None, []
    outcome, steps = None, None
    n_mislabeled = 0

    # Special reference policies
    if getattr(policy, "oracle", False):
        g = human.goal
        travel = int(layout.travel[g])
        return _result(policy, "correct", travel, R_CORRECT - W_STEP * travel, 0, igs, 0,
                       1.0, tr)
    if getattr(policy, "ask_which", False):
        # One open-ended question at t=0: exact answer, cost 3c, then fetch.
        g = human.goal
        travel = int(layout.travel[g])
        r = -W_STEP - ASK_WHICH_MULT * c + R_CORRECT - W_STEP * travel
        return _result(policy, "correct", 1 + travel, r, 1, igs, 1, 1.0, tr)

    while True:
        top, ptop = belief.top()
        if t_correct is None and top == human.goal:
            t_correct = ctx.t
        elif top != human.goal:
            t_correct = None
        action = policy.decide(ctx)
        if action == "ask" and ctx.n_questions >= MAX_QUESTIONS:
            action = "watch"
        if trace:
            tr.append(dict(t=ctx.t, b=belief.b.copy(), action=action, cell=human.pos,
                           state=ctx.state, goal=human.goal))
        if action == "act":
            travel = int(layout.travel[top])
            correct = top == human.goal
            reward += (R_CORRECT if correct else -P_WRONG) - W_STEP * travel
            outcome, steps = ("correct" if correct else "wrong"), ctx.t + travel
            break
        # watch or ask: the person moves one step
        cell = human.pos
        a = human.step()
        q = None
        if action == "ask":
            q = policy.choose_question(ctx)
            igs.append(belief.info_gain(T[q]))
            ctx.n_questions += 1
            ctx.asked.append(q)
            reward -= ctx.n_questions * c          # k-th question costs k*c
        reward -= W_STEP
        belief.predict()
        belief.update_motion(cell, a)
        if q is not None:
            yes = human.answer(T_true[q])
            belief.update_answer(T[q], yes)
            if T[q, human.goal] != T_true[q, human.goal]:
                n_mislabeled += 1          # robot's label for the true goal is wrong
            if trace:
                tr[-1]["question"], tr[-1]["answer"] = q, yes
                tr[-1]["qtext"] = qset.texts[q]
        ctx.t += 1
        ctx.person_cell = human.pos
        if human.arrived() or ctx.t >= T_MAX:
            reward += L_LATE
            outcome, steps = "late", ctx.t
            break
    out = _result(policy, outcome, steps, reward, ctx.n_questions, igs, t_correct,
                  float(belief.b[human.goal]), tr)
    out["mislabeled_asks"] = n_mislabeled
    return out


def _result(policy, outcome, steps, reward, nq, igs, t_correct, b_true, tr):
    return dict(policy=policy.name, outcome=outcome, steps=steps, reward=reward,
                questions=nq, ig_per_q=(float(np.mean(igs)) if igs else np.nan),
                t_correct=t_correct, b_true=b_true, mislabeled_asks=0, trace=tr)
