"""Decision policies: the learned MDP policy and the baselines from the proposal."""
import numpy as np
from .config import (CONF_LOW, CONF_HIGH, MAX_QUESTIONS, R_CORRECT, P_WRONG, W_STEP)


class Policy:
    name = "base"
    def reset(self, ctx): pass
    def decide(self, ctx): raise NotImplementedError
    def choose_question(self, ctx):
        q, _ = ctx.belief.best_question(ctx.T)
        return q


class MotionOnly(Policy):
    """Never asks; acts once confidence is high."""
    name = "Motion-only"
    def decide(self, ctx):
        return "act" if ctx.belief.b.max() > CONF_HIGH else "watch"


class AskWhich(Policy):
    """Asks the open-ended 'Which one?' once (exact answer, cost 3c), then acts."""
    name = "Ask-which"
    ask_which = True


class Oracle(Policy):
    """Knows the goal and fetches it immediately: best achievable steps."""
    name = "Oracle"
    oracle = True


class RandomQuestion(Policy):
    """Asks a random yes/no question whenever confidence is low; acts when high; else watches."""
    name = "Random question"
    def decide(self, ctx):
        top = ctx.belief.b.max()
        if top > CONF_HIGH:
            return "act"
        if top < CONF_LOW and ctx.n_questions < MAX_QUESTIONS:
            return "ask"
        return "watch"
    def choose_question(self, ctx):
        return int(ctx.rng.integers(len(ctx.T)))


class ThresholdIG(Policy):
    """Asks the highest-IG question while confidence is below tau (max 3 questions), otherwise acts.
    It never compares asking with watching. tau is tuned on training layouts."""
    name = "Threshold + IG"
    def __init__(self, tau=0.8):
        self.tau = tau
    def decide(self, ctx):
        if ctx.belief.b.max() >= self.tau:
            return "act"
        if ctx.n_questions < MAX_QUESTIONS:
            return "ask"
        return "watch"


def act_value(b):
    """Immediate expected value of fetching the top object (travel cost excluded: roughly constant)."""
    p = b.max()
    return R_CORRECT * p - P_WRONG * (1 - p)


class MyopicVOI(Policy):
    """Greedy one-step lookahead: compare acting now with the expected act value after one more
    observation (watch) or after the best question (ask), net of their costs."""
    name = "Myopic VOI"
    def decide(self, ctx):
        bel, b = ctx.belief, ctx.belief.b
        v_act = act_value(b)
        # Watch: expected act value after the person's next move (robot's own motion model)
        r, c = ctx.person_cell
        P = bel.L[:, r, c, :]                    # (goals, 4)
        pa = (b[:, None] * P).sum(0)
        v_watch = -W_STEP
        for a in range(4):
            if pa[a] > 1e-12:
                v_watch += pa[a] * act_value(b * P[:, a] / pa[a])
        best, best_v = "act", v_act
        if v_watch > best_v:
            best, best_v = "watch", v_watch
        if ctx.n_questions < MAX_QUESTIONS:
            q, _ = bel.best_question(ctx.T)
            v_ask = -W_STEP - (ctx.n_questions + 1) * ctx.c
            for yes in (True, False):
                joint = b * bel.answer_lik(ctx.T[q], yes)
                py = joint.sum()
                if py > 0:
                    v_ask += py * act_value(joint / py)
            if v_ask > best_v:
                best = "ask"
        return best


class MDPPolicy(Policy):
    """Learned Watch/Ask/Act policy: looks up the action for the current belief-summary state."""
    def __init__(self, table, name="Watch/Ask/Act (ours)", random_question=False):
        self.table = table              # array of action strings, indexed by state
        self.name = name
        self.random_question = random_question
    def decide(self, ctx):
        return self.table[ctx.state]
    def choose_question(self, ctx):
        if self.random_question:
            return int(ctx.rng.integers(len(ctx.T)))
        return super().choose_question(ctx)
