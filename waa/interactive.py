"""Step-by-step episode where a real person replaces the simulated one.

Same loop as waa.episode.run_episode, in the same order, but the person's moves and yes/no
answers come from a user (for the live demo):

    ep = LiveEpisode(policy, layout, goal, start, beta=2.0, eps=0.1, c=1.0, qset=qs)
    ep.move(a)          # the robot decides first; if it asks, ep.pending holds the question
    ep.answer(True)     # the user's yes/no answer to ep.pending

beta and eps are the robot's model of people (how directly they walk, how often they answer
wrongly); the user is free to walk and answer however they like.
"""
import numpy as np
from .config import R_CORRECT, P_WRONG, W_STEP, L_LATE, MAX_QUESTIONS, T_MAX
from .belief import Belief
from .episode import Ctx
from .questions import template_set

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))          # up, down, left, right
MOVE_NAMES = ("up", "down", "left", "right")


class LiveEpisode:
    def __init__(self, policy, layout, goal, start, *, beta, eps, c, qset=None, seed=0):
        self.policy, self.layout, self.goal, self.c = policy, layout, goal, c
        self.qset = qset or template_set(layout)
        self.T, self.T_true = self.qset.T_robot, self.qset.T_true
        self.belief = Belief(layout, beta, eps)
        self.ctx = Ctx(layout, self.T, self.belief, c, np.random.default_rng([seed, 7919]))
        self.pos = tuple(start)
        self.ctx.person_cell = self.pos
        policy.reset(self.ctx)
        self.reward, self.done, self.outcome, self.steps = 0.0, False, None, None
        self.pending = None            # the log entry of a question waiting for the user's answer
        self.fetched = None
        self.log = [dict(t=0, cell=self.pos, b=self.belief.b.copy(), action="start")]
        self.path = [self.pos]

    # ---- what the user may do ------------------------------------------------------------
    def can_move(self, a):
        r, c = self.pos
        dr, dc = MOVES[a]
        nr, nc = r + dr, c + dc
        return 0 <= nr < self.layout.free.shape[0] and 0 <= nc < self.layout.free.shape[1] \
            and bool(self.layout.free[nr, nc])

    def move(self, a):
        """The user moves one step. The robot decides BEFORE seeing the move, as in run_episode."""
        if self.done or self.pending is not None or not self.can_move(a):
            return None
        ctx, bel = self.ctx, self.belief
        action = self.policy.decide(ctx)
        if action == "ask" and ctx.n_questions >= MAX_QUESTIONS:
            action = "watch"
        entry = dict(t=ctx.t, b=bel.b.copy(), action=action, cell=self.pos, state=ctx.state)
        if action == "act":
            top, _ = bel.top()
            travel = int(self.layout.travel[top])
            correct = top == self.goal
            self.reward += (R_CORRECT if correct else -P_WRONG) - W_STEP * travel
            self.outcome, self.steps, self.done, self.fetched = \
                ("correct" if correct else "wrong"), ctx.t + travel, True, top
            entry["fetch"] = top
            self.log.append(entry)
            return entry
        cell = self.pos
        dr, dc = MOVES[a]
        self.pos = (cell[0] + dr, cell[1] + dc)
        self.path.append(self.pos)
        entry["move"] = MOVE_NAMES[a]
        q = None
        if action == "ask":
            q = self.policy.choose_question(ctx)
            entry["ig"] = float(bel.info_gain(self.T[q]))
            ctx.n_questions += 1
            ctx.asked.append(q)
            self.reward -= ctx.n_questions * self.c
        self.reward -= W_STEP
        bel.predict()
        bel.update_motion(cell, a)
        self.log.append(entry)
        if q is not None:
            entry.update(question=q, qtext=self.qset.texts[q])
            self.pending = entry                      # wait for answer()
            return entry
        self._end_step()
        return entry

    def answer(self, yes):
        """The user's yes/no answer to the pending question."""
        e = self.pending
        if e is None:
            return
        self.pending = None
        q = e["question"]
        e["answer"] = bool(yes)
        e["truthful"] = bool(yes) == bool(self.T_true[q, self.goal])
        e["label_ok"] = bool(self.T[q, self.goal] == self.T_true[q, self.goal])
        self.belief.update_answer(self.T[q], bool(yes))
        self._end_step()

    # ---- internals ------------------------------------------------------------------------
    def _end_step(self):
        self.ctx.t += 1
        self.ctx.person_cell = self.pos
        if self.pos == tuple(self.layout.objects[self.goal]) or self.ctx.t >= T_MAX:
            self.reward += L_LATE
            self.outcome, self.steps, self.done = "late", self.ctx.t, True

    @property
    def t(self):
        return self.ctx.t

    @property
    def n_questions(self):
        return self.ctx.n_questions
