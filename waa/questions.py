"""Question sets: the 8 attribute templates or LLM-generated yes/no questions.

A question set holds two tables over (question, object):

* ``T_robot[q, g]``: the robot's belief about whether the answer is "yes" when the goal is g.
  Information gain and the belief update use this table.
* ``T_true[q, g]``: the answer the person actually gives (before answer noise).

For the templates both tables are identical. For LLM questions, ``T_robot`` comes from the
objects the LLM *said* would get a "yes", and ``T_true`` comes from evaluating the question's
meaning (a small predicate the LLM also writes) on the real scene. Where the two disagree the
LLM mis-grounded the question; ``grounding_accuracy`` measures how often that happens.
"""
import numpy as np
from .config import N_OBJECTS
from .env import QUESTIONS, question_text, truth_matrix


class QuestionSet:
    def __init__(self, texts, T_robot, T_true, source, meta=None):
        self.texts = list(texts)
        self.T_robot = np.asarray(T_robot, dtype=bool)
        self.T_true = np.asarray(T_true, dtype=bool)
        self.source = source            # "template", "llm", "llm (perfect grounding)", "template fallback"
        self.meta = meta or {}
        assert self.T_robot.shape == self.T_true.shape == (len(self.texts), N_OBJECTS)

    def __len__(self):
        return len(self.texts)

    @property
    def grounding_accuracy(self):
        """Fraction of (question, object) labels the robot has right."""
        return float((self.T_robot == self.T_true).mean())

    @property
    def question_accuracy(self):
        """Fraction of questions whose whole yes-set is right."""
        return float((self.T_robot == self.T_true).all(axis=1).mean())

    def perfectly_grounded(self):
        """Same questions, but the robot knows the true yes-sets (isolates grounding errors)."""
        return QuestionSet(self.texts, self.T_true, self.T_true, self.source + " (perfect grounding)",
                           self.meta)


def template_set(layout):
    T = truth_matrix(layout)
    return QuestionSet([question_text(q) for q in QUESTIONS], T, T, "template")


# ---- predicate language for LLM questions ------------------------------------------------
# A predicate is JSON describing what the question means, evaluated per object:
#   {"attr": "type"|"color"|"side", "value": ...}
#   {"row_max": r}  object row <= r (rows 0..14, row 0 is the back of the counter)
#   {"row_min": r}  object row >= r
#   {"col_max": c}  object column <= c  (column 0 is the far left)
#   {"col_min": c}  object column >= c
#   {"near": j, "within": k}  Manhattan distance to object j is <= k (object j itself counts)
#   {"any_of": [p, ...]}, {"all_of": [p, ...]}, {"not": p}

class PredicateError(ValueError):
    pass


def eval_predicate(pred, layout, g):
    if not isinstance(pred, dict) or not pred:
        raise PredicateError(f"predicate must be a non-empty object: {pred!r}")
    r, c = layout.objects[g]
    if "attr" in pred:
        attr = {"type": layout.types, "color": layout.colors, "side": layout.sides}.get(pred["attr"])
        if attr is None:
            raise PredicateError(f"unknown attr {pred['attr']!r}")
        return attr[g] == str(pred.get("value", "")).lower()
    if "row_max" in pred:
        return r <= int(pred["row_max"])
    if "row_min" in pred:
        return r >= int(pred["row_min"])
    if "col_max" in pred:
        return c <= int(pred["col_max"])
    if "col_min" in pred:
        return c >= int(pred["col_min"])
    if "near" in pred:
        j = int(pred["near"])
        if not 0 <= j < N_OBJECTS:
            raise PredicateError(f"near: bad object id {j}")
        rj, cj = layout.objects[j]
        return abs(r - rj) + abs(c - cj) <= int(pred.get("within", 2))
    if "any_of" in pred:
        return any(eval_predicate(p, layout, g) for p in _list(pred["any_of"]))
    if "all_of" in pred:
        return all(eval_predicate(p, layout, g) for p in _list(pred["all_of"]))
    if "not" in pred:
        return not eval_predicate(pred["not"], layout, g)
    raise PredicateError(f"unknown predicate {pred!r}")


def _list(x):
    if not isinstance(x, list) or not x:
        raise PredicateError("any_of / all_of need a non-empty list")
    return x


MIN_LLM_QUESTIONS = 4


def build_llm_set(layout, response, max_questions=16):
    """Validate a parsed LLM response ({"questions": [...]}) into a QuestionSet.

    Dropped: malformed entries, unknown predicates, bad object ids, questions whose true answer
    is the same for every object (no information), and duplicates of an earlier question's true
    yes-set. If fewer than MIN_LLM_QUESTIONS survive, the 8 templates are used instead.
    """
    texts, rob, tru, dropped = [], [], [], []
    seen = set()
    for item in (response or {}).get("questions", [])[:max_questions * 2]:
        try:
            text = str(item["text"]).strip()
            ids = item["yes_objects"]
            if not text or not isinstance(ids, list):
                raise PredicateError("missing text or yes_objects")
            ids = {int(i) for i in ids}
            if not ids <= set(range(N_OBJECTS)):
                raise PredicateError(f"yes_objects out of range: {sorted(ids)}")
            truth = np.array([eval_predicate(item["predicate"], layout, g) for g in range(N_OBJECTS)])
        except (KeyError, TypeError, ValueError) as e:
            dropped.append((str(item)[:80], f"invalid: {e}"))
            continue
        if truth.all() or not truth.any():
            dropped.append((text, "same answer for every object"))
            continue
        key = truth.tobytes()
        if key in seen:
            dropped.append((text, "duplicate of an earlier question"))
            continue
        seen.add(key)
        texts.append(text)
        rob.append([g in ids for g in range(N_OBJECTS)])
        tru.append(truth)
        if len(texts) >= max_questions:
            break
    meta = {"dropped": dropped, "n_proposed": len((response or {}).get("questions", []))}
    if len(texts) < MIN_LLM_QUESTIONS:
        fb = template_set(layout)
        fb.source, fb.meta = "template fallback", meta
        return fb
    return QuestionSet(texts, rob, tru, "llm", meta)
