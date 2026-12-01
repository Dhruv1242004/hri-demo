"""Watch, Ask, or Act? Streamlit app.

Runs the project's own Python code (waa/) in the browser:
  Play                 interactive simulator (you can be the person); JavaScript port, checked against waa/
  Python simulator     one episode with waa.episode.run_episode, replayed step by step
  Compare policies     many paired episodes with the real policies and learned tables

Run locally:  streamlit run app.py
"""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

from waa.config import GRID
from waa.env import make_layouts, ROBOT_HOME
from waa.episode import run_episode
from waa.policies import MDPPolicy, MyopicVOI, ThresholdIG, MotionOnly, RandomQuestion, AskWhich, Oracle
from waa.questions import template_set, build_llm_set
from waa.llm import get_response, generate_live, GROQ_MODELS
from waa.interactive import LiveEpisode

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from run_all import episode_spec   # the study's paired-episode generator
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
TEST_SEED = 5000
BETAS, EPSS, CS = (0.5, 2.0, 10.0), (0.0, 0.1, 0.2), (0.25, 0.5, 1.0, 2.0, 4.0)
FILL = {"red": "#d9473b", "blue": "#2f6fd0", "green": "#23955f"}
MARK = {"cup": "o", "bowl": "s", "bottle": "^"}
ACOL = {"watch": "#56606a", "ask": "#0d0f11", "act": "#e8251a"}
POLS = ["Watch/Ask/Act (learned)", "Myopic VOI", "Threshold + IG", "Motion-only", "Random question",
        "Learned, random question (ablation)", "Ask-which (reference)", "Oracle (upper bound)"]

st.set_page_config(page_title="HRI DEMO", page_icon="🤖", layout="wide")


@st.cache_resource
def layouts():
    return make_layouts(20, TEST_SEED)


@st.cache_resource
def qsets():
    return {"Templates (8)": {l.seed: template_set(l) for l in layouts()},
            "LLM questions": {l.seed: build_llm_set(l, get_response(l)) for l in layouts()}}


@st.cache_data
def tables():
    return {(m["beta"], m["eps"]): {float(c): t for c, t in m["tables"].items()}
            for m in json.load(open(os.path.join(RES, "policy_tables.json")))}


@st.cache_data
def taus():
    """Threshold + IG's tau, tuned per condition on training layouts (results/threshold_taus.json)."""
    return {(t["beta"], t["eps"], t["c"]): float(t["tau"])
            for t in json.load(open(os.path.join(RES, "threshold_taus.json")))}


LIVE = "LLM, live (Groq)"


def groq_key():
    """GROQ_API_KEY from Streamlit secrets (hosted app) or the environment (local runs)."""
    try:
        k = st.secrets.get("GROQ_API_KEY")
        if k:
            return k
    except Exception:
        pass
    return os.environ.get("GROQ_API_KEY")


def live_panel(lay):
    """Generate this layout's questions with a live Groq call; returns the QuestionSet to use."""
    store = st.session_state.setdefault("live", {})
    key = groq_key()
    c1, c2 = st.columns([1, 2])
    model = c1.selectbox("Groq model", GROQ_MODELS, help="Free tier. gpt-oss-20b is faster; 120b labels more carefully.")
    if not key:
        c2.warning("No GROQ_API_KEY in this app's secrets yet, so the saved LLM questions are used.")
    elif c2.button("Generate questions now", type="primary"):
        with st.spinner(f"Asking {model} for questions about Layout {layouts().index(lay) + 1}…"):
            try:
                resp, raw, secs = generate_live(lay, "groq", model, api_key=key)
                store[lay.seed] = dict(qs=build_llm_set(lay, resp), model=model, secs=secs, error=None)
            except Exception as e:
                msg = str(e)
                if "429" in msg:
                    msg = "Groq's free rate limit was reached; wait about a minute and try again."
                store[lay.seed] = dict(qs=None, model=model, secs=None, error=msg)
    live = store.get(lay.seed)
    if live and live["error"]:
        st.error(f"Live call failed: {live['error']} Using the saved LLM questions instead.")
    if live and live["qs"] is not None:
        qs = live["qs"]
        if qs.source == "template fallback":
            st.warning(f"{live['model']} returned fewer than 4 usable questions, so this layout uses the 8 templates.")
            return qs
        n_prop, n_drop = qs.meta.get("n_proposed", len(qs)), len(qs.meta.get("dropped", []))
        st.success(f"{len(qs)} questions from **{live['model']}** in {live['secs']:.1f} s "
                   f"({n_prop} proposed, {n_drop} dropped by validation). Labels correct for the real scene: "
                   f"**{qs.grounding_accuracy:.0%}** of question-object pairs; "
                   f"{qs.question_accuracy:.0%} of questions fully right.")
        rows = []
        for i, t in enumerate(qs.texts):
            said = [g for g in range(10) if qs.T_robot[i, g]]
            true = [g for g in range(10) if qs.T_true[i, g]]
            rows.append({"question": t, "LLM says yes for": ", ".join(map(str, said)),
                         "actually yes for": ", ".join(map(str, true)), "grounded": "✓" if said == true else "✗"})
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("The robot reasons with the LLM's labels; the person (you, or the simulated person) answers "
                   "from the real scene, so a ✗ question can mislead the robot.")
        return qs
    return qsets()["LLM questions"][lay.seed]


def make_policy(name, beta, eps, c):
    t = np.array(tables()[(beta, eps)][c])
    return {"Watch/Ask/Act (learned)": lambda: MDPPolicy(t),
            "Myopic VOI": MyopicVOI, "Threshold + IG": lambda: ThresholdIG(taus()[(beta, eps, c)]),
            "Motion-only": MotionOnly, "Random question": RandomQuestion,
            "Learned, random question (ablation)": lambda: MDPPolicy(t, "Ours, random question", random_question=True),
            "Ask-which (reference)": AskWhich, "Oracle (upper bound)": Oracle}[name]()


def desc(lay, g):
    return f"{lay.colors[g]} {lay.types[g]} ({lay.sides[g]})"


def draw(lay, goal, trace, k):
    step = trace[min(k, len(trace) - 1)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [1, 1]})
    ax.imshow(~lay.free, cmap=matplotlib.colors.ListedColormap(["#f3f5f7", "#8b949c"]),
              extent=(-0.5, GRID - 0.5, GRID - 0.5, -0.5))
    ax.set_xticks(np.arange(-0.5, GRID, 1), minor=True); ax.set_yticks(np.arange(-0.5, GRID, 1), minor=True)
    ax.grid(which="minor", color="#dde2e6", lw=0.5); ax.tick_params(which="both", length=0)
    ax.set_xticks([]); ax.set_yticks([])
    for g, (r, c) in enumerate(lay.objects):
        ax.scatter(c, r, marker=MARK[lay.types[g]], s=170, color=FILL[lay.colors[g]], edgecolor="white", zorder=3)
        if g == goal:
            ax.scatter(c, r, s=520, facecolor="none", edgecolor="#0d0f11", linewidth=2, zorder=2)
        ax.text(c + 0.45, r - 0.45, str(g), fontsize=7, color="#56606a")
    path = [x["cell"] for x in trace[:k + 1]]
    ax.plot([p[1] for p in path], [p[0] for p in path], color="#0d0f11", alpha=0.45, lw=1.6)
    ax.scatter(step["cell"][1], step["cell"][0], s=150, color="#0d0f11", zorder=4)
    ax.scatter(ROBOT_HOME[1], ROBOT_HOME[0], marker="P", s=200, color="#2f6fd0", zorder=4)
    if step["action"] == "act":
        top = int(np.argmax(step["b"])); tr_, tc_ = lay.objects[top]
        ax.annotate("", (tc_, tr_), (ROBOT_HOME[1], ROBOT_HOME[0]),
                    arrowprops=dict(arrowstyle="->", color="#e8251a", lw=2, ls="--"))
    ax.set_xlim(-0.5, GRID - 0.5); ax.set_ylim(GRID - 0.5, -0.5)
    ax.set_title("● cup  ■ bowl  ▲ bottle · circled = goal · ✚ robot", fontsize=9, color="#56606a", loc="left")
    b = step["b"]
    bars = bx.barh(range(10), b, color=[FILL[lay.colors[g]] for g in range(10)])
    bars[goal].set_edgecolor("#0d0f11"); bars[goal].set_linewidth(2)
    bx.set_yticks(range(10)); bx.set_yticklabels([f"{g}: {desc(lay, g)}" for g in range(10)], fontsize=8)
    bx.invert_yaxis(); bx.set_xlim(0, 1); bx.axvline(0.85, color="#bdbdbd", ls=":", lw=1)
    bx.set_xlabel("robot's belief before this decision")
    for s in ("top", "right"):
        bx.spines[s].set_visible(False)
    fig.tight_layout()
    return fig


st.title("HRI DEMO")
st.caption("**Watch, Ask, or Act?** A robot infers which of 10 look-alike objects a person wants from their movement and yes/no answers, "
           "and decides each step whether to watch, ask, or fetch. COSC 6397 Human-Robot Interaction project.")
sim, play, comp = st.tabs(["Python simulator", "Play (browser version)", "Compare policies"])

with play:
    st.markdown("Click an object to set the goal and an empty cell to set the start. Switch **Who plays the person** to "
                "**You are the person** to walk with the arrow keys (click the board first) and answer the robot yourself. "
                "This tab is the JavaScript port of `waa/`, checked step by step against the Python code.")
    page = os.path.join(ROOT, "web", "index.html")
    if os.path.exists(page):
        components.html(open(page, encoding="utf-8").read(), height=2250, scrolling=True)
    else:
        st.warning("web/index.html is missing: run `python web/export_data.py . && python web/build.py`.")

with sim:
    who = st.radio("Who plays the person", ["You (live)", "Simulated person (automatic)"], horizontal=True,
                   help="You: walk with the arrow buttons and answer the robot's questions yourself. "
                        "Simulated: the project's model of a person walks and answers (10% of answers wrong).")
    live_mode = who.startswith("You")
    st.markdown("Runs the project's Python code step by step: **you** are the person." if live_mode else
                "Runs **one episode with the project's Python code** (`waa.episode.run_episode`) and replays it.")
    c1, c2, c3, c4 = st.columns(4)
    li = c1.selectbox("Layout (unseen test layouts)", range(20), format_func=lambda i: f"Layout {i + 1}")
    lay = layouts()[li]
    goal = c1.selectbox("Your goal (secret from the robot)" if live_mode else "Person's goal", range(10), index=3,
                        format_func=lambda g: f"{g}: {desc(lay, g)}")
    pol_name = c2.selectbox("Robot's policy", POLS[:6] if live_mode else POLS)
    qsrc = c2.radio("Question source", list(qsets()) + [LIVE], horizontal=True)
    beta = c3.select_slider("Predictability β" + (" (robot's model of you)" if live_mode else ""), BETAS, value=2.0)
    eps = c3.select_slider("Answer error rate ε" + (" (robot's model of you)" if live_mode else ""), EPSS, value=0.1)
    c = c4.select_slider("Interruption cost c", CS, value=0.5 if live_mode else 1.0)
    seed = c4.number_input("Random seed", 0, 10 ** 6, 7)
    free = [(r, cc) for r in range(GRID) for cc in range(GRID)
            if lay.free[r, cc] and (r, cc) not in [tuple(o) for o in lay.objects]]
    mode = st.radio("Person starts", ["At the front of the counter (as in the study)", "Any cell I choose"], horizontal=True)
    if mode.startswith("At"):
        start = lay.start_cells[seed % len(lay.start_cells)]
    else:
        start = st.selectbox("Start cell (row, column)", free, index=len(free) - 1)
    qset = live_panel(lay) if qsrc == LIVE else qsets()[qsrc][lay.seed]

    if live_mode:
        if st.button("Start a new episode", type="primary"):
            st.session_state.you = dict(ep=LiveEpisode(make_policy(pol_name, beta, eps, c), lay, goal, tuple(start),
                                                       beta=beta, eps=eps, c=c, qset=qset, seed=int(seed)),
                                        li=li, goal=goal)
        Y = st.session_state.get("you")
        if Y is None:
            st.info("Pick your goal above (the robot can't see it), then press **Start a new episode**. "
                    "Walk with the arrow buttons; when the robot asks, answer Yes or No, truthfully or not.")
        else:
            ep, lay_y = Y["ep"], layouts()[Y["li"]]
            left, right = st.columns([3, 2])
            with right:
                last = ep.log[-1]
                if ep.pending is not None:
                    st.markdown(f"#### The robot asks: “{ep.pending['qtext']}”")
                    b1, b2 = st.columns(2)
                    b1.button("Yes", type="primary", width="stretch", on_click=ep.answer, args=(True,), key="ans_yes")
                    b2.button("No", width="stretch", on_click=ep.answer, args=(False,), key="ans_no")
                    st.caption(f"Your goal: {desc(lay_y, Y['goal'])}. Answer truthfully, or lie to test the robot.")
                elif ep.done:
                    msg = {"correct": f"✅ The robot fetched the **{desc(lay_y, ep.fetched)}**: your object.",
                           "wrong": f"❌ The robot fetched the **{desc(lay_y, ep.fetched)}**, but you wanted the "
                                    f"**{desc(lay_y, Y['goal'])}**.",
                           "late": "⏱️ You reached your object before the robot helped: too late."}[ep.outcome]
                    st.markdown(f"#### {msg}")
                    st.caption("Press **Start a new episode** to play again.")
                else:
                    did = {"start": "The robot is watching. Take your first step.",
                           "watch": "The robot **watched** your last step.",
                           "ask": "The robot asked a question (see the log)."}.get(last["action"], "")
                    st.markdown(did)
                    st.markdown("**Walk one step:**")
                    r1 = st.columns(3)
                    r1[1].button("↑", width="stretch", on_click=ep.move, args=(0,), disabled=not ep.can_move(0), key="mv_u")
                    r2 = st.columns(3)
                    r2[0].button("←", width="stretch", on_click=ep.move, args=(2,), disabled=not ep.can_move(2), key="mv_l")
                    r2[1].button("↓", width="stretch", on_click=ep.move, args=(1,), disabled=not ep.can_move(1), key="mv_d")
                    r2[2].button("→", width="stretch", on_click=ep.move, args=(3,), disabled=not ep.can_move(3), key="mv_r")
                m = st.columns(3)
                m[0].metric("Step", ep.steps if ep.done else ep.t)
                m[1].metric("Questions", ep.n_questions)
                m[2].metric("Reward", f"{ep.reward:.1f}")
            with left:
                pic = [dict(cell=p, b=ep.belief.b, action="watch") for p in ep.path]
                if ep.fetched is not None:
                    pic[-1]["action"] = "act"
                st.pyplot(draw(lay_y, Y["goal"], pic, len(pic) - 1), clear_figure=True)
            rows = [{"t": e["t"], "robot": e["action"], "you moved": e.get("move", ""),
                     "question": e.get("qtext", ""),
                     "your answer": ("yes" if e["answer"] else "no") if "answer" in e else ("…" if "qtext" in e else ""),
                     "true for your goal?": ("" if "answer" not in e else "yes" if e["truthful"] else "no (you lied)")}
                    for e in ep.log[1:]]
            if rows:
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        if st.button("Run episode", type="primary"):
            res = run_episode(make_policy(pol_name, beta, eps, c), lay, goal, tuple(start), beta=beta, eps=eps, c=c,
                              seed=int(seed), trace=True, qset=qset)
            st.session_state.ep = dict(res=res, li=li, goal=goal)
        if "ep" in st.session_state:
            E = st.session_state.ep; res, lay_e = E["res"], layouts()[E["li"]]
            m = st.columns(5)
            m[0].metric("Outcome", res["outcome"]); m[1].metric("Reward", f"{res['reward']:.1f}")
            m[2].metric("Steps", res["steps"]); m[3].metric("Questions", res["questions"])
            m[4].metric("Final belief in goal", f"{res['b_true']:.2f}")
            tr = res["trace"]
            if tr:
                asked = [x for x in tr if "qtext" in x]
                if asked:
                    st.markdown("**Questions the robot asked:** " + " · ".join(
                        f"t={x['t']}: “{x['qtext']}” → {'yes' if x['answer'] else 'no'}" for x in asked))
                else:
                    st.info("The robot asked no questions in this episode: watching was enough. "
                            "Lower the interruption cost c (e.g. 0.25) to see it ask.")
                k = st.slider("Step", 0, len(tr) - 1, len(tr) - 1)
                s_ = tr[k]
                line = f"**t = {s_['t']}: {s_['action'].upper()}**"
                if s_["action"] == "ask":
                    line += f" · “{s_.get('qtext', '')}” → {'yes' if s_['answer'] else 'no'}"
                st.markdown(line)
                st.pyplot(draw(lay_e, E["goal"], tr, k), clear_figure=True)
                st.dataframe(pd.DataFrame([{"t": x["t"], "action": x["action"], "question": x.get("qtext", ""),
                                            "answer": ("yes" if x["answer"] else "no") if "answer" in x else "",
                                            "top guess": desc(lay_e, int(np.argmax(x["b"]))),
                                            "belief in goal": round(float(x["b"][E["goal"]]), 3)} for x in tr]),
                             hide_index=True, width="stretch")
            else:
                st.info("This policy has no step-by-step trace (it acts immediately).")

with comp:
    st.markdown("Runs every chosen policy on the **same simulated people** (paired episodes on the 20 unseen layouts) "
                "with the project's Python code.")
    c1, c2, c3, c4 = st.columns(4)
    beta2 = c1.select_slider("β ", BETAS, value=2.0); eps2 = c2.select_slider("ε ", EPSS, value=0.1)
    c_2 = c3.select_slider("c ", CS, value=1.0); n = c4.select_slider("People", [50, 100, 200, 500], value=100)
    chosen = st.multiselect("Policies", POLS, default=POLS[:5])
    q2 = st.radio("Question source ", list(qsets()), horizontal=True)
    if st.button("Run comparison", type="primary") and chosen:
        rows, bar = [], st.progress(0.0)
        for j, name in enumerate(chosen):
            pol = make_policy(name, beta2, eps2, c_2)
            for i in range(n):
                l, g, s0, sd = episode_spec(i, layouts(), TEST_SEED)
                r = run_episode(pol, l, g, s0, beta=beta2, eps=eps2, c=c_2, seed=sd, qset=qsets()[q2][l.seed])
                rows.append(dict(policy=name, reward=r["reward"], outcome=r["outcome"], questions=r["questions"],
                                 steps=r["steps"]))
            bar.progress((j + 1) / len(chosen))
        df = pd.DataFrame(rows)
        out = df.groupby("policy").agg(mean_reward=("reward", "mean"), sd=("reward", "std"),
                                       correct=("outcome", lambda o: (o == "correct").mean()),
                                       wrong=("outcome", lambda o: (o == "wrong").mean()),
                                       late=("outcome", lambda o: (o == "late").mean()),
                                       questions=("questions", "mean"), steps=("steps", "mean"))
        out["ci95"] = 1.96 * out.sd / np.sqrt(n)
        out = out.drop(columns="sd").sort_values("mean_reward", ascending=False)
        st.session_state.cmp = out
    if "cmp" in st.session_state:
        out = st.session_state.cmp
        fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(out) + 0.9), dpi=110)
        o = out.iloc[::-1]
        ax.barh(o.index, o.mean_reward, xerr=o.ci95, color=["#e8251a" if "learned" in i else "#56606a" for i in o.index],
                error_kw=dict(ecolor="#0d0f11", lw=1))
        ax.axvline(0, color="#bdbdbd", lw=1); ax.set_xlabel("mean reward ± 95% CI (higher is better)")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        fig.tight_layout(); st.pyplot(fig, clear_figure=True, width="content")
        st.dataframe(out.style.format({"mean_reward": "{:.2f}", "ci95": "±{:.2f}", "correct": "{:.0%}",
                                       "wrong": "{:.0%}", "late": "{:.0%}", "questions": "{:.2f}", "steps": "{:.1f}"}),
                     width="stretch")
        st.caption("These are the same episodes the study uses (episode i is identical across policies), "
                   "so with 500 people and template questions the numbers equal the report's.")
