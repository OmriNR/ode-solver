import random
from itertools import islice

import streamlit as st
import sympy as sp

from assistant.parser import parse_expression, parse_ode
from assistant.practice import (
    _ode_text, diagnose_answer, diagnose_ivp_answer, hint_steps, laplace_hint_steps,
    random_constant_coeff, random_ivp, random_rhs,
)
from ui.common import C, ROOT_KINDS, SYNTAX_HELP, ode_latex

TOPICS = {"general": "פתרון כללי (מקדמים קבועים)", "laplace": "בעיית התחלה (התמרת לפלס)"}
ss = st.session_state


def new_question():
    topic = current_topic()
    if topic == "laplace":
        coeffs, b, ics, kind = random_ivp()
    else:
        coeffs, kind = random_constant_coeff()
        b = random_rhs(coeffs) if random.random() < 0.5 else 0
        ics = None
    ss.q = dict(topic=topic, coeffs=coeffs, kind=kind, b=b, ics=ics, hints=0, hint_list=[], done=False)
    ss.asked += 1


def _steps(q):
    if q["topic"] == "laplace":
        return laplace_hint_steps(q["coeffs"], q["b"], q["ics"])
    return hint_steps(q["coeffs"], q["b"])


def shown_hints(q):
    """Compute hints only once per question (the Laplace ones are slow) and keep them."""
    if len(q["hint_list"]) < q["hints"]:
        q["hint_list"] = list(islice(_steps(q), q["hints"]))
        q["hints"] = len(q["hint_list"])    # no more hints than there are
    return q["hint_list"][:q["hints"]]


def _roots_text(roots):
    mult = {1: "", 2: " (כפול)", 3: " (משולש)"}
    return ", ".join(f"$t = {sp.latex(r)}${mult.get(m, f' (מריבוי {m})')}" for r, m in roots.items())


def show_hint(key, v):
    """One solution step as (Hebrew title, LaTeX, extra Markdown or None)."""
    L = sp.latex
    if key == "char_poly":
        return "הפולינום האופייני:", f"P(t) = {L(v)}", None
    if key == "roots":
        return "פירוק ושורשים:", f"P(t) = {L(v[0])}", _roots_text(v[1])
    if key == "y_h":
        return "הפתרון ההומוגני:", f"y_h = {L(v)}", None
    if key == "y_p":
        return "פתרון פרטי (מטבלת הניחושים):", f"y_p = {L(v)}", None
    if key == "B":
        return "התמרת אגף ימין:", rf"B(s) = \mathcal{{L}}\left\{{{L(v[0])}\right\}} = {L(v[1])}", None
    if key == "lhs":
        return "התמרת אגף שמאל:", rf"\left({L(v[0])}\right) Y(s) - \left({L(v[1])}\right) = {L(v[2])}", None
    if key == "Y":
        return "חילוץ Y(s):", f"Y(s) = {L(v)}", None
    if key == "apart":
        return "פירוק לשברים חלקיים:", f"Y(s) = {L(v)}", None
    return "התמרה הפוכה — הפתרון:", f"y = {L(v)}", None


def feedback(code, info, q):
    """(correct?, Hebrew message) for a diagnosis from assistant.practice."""
    if code == "ok":
        return True, f"נכון! 🎉 (סוג השורשים: {ROOT_KINDS.get(q['kind'], q['kind'])})"
    if code == "not_solution":
        return False, "זה לא פתרון של המשוואה — הציבו ובדקו מה נשאר."
    if code == "wrong_count":
        return False, (f"למשוואה מסדר {info['need']} יש בפתרון הכללי בדיוק {info['need']} קבועים, "
                       f"ואצלך יש {info['got']}.")
    if code == "dependent":
        return False, "הקבועים שלך תלויים לינארית (הוורונסקיאן מתאפס)."
    if code == "has_constants":
        return False, f"לבעיית התחלה יש פתרון יחיד — מצאו את הקבועים ({info['names']}) מתנאי ההתחלה."
    return False, (f"צריך להתקיים ${info['cond']} = {info['want']}$, "
                   f"אבל אצלך יוצא ${sp.latex(info['got'])}$.")


def current_topic():
    """The selected topic; clicking the selected option again clears it, then keep the old one."""
    return ss.get("topic") or (ss.q["topic"] if "q" in ss else "general")


# ---------------------------------------------------------------- page

ss.setdefault("score", 0)
ss.setdefault("asked", 0)

st.title("תרגול")
st.segmented_control("נושא", list(TOPICS), format_func=TOPICS.get, key="topic", default="general",
                     on_change=new_question)
if "q" not in ss or ss.q.get("topic") != current_topic():
    new_question()
q = ss.q
laplace = q["topic"] == "laplace"

col_q, col_score = st.columns([4, 1])
with col_q:
    st.latex(ode_latex(parse_ode(_ode_text(q["coeffs"], q["b"]))))
    if laplace:
        st.latex(r",\quad ".join(f"y{chr(39) * k}(0) = {v}" for k, v in enumerate(q["ics"])))
        st.caption("פתרו בעזרת התמרת לפלס. כתבו את $y$ בלי קבועים, למשל `2e^(-x) - x e^(-x)`")
    else:
        st.caption("כתבו את הפתרון הכללי עם הקבועים `C1`, `C2`, למשל `C1 e^(2x) + C2 x e^(2x)`")
score_box = col_score.empty()

with st.form("answer"):
    text = st.text_input("$y =$", help=SYNTAX_HELP)
    submitted = st.form_submit_button("בדיקה", type="primary")
if submitted and text.strip():
    try:
        ans = parse_expression(text, {f"C{k}": C[k - 1] for k in range(1, 10)})
    except Exception as e:
        st.error(f"לא הצלחתי לקרוא את התשובה: {e}")
    else:
        st.latex("y = " + sp.latex(ans))
        with st.spinner("בודק…"):
            if laplace:
                code, info = diagnose_ivp_answer(q["coeffs"], q["b"], q["ics"], ans)
            else:
                code, info = diagnose_answer(q["coeffs"], q["b"], ans)
        ok, message = feedback(code, info, q)
        if ok:
            if not q["done"]:
                ss.score += 1
                q["done"] = True
            st.success(message)
        else:
            st.error(message)

c1, c2, c3 = st.columns(3)
if c1.button("רמז", icon=":material/lightbulb:", width="stretch"):
    q["hints"] += 1
if c2.button("הצג פתרון מלא", icon=":material/visibility:", width="stretch"):
    q["hints"], q["done"] = 99, True
c3.button("שאלה הבאה", icon=":material/arrow_back:", on_click=new_question, width="stretch")

with st.spinner("מחשב את הרמזים…"):
    for i, (key, v) in enumerate(shown_hints(q), 1):
        title, latex, extra = show_hint(key, v)
        with st.container(border=True):
            st.markdown(f"**רמז {i} — {title}**")
            if latex:
                st.latex(latex)
            if extra:
                st.markdown(extra)

score_box.metric("נפתרו", f"{ss.score} מתוך {ss.asked}")
