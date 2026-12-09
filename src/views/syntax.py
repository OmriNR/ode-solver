import streamlit as st

from ui.common import EXAMPLES

st.title("איך מקלידים")
st.markdown("""
| מקלידים | המשמעות |
|---|---|
| `y`, `y'`, `y''` | $y,\\ y',\\ y''$ |
| `x^2` | $x^2$ |
| `2x`, `3y'`, `x y` | $2x,\\ 3y',\\ xy$ (כפל בלי כוכבית) |
| `e^x` או `exp(x)` | $e^x$ |
| `sin(x)`, `tan(3x)`, `ln(x)`, `sqrt(x)` | הפונקציות הרגילות |
| `pi`, `e` | $\\pi,\\ e$ |
| `=` | מפריד בין האגפים (בלי `=` הכוונה ל-`0 =`) |
| `C1`, `C2` | קבועים בתשובה לפתרון כללי (בעמוד התרגול) |
""")

st.subheader("דוגמאות")
st.code("\n".join(EXAMPLES), language=None)
st.caption("המשתנה הבלתי תלוי הוא תמיד x, והפונקציה הנעלמת היא y.")
