import streamlit as st

from ui.common import METHOD_NAMES

st.title("משוואות דיפרנציאליות רגילות — עוזר למידה")
st.markdown(
    "מקלידים משוואה דיפרנציאלית, והעוזר מזהה את הסוג שלה, מציע את השיטות מההרצאות שמתאימות לה "
    "ופותר בכל אחת מהן צעד אחר צעד — עם בדיקה בהצבה, גרף אינטראקטיבי והשוואה ל-SymPy."
)

c1, c2, c3 = st.columns(3)
with c1:
    st.page_link("views/solve.py", label="פתרון וגרף", icon=":material/functions:")
    st.caption("ניתוח המשוואה, פתרון בכל השיטות המתאימות, שדה כיוונים ומשפחת פתרונות.")
with c2:
    st.page_link("views/practice.py", label="תרגול", icon=":material/edit_note:")
    st.caption("שאלות אקראיות: פתרון כללי למקדמים קבועים ובעיות התחלה בהתמרת לפלס, עם רמזים.")
with c3:
    st.page_link("views/syntax.py", label="איך מקלידים", icon=":material/keyboard:")
    st.caption("התחביר של המשוואות והפתרונות, עם דוגמאות.")

st.subheader("השיטות שהעוזר מכיר")
st.markdown("\n".join(f"- {name}" for name in METHOD_NAMES.values()))
