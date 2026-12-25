import numpy as np
import pandas as pd
import streamlit as st

from model import DATA_PATH, LABELS, load_and_train

TITLE = "Student Performance Prediction System"
st.set_page_config(page_title=TITLE, layout="wide")
st.html("""
<style>
    .stMainBlockContainer { max-width: 1240px; padding: 4.5rem 4% 3rem; }
    .stMain h1 { font-size: clamp(1.6rem, 3vw, 2.2rem); letter-spacing: -.035em; }
    .stMain h2 { font-size: 1.2rem; letter-spacing: -.02em; padding: 0 0 .6rem; }
    .stMetric, .stPrintBorderedColumn {
        border-radius: 14px; box-shadow: 0 3px 12px #1729540d;
        background: color-mix(in srgb, currentColor 2%, transparent);
    }
    .st-key-overview .stColumn { width: 100%; min-width: 0; }
    .st-key-overview .stMetric { padding: .7rem .8rem; border: 1px solid #8591ac40; }
    [data-testid="stMetricIcon"] { color: #8077e9; }
    .stColumn:nth-child(2) [data-testid="stMetricIcon"] { color: #159888; }
    .stColumn:nth-child(3) [data-testid="stMetricIcon"] { color: #e16c61; }
    [data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 650; }
    .st-key-overview [data-testid="stHorizontalBlock"] {
        display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
    }
    @media (max-width: 1160px) {
        .st-key-overview [data-testid="stHorizontalBlock"] { grid-template-columns: repeat(3, 1fr); }
    }
    @media (max-width: 620px) {
        .st-key-overview [data-testid="stHorizontalBlock"] { grid-template-columns: repeat(2, 1fr); }
        .st-key-overview .stMetric { padding: .6rem; }
    }
    @media (max-width: 380px) {
        [data-testid="stMetricLabel"] span { display: none; }
        [data-testid="stMetricLabel"] p { font-size: .8rem; white-space: normal; }
    }
    .stFormSubmitButton button {
        background: #454cce; border: none; border-radius: 10px; min-height: 2.8rem;
        color: white; box-shadow: 0 3px 8px #454cce24;
    }
    .stFormSubmitButton button:hover { background: #363baa; color: white; }
</style>
""")
st.title(f":violet[:material/school:] {TITLE}", anchor=False)


@st.cache_resource
def prepare_data(modified_time):
    return load_and_train()


try:
    (df, missing, stats), results = prepare_data(DATA_PATH.stat().st_mtime_ns)
except (OSError, KeyError, ValueError) as error:
    st.error(f"Could not prepare data.csv. {error}")
    st.stop()
model_name, accuracy, matrix, report, predict_student = results

metrics = [
    ("Total students", stats["total"], "groups"),
    ("Passed", stats["passed"], "check_circle"),
    ("Failed", stats["failed"], "cancel"),
    ("Avg study hours", f"{stats['avg_study_hours']:.1f} h", "schedule"),
    ("Avg attendance", f"{stats['avg_attendance']:.1f}%", "event_available"),
    ("Avg previous score", f"{stats['avg_previous_score']:.1f}", "grade"),
]
with st.container(key="overview"):
    for card, (label, value, icon) in zip(st.columns(len(metrics)), metrics):
        card.metric(label, value, icon=f":material/{icon}:")

chart, prediction = st.columns(2, border=True)
with chart:
    st.header("Student outcomes", anchor=False)
    if missing["Result"]:
        st.caption(f'{missing["Result"]} students have no recorded result and are excluded from both bars.')
    outcomes = pd.DataFrame({
        "Result": ["Pass", "Fail"], "Students": [stats["passed"], stats["failed"]]
    })
    st.vega_lite_chart(
        outcomes,
        {
            "background": "transparent",
            "encoding": {
                "x": {"field": "Result", "type": "nominal", "sort": ["Pass", "Fail"],
                      "title": None, "axis": {"labelAngle": 0}},
                "y": {"field": "Students", "type": "quantitative", "axis": {"tickMinStep": 1},
                      "stack": None, "scale": {"domainMax": max(outcomes["Students"]) * 1.2}},
            },
            "layer": [
                {
                    "mark": {"type": "bar", "width": {"band": 0.55}, "cornerRadiusEnd": 7},
                    "encoding": {"color": {
                        "field": "Result", "type": "nominal", "legend": None,
                        "scale": {"domain": ["Pass", "Fail"], "range": ["#159888", "#e16c61"]},
                    }},
                },
                {
                    "mark": {"type": "text", "dy": -12, "fontSize": 14,
                             "fontWeight": "bold", "color": "currentColor"},
                    "encoding": {"text": {"field": "Students", "type": "quantitative"}},
                },
            ],
        },
        height=250, width="stretch",
    )

with prediction:
    st.header("Student prediction", anchor=False)
    with st.form("prediction", border=False):
        hours = st.number_input("Daily study hours", 0.0, 24.0, value=None, step=0.5)
        left, right = st.columns(2)
        attendance = left.number_input("Attendance (%)", 0.0, 100.0, value=None)
        score = right.number_input("Previous score (out of 100)", 0.0, 100.0, value=None)
        if st.form_submit_button("Predict Result", type="primary", width="stretch", icon=":material/auto_graph:"):
            if None in (hours, attendance, score):
                st.warning("Enter study hours, attendance, and previous score to get a prediction.")
            elif predict_student(hours, attendance, score) == "Pass":
                st.success("Student is likely to **pass**.", icon=":material/check_circle:")
            else:
                st.warning("Student is likely to **fail**.", icon=":material/warning:")

with st.expander("Student dataset"):
    st.caption(f"The CSV contained {int(missing.sum())} missing values before cleaning.")
    for column, count in missing[missing > 0].items():
        if column != "Result":
            st.caption(f"{column.replace('_', ' ')} had {count} blanks. The dashboard fills them "
                       f"with the column median of {df[column].median():.2f}.")
    st.dataframe(df, hide_index=True, height=360)

with st.container(horizontal=True, vertical_alignment="center"):
    st.header("Model performance", anchor=False, width="content")
    st.badge(model_name.replace("LogisticRegression", "Logistic Regression"), color="violet")
    st.badge(f"Accuracy: {accuracy:.2%}", color="green")

summary, details = st.columns([2, 3], border=True)
with summary:
    st.header("Confusion matrix", anchor=False)
    counts = pd.DataFrame(matrix, index=[f"Actual {x}" for x in LABELS],
                          columns=[f"Predicted {x}" for x in LABELS])
    correct = "background-color: #d6f5eb; color: #096555"
    incorrect = "background-color: #ffe5e1; color: #a2342f"
    styles = np.where(np.eye(len(LABELS), dtype=bool), correct, incorrect)
    st.table(counts.style.apply(lambda _: styles, axis=None))
with details:
    st.header("Classification report", anchor=False)
    st.code(report, language="text")
st.caption("Training and evaluation use only students with recorded results.")
