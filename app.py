"""Student Performance Prediction System. Run with streamlit run app.py."""

from pathlib import Path

import pandas as pd
import streamlit as st

from model import DATA_PATH, FEATURES, load_and_train
from views import header, summary_strip, outcome_chart, performance_tables

st.set_page_config(page_title="Student Performance Prediction System", layout="wide")
st.html(Path(__file__).parent / "assets" / "style.css")


@st.cache_resource
def prepare_data(modified_time):
    # A new CSV modification time invalidates the cache.
    return load_and_train()


def fill_inputs(values):
    """Sample buttons and Reset use the same three widget keys."""
    for key, value in zip(FEATURES, values):
        st.session_state[key] = value
    st.session_state.pop("prediction", None)


def input_error(hours, attendance, score):
    if hours is not None and not 0 <= hours <= 24:
        return "Enter daily study hours between 0 and 24."
    if attendance is not None and not 0 <= attendance <= 100:
        return "Enter attendance between 0% and 100%."
    if score is not None and not 0 <= score <= 100:
        return "Enter a previous score between 0 and 100."
    return None


def predict_panel(predict_student, data_version):
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.header("Student prediction", anchor=False)
        st.button("Reset", type="tertiary", icon=":material/restart_alt:", key="reset",
                  on_click=fill_inputs, args=((None, None, None),))

    with st.container(horizontal=True, vertical_alignment="center", gap="small", key="examples"):
        st.caption("Examples")
        st.button("Student A", on_click=fill_inputs, args=((5.0, 92.0, 82.0),),
                  help="5 hours, 92% attendance, 82/100", key="sample_a")
        st.button("Student B", on_click=fill_inputs, args=((2.0, 70.0, 45.0),),
                  help="2 hours, 70% attendance, 45/100", key="sample_b")

    hours = st.number_input("Daily study hours (0–24)", value=None, step=0.01,
                            placeholder="e.g. 3.5", key="Study_Hours")
    left, right = st.columns(2, gap="small", wrap=False, vertical_alignment="bottom")
    attendance = left.number_input("Attendance (%)", value=None, step=0.01,
                                   placeholder="e.g. 85", key="Attendance")
    score = right.number_input("Previous score (/100)", value=None, step=0.01,
                               placeholder="e.g. 72", key="Previous_Score")
    values = (hours, attendance, score)
    problem = input_error(*values)
    submitted = st.button("Predict Result", type="primary", width="stretch",
                          icon=":material/auto_awesome:", key="predict_button")

    # A result belongs only to the inputs and dataset that produced it.
    # Changing the chart axis or opening another tab should keep it visible.
    old = st.session_state.get("prediction")
    if old and old[:2] != (values, data_version):
        st.session_state.pop("prediction")
    if problem:
        st.error(problem, icon=":material/error:")
        return None
    if submitted:
        if None in values:
            st.warning("Fill in all three fields or choose an example.", icon=":material/info:")
            return None
        st.session_state.prediction = (values, data_version, predict_student(*values))

    if "prediction" in st.session_state:
        label = st.session_state.prediction[2]
        with st.container(key="last_result"):
            style = "pass" if label == "Pass" else "fail"
            st.html(f"""
              <div class="result {style}" role="status">
                <strong>Likely to {style}</strong>
                <span>{hours:g} h/day &nbsp;·&nbsp; {attendance:g}% attendance &nbsp;·&nbsp; {score:g}/100</span>
              </div>""")
        return values
    st.html('<div class="hint">Enter a student’s details to see the predicted result.</div>')
    return None


def records_panel(df, missing):
    st.header("Student records", anchor=False)
    st.caption("Search by student ID or filter by recorded outcome. Download the rows you select.")
    raw = pd.read_csv(DATA_PATH)
    left, middle, right = st.columns([2, 1, 1], gap="small", vertical_alignment="bottom")
    query = left.text_input("Student ID", placeholder="Search student IDs", icon=":material/search:",
                            key="search_id", live=True).strip()
    outcome = middle.selectbox("Outcome", ["All results", "Pass", "Fail"], key="outcome")
    mode = right.selectbox("Values", ["Cleaned", "Original CSV"], key="mode")
    only_gaps = st.checkbox("Only rows with missing data in the original CSV", key="gaps")
    selected = raw if mode == "Original CSV" else df
    keep = selected["Student_ID"].astype(str).str.contains(query, case=False, regex=False)
    if outcome != "All results":
        keep &= selected["Result"].eq(outcome)
    if only_gaps:
        keep &= raw.isna().any(axis=1)
    shown = selected[keep]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{len(shown)} of {len(df)} students**")
        st.download_button("Download CSV", shown.to_csv(index=False).encode("utf-8"),
                           file_name="student-records.csv", mime="text/csv", disabled=shown.empty,
                           icon=":material/download:", on_click="ignore")
    if shown.empty:
        st.info("No students match. Clear the search or change a filter.")
    else:
        st.dataframe(shown, hide_index=True, height="auto", width="stretch",
                     column_config={"Student_ID": "Student ID", "Study_Hours": "Hours per day",
                                    "Attendance": "Attendance (%)", "Previous_Score": "Previous score"})
    with st.expander(f"Data quality · {int(missing.sum())} missing values in the original CSV"):
        for col in FEATURES:
            if missing[col]:
                st.write(f"{col.replace('_', ' ')} had {missing[col]} blanks. The dashboard "
                         f"fills them with the median of {df[col].median():.2f}.")
        st.write("The model learns its own medians from the training set. Records without a result "
                 "are excluded from training and evaluation.")


try:
    version = DATA_PATH.stat().st_mtime_ns
    (df, missing, stats), results = prepare_data(version)
except (OSError, KeyError, ValueError) as error:
    st.error(f"Could not prepare data.csv. {error}")
    st.stop()

model_name, accuracy, matrix, report, predict_student = results
header(accuracy, matrix)
overview, records, performance = st.tabs([
    ":material/dashboard: Overview", ":material/table_chart: Student data",
    ":material/insights: Model report",
])
with overview:
    summary_strip(stats)
    with st.container(key="workspace"):
        form, chart = st.columns([0.42, 0.58], gap="medium", border=True)
        with form:
            student = predict_panel(predict_student, version)
        with chart:
            outcome_chart(df, student)
with records:
    with st.container(border=True, key="records"):
        records_panel(df, missing)
with performance:
    performance_tables(matrix, stats["passed"] + stats["failed"], model_name, report)
