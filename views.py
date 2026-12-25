"""Display helpers for the dashboard. All metrics come from the current dataset."""
import numpy as np
import streamlit as st

from model import FEATURES, LABELS


def header(accuracy, matrix):
    st.html(f"""
    <header class="mast">
      <div class="identity">
        <div class="emblem" aria-hidden="true" translate="no">school</div>
        <div><h1>Student Performance Prediction System</h1>
          <p>Explore class outcomes and estimate an individual student’s result.</p>
        </div>
      </div>
      <div class="accuracy">
        <div class="ring" style="--score:{accuracy:.4%}"><b>{accuracy:.0%}</b></div>
        <div><strong>Test accuracy</strong><small>{matrix.trace()} of {matrix.sum()} correct</small></div>
      </div>
    </header>""")


def summary_strip(stats):
    items = [
        ("Total students", stats["total"], "", "all"),
        ("Passed", stats["passed"], "", "passed"),
        ("Failed", stats["failed"], "", "failed"),
        ("Avg study time", f"{stats['avg_study_hours']:.1f}", "h/day", "study"),
        ("Avg attendance", f"{stats['avg_attendance']:.1f}", "%", "attendance"),
        ("Avg previous score", f"{stats['avg_previous_score']:.1f}", "/100", "score"),
    ]
    cells = "".join(
        f'<div class="stat {kind}"><span>{label}</span><b>{value}<small>{unit}</small></b></div>'
        for label, value, unit, kind in items
    )
    st.html(f'<section class="summary" aria-label="Class summary">{cells}</section>')


def outcome_chart(df, student):
    with st.container(horizontal=True, vertical_alignment="center", key="chart_heading"):
        st.header("Student outcomes", anchor=False)
        axis = st.segmented_control("Compare by", ["Study hours", "Attendance"],
                                    default="Study hours", required=True, label_visibility="collapsed")
    study = axis == "Study hours"
    x = "Study_Hours" if study else "Attendance"
    title = "Study hours per day" if study else "Attendance (%)"
    data = df.dropna(subset=["Result"]).copy()
    data["Profile"] = data["Result"]
    if student is not None:
        marker = dict(zip(FEATURES, student))
        marker.update({"Student_ID": "Your input", "Profile": "Your input"})
        data.loc[len(df)] = marker
    legend = '<span class="key input-key">Your input</span>' if student else ""
    st.html('<div class="legend"><span class="key pass-key">Pass</span>'
            f'<span class="key fail-key">Fail</span>{legend}</div>')

    x0 = 0 if study else min(60, int(data[x].min() // 10) * 10)
    x1 = max(9, int(np.ceil(data[x].max()))) if study else 100
    y0 = min(30, int(data["Previous_Score"].min() // 10) * 10)
    xy = {
        "x": {"field": x, "type": "quantitative", "title": title,
              "scale": {"domain": [x0, x1], "nice": False, "padding": 8},
              "axis": {"tickCount": 7, "tickMinStep": 1}},
        "y": {"field": "Previous_Score", "type": "quantitative", "title": "Previous score",
              "scale": {"domain": [y0, 100], "nice": False, "padding": 8}, "axis": {"tickCount": 6}},
        "tooltip": [
            {"field": "Student_ID", "type": "nominal", "title": "Student"},
            {"field": "Study_Hours", "type": "quantitative", "title": "Hours/day"},
            {"field": "Attendance", "type": "quantitative", "title": "Attendance (%)"},
            {"field": "Previous_Score", "type": "quantitative", "title": "Previous score"},
            {"field": "Profile", "type": "nominal", "title": "Group"},
        ],
    }
    dots = {
        "transform": [{"filter": "datum.Profile !== 'Your input'"}],
        "mark": {"type": "point", "filled": True, "size": 95, "opacity": 0.88,
                 "stroke": "#ffffff", "strokeWidth": 1.1},
        "encoding": {
            "color": {"field": "Profile", "type": "nominal", "legend": None,
                      "scale": {"domain": LABELS, "range": ["#E06A53", "#098875"]}},
            "shape": {"field": "Profile", "type": "nominal", "legend": None,
                      "scale": {"domain": LABELS, "range": ["diamond", "circle"]}},
        },
    }
    ring = {
        "transform": [{"filter": "datum.Profile === 'Your input'"}],
        "mark": {"type": "point", "shape": "circle", "stroke": "#5145D9", "fill": "white",
                 "fillOpacity": 0.6, "strokeWidth": 3, "size": 235, "opacity": 1},
    }
    st.vega_lite_chart(
        data,
        {"encoding": xy, "layer": [dots, ring],
         "background": "transparent", "padding": {"right": 15, "top": 10, "bottom": 5, "left": 5},
         "config": {"view": {"stroke": None}, "axis": {
             "labelColor": "#647089", "titleColor": "#495573", "labelFontSize": 12,
             "titleFontSize": 12, "titleFontWeight": 500, "titlePadding": 12,
             "labelPadding": 7, "domain": False, "ticks": False, "gridColor": "#E9EDF5",
         }}},
        theme=None, width="stretch", height=265,
        alt=f"Previous score by {title.lower()} for students with recorded results.",
    )
    st.caption("The purple ring shows your input. Hover over a point for details."
               if student else "Each point represents one student. Hover over a point for details.")


def performance_tables(matrix, labelled_count, name, report):
    n_test = int(matrix.sum())
    correct = int(matrix.trace())
    st.header("Model performance", anchor=False)
    st.caption(f"{name.replace('LogisticRegression', 'Logistic Regression')} trained on "
               f"{labelled_count - n_test} records and tested on {n_test} separate records.")
    left, right = st.columns([1, 1.12], gap="medium", border=True)
    with left:
        st.subheader("Confusion matrix", anchor=False)
        cells = ""
        for i, label in enumerate(LABELS):
            cells += f'<tr><th scope="row">Actual {label}</th>'
            for j, value in enumerate(matrix[i]):
                css = "match" if i == j else "mistake"
                cells += f'<td class="{css}">{value}</td>'
            cells += "</tr>"
        st.html('<table class="matrix"><thead><tr><th></th><th>Predicted Fail</th>'
                f'<th>Predicted Pass</th></tr></thead><tbody>{cells}</tbody></table>')
        st.write(f"**{correct} correct predictions** and **{n_test - correct} errors**.")
        st.caption(f"Of the students who passed, {matrix[1, 0]} were predicted to fail. "
                   f"Of the students who failed, {matrix[0, 1]} were predicted to pass.")
    with right:
        st.subheader("Classification report", anchor=False)
        rows = ""
        for category in [*LABELS, "macro avg", "weighted avg"]:
            metrics = report[category]
            rows += f'<tr><th scope="row">{category.capitalize()}</th>'
            for measure in ["precision", "recall", "f1-score"]:
                rows += f"<td>{metrics[measure]:.0%}</td>"
            rows += f'<td>{metrics["support"]:.0f}</td></tr>'
        st.html('<table class="report"><thead><tr><th>Group</th><th>Precision</th>'
                '<th>Recall</th><th>F1</th><th>Cases</th></tr></thead>'
                f'<tbody>{rows}</tbody></table>')
        st.caption("Precision measures how often a prediction is correct. Recall measures "
                   "how many of the students in each actual group the model identifies.")
    with st.expander("How the prediction works"):
        st.write("The model uses daily study hours, attendance and the previous exam score. "
                 "Student IDs are excluded. The training pipeline fills missing inputs using "
                 "medians learned from training rows only.")
        st.write(f"Logistic regression combines the three inputs to estimate a probability "
                 f"of passing. One test case changes this accuracy by {100/n_test:g} percentage "
                 "points. This small sample is suitable for a demonstration only.")
