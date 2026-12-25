# Student Performance Prediction System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://student-performance-predictor-0.streamlit.app/)

A Streamlit app that estimates whether a student is likely to pass or fail using daily study hours, attendance and a previous exam score. The dashboard shows the class summary, individual predictions, a confusion matrix and a classification report.

**Live demo** — Pending deployment.

## Run locally

Use Python 3.12. Open a terminal in the folder that contains `app.py` and `requirements.txt`.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit. Enter all three values and click **Predict Result**. Submitting an empty form displays a reminder. The app does not store form entries in the CSV.

## Try the model

These examples show predictions from the included dataset and fixed split.

| Daily study hours | Attendance | Previous score out of 100 | Predicted result |
| ---: | ---: | ---: | :--- |
| 8 | 95% | 90 | Pass |
| 2 | 70% | 45 | Fail |
| 4 | 75% | 60 | Fail |

## Data and model

The dataset in `data.csv` has 100 unique student IDs, 50 recorded passes and 50 recorded failures. The inputs are `Study_Hours`, `Attendance` and `Previous_Score`. The target is `Result`. The model excludes `Student_ID` because an identifier carries no information about academic performance.

- **Dashboard.** Pandas reads the CSV and checks for missing values. Three attendance values are blank. The dashboard fills them with the overall attendance median of 83.42% and uses NumPy to calculate the averages. Missing results are left unknown and excluded from the outcome counts.
- **Training.** A fixed random split with `random_state=42` uses 80 labelled rows for training and 20 for testing. The scikit-learn pipeline receives the original inputs. Its median imputer learns from the training rows alone, so test values cannot affect the replacement values.
- **Prediction.** Logistic regression is a simple baseline for two possible outcomes and three numeric inputs. It learns a weight for each input, combines them with an intercept and estimates a probability of passing. The pipeline processes a new row in the same column order and returns the predicted class.

## Evaluation

The model correctly classified **15 of 20 held-out cases (75%)**. Rows show recorded outcomes and columns show predictions.

| Recorded result | Predicted Fail | Predicted Pass |
| --- | ---: | ---: |
| Fail | 8 | 2 |
| Pass | 3 | 7 |

Two students who failed were predicted to pass. Three students who passed were predicted to fail. Each test case accounts for five percentage points of accuracy. This small evaluation is suitable for a demonstration. The result does not establish reliability for academic decisions.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit dashboard, form, chart and model evaluation |
| `model.py` | Data checks, descriptive statistics, training and prediction |
| `data.csv` | Input data used for the dashboard and training |
| `requirements.txt` | Tested versions of the four direct dependencies |
| `.gitignore` | Excludes virtual environments, bytecode and local secrets |

## Deployment

In [Streamlit Community Cloud]([https://share.streamlit.io/](https://student-performance-predictor-0.streamlit.app/)), choose this repository and its deployed branch. Set the main file to `app.py` and choose Python 3.12 in Advanced settings. Keep `data.csv` and `requirements.txt` alongside the Python files.
