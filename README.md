# Student Performance Prediction System

This Streamlit app estimates whether a student is likely to pass or fail from daily study hours, attendance and a previous exam score. It also lets you compare the student's inputs with 100 recorded outcomes and see where the model made mistakes.

![Class summary and example prediction for Student A. The purple ring marks 5 daily study hours and a previous score of 82.](assets/dashboard.png)

## Run locally

The app was tested with Python 3.12. Open a terminal in the folder containing `app.py` and `requirements.txt`.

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

Open the local address printed by Streamlit. To stop the server, press **Ctrl+C** in the terminal.

## Try the dashboard

1. In **Overview**, choose **Student A** and click **Predict Result**. A purple ring shows the example on the chart. Green circles represent recorded passes and orange diamonds represent recorded failures.
2. Switch from **Study hours** to **Attendance** to compare the same student on a different axis. Hover over any point for details.
3. Choose **Student B** and click **Predict Result** again. Changing a field clears the previous prediction. Entering 82 as daily study hours shows the allowed range of 0–24. **Reset** clears all three fields.
4. In **Student data**, search by student ID or filter by outcome. Select **Only rows with missing data in the original CSV**. Switch between **Original CSV** and **Cleaned** to see how the three missing attendance values are handled. **Download CSV** exports the current selection.
5. In **Model report**, review the confusion matrix and classification report. The test accuracy in the header describes the model's performance across 20 test cases.

| Example | Study hours per day | Attendance | Previous score | Prediction |
| --- | ---: | ---: | ---: | --- |
| Student A | 5 | 92% | 82/100 | Likely to pass |
| Student B | 2 | 70% | 45/100 | Likely to fail |

These examples use the included dataset and split. Form entries stay in the current session. They do not change the CSV or train the model.

## Data and model

**Data preparation.** Pandas loads `data.csv` and checks the IDs, numeric ranges, missing values and outcome labels. The file contains 100 unique student IDs, 50 passes and 50 failures. For display, the app fills three blank attendance values with the overall median of 83.42%. NumPy calculates the class averages.

**Training.** The input columns are `Study_Hours`, `Attendance` and `Previous_Score`. The target is `Result`. The model excludes `Student_ID` and any rows without a recorded result. With `random_state=42`, scikit-learn splits the original labelled rows into 80 training cases and 20 test cases. A median imputer learns from the training rows alone, keeping test data out of preprocessing decisions.

**Why logistic regression?** There are two possible results and three numeric inputs. Logistic regression gives a simple baseline for this small dataset. It learns a weight for each input, combines the weighted values with an intercept and estimates the probability of passing. The same pipeline processes each new prediction.

## Evaluation

The model correctly classified **15 of 20 test cases (75%)**. Rows show recorded outcomes and columns show predictions.

| Recorded outcome | Predicted fail | Predicted pass |
| --- | ---: | ---: |
| Fail | 8 | 2 |
| Pass | 3 | 7 |

Three students who passed were predicted to fail, and two who failed were predicted to pass. One test case changes accuracy by five percentage points. This is a classroom demonstration. The small sample cannot establish reliability for academic decisions.

## Project files

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit tabs, inputs, validation, filters and downloads |
| `views.py` | Summary statistics, interactive Vega-Lite chart and model report |
| `model.py` | Data checks, training, evaluation and prediction |
| `data.csv` | Original records |
| `assets/` | Dashboard styles and the illustrated summary above |
| `.streamlit/config.toml` | Theme and toolbar settings |
| `tests/test_dashboard.py` | Checks for sample predictions, invalid input and reset |
| `requirements.txt` | Tested dependency versions |
| `.gitignore` | Excludes virtual environments, generated Python files and local secrets |

## Run the tests

From the project folder, run the command for your system. The tests use Streamlit's built-in test runner and Python's standard library.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**macOS or Linux**

```bash
.venv/bin/python -m unittest discover -s tests -v
```
