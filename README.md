<div align="center">

# ML Playground

### Explore. Train. Understand.

**A hands-on playground where you learn machine learning by doing it, not just reading about it.**

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-1f3a5f?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-2563EB?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-1f3a5f?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/tests-38%20passing-2563EB)
![Status](https://img.shields.io/badge/status-Phase%201%20of%206-1f3a5f)

</div>

---

## Why this project exists

Most people learn machine learning in one of two ways:

- **Reading theory** full of equations, without ever seeing what a model actually does.
- **Copying code** that works, without understanding *why* it works.

ML Playground sits in the middle. You pick a dataset, pick an algorithm, move a slider, and **watch the model change in front of you**. Then you read a plain-English explanation of what just happened.

> Change K in K-Nearest Neighbors from 1 to 30 and you will *see* overfitting turn into underfitting. That is worth more than a page of definitions.

---

## A quick look

![ML Playground overview dashboard](docs/screenshots/overview.png)

*The Overview dashboard: saved experiments, the best model for each problem type, and your recent history. Every number comes from real saved results, never placeholders.*

---

## What you can do

| | Feature | What it means for you | Status |
|---|---|---|---|
| 1 | **Overview Dashboard** | See your experiments, best models and recent work at a glance | Available |
| 2 | **Dataset Studio** | Generate datasets (moons, circles, blobs, regression curves) or upload your own CSV | Phase 2 |
| 3 | **Model Laboratory** | Choose one of 14 algorithms, tune it, train it, and see the results | Phase 3 |
| 4 | **Visual Explanations** | Decision boundaries, confusion matrices, ROC curves, residual plots, cluster maps | Phase 4 |
| 5 | **Model Comparison** | Run several algorithms on the *same* data split and find out which one wins | Phase 4 |
| 6 | **Learning Center** | Simple explanations, intuition and key equations for every algorithm | Phase 5 |
| 7 | **Experiment History** | Save, compare, export and delete your experiments | Phase 5 |
| 8 | **Export** | Download datasets, results and trained models (with preprocessing included) | Phase 5 |

---

## How it works

```mermaid
flowchart LR
    A[Dataset Studio<br/>generate or upload data] --> B[Model Laboratory<br/>pick and tune an algorithm]
    B --> C[Evaluation<br/>metrics and charts]
    C --> D[Experiment History<br/>save and compare]
    C --> E[Model Comparison<br/>which model wins?]
    F[Learning Center<br/>understand the why] -.-> B
```

1. **Bring data.** Generate a synthetic dataset or upload a CSV.
2. **Choose a model.** Classification, regression or clustering.
3. **Train it.** The data is split into training and test sets *before* any preprocessing, so the model never peeks at the test data.
4. **Understand it.** Read the metrics, study the charts, and check the Learning Center.
5. **Save it.** Keep the experiment and compare it with later attempts.

---

## Algorithms included

### Classification: *"Which group does this belong to?"*

| Algorithm | In one sentence |
|---|---|
| Logistic Regression | Draws a straight line between classes and gives a probability for each side. |
| K-Nearest Neighbors | Looks at the closest examples and goes with the majority. |
| Decision Tree | Asks a series of yes/no questions about the features. |
| Random Forest | Asks many different trees and takes a vote. |
| Support Vector Machine | Finds the boundary with the widest safety gap between classes. |
| Gaussian Naive Bayes | Uses probability, assuming each feature acts independently. |

### Regression: *"What number should I predict?"*

| Algorithm | In one sentence |
|---|---|
| Linear Regression | Fits the best straight line through the data. |
| Polynomial Regression | Fits a curve instead of a line. |
| Decision Tree Regressor | Splits the data into regions and predicts each region's average. |
| Random Forest Regressor | Averages the predictions of many trees. |
| Support Vector Regression | Fits a line while ignoring small errors inside a tolerance band. |

### Clustering: *"Which points naturally belong together?"*

| Algorithm | In one sentence |
|---|---|
| K-Means | Places K centres and moves them until each sits in the middle of its group. |
| DBSCAN | Finds dense crowds of points and marks loners as noise. |
| Agglomerative Clustering | Starts with every point alone and keeps merging the closest groups. |

---

## Getting started

You need **Python 3.11 or 3.12** and **Git**.

### Windows (PowerShell)

```powershell
# 1. Install Python and Git (skip if you already have them)
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git

# 2. Get the project
git clone https://github.com/ArmaanAkhtar/ml-playground
cd ml-playground

# 3. Create and activate a virtual environment
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# 4. Install everything
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

# 5. Launch
streamlit run app.py
```

> **Seeing "running scripts is disabled"?** Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then activate again.

### macOS / Linux

```bash
git clone https://github.com/ArmaanAkhtar/ml-playground
cd ml-playground
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**.

### Using VS Code

Open the folder, select the `.venv` interpreter when asked, then press **F5** and choose **Run ML Playground (Streamlit)**. Tests appear in the Testing panel on the left.

---

## Running the tests

```bash
pytest
```

The test suite checks that every algorithm builds and trains, that experiments save and load correctly, that bad data is rejected instead of being saved, and that every page of the app opens without errors.

---

## Project structure

```
ml-playground/
├── app.py                     # Starts the app and sets up navigation
├── pages/                     # One file per screen (UI only)
├── core/                      # The machine learning logic
│   ├── model_factory.py       #   all 14 algorithms in one registry
│   └── experiment_manager.py  #   saves experiments to a local SQLite database
├── visualizations/            # Chart builders
├── utils/                     # Validation, formatting and styling helpers
├── tests/                     # Automated tests
├── data/                      # Your local database and exports (not uploaded to Git)
├── docs/screenshots/          # Images used in this README
├── .streamlit/config.toml     # Theme and upload size limit
└── .vscode/                   # One-click run and debug settings
```

**Design rule:** the ML code in `core/` never touches the user interface. That keeps it easy to test and easy to reuse later, for example behind an API.

---

## Principles this project follows

- **No fake numbers.** Every metric, chart and dashboard figure comes from a real trained model or a real saved result.
- **No data leakage.** Preprocessing learns only from the training data and never from the test set.
- **Reproducible.** Fixed random seeds, so the same settings give the same results.
- **Honest charts.** A 2D picture of a model with many features is clearly labelled as a projection, not the full story.
- **Accuracy is not everything.** Precision, recall, F1, ROC-AUC, RMSE and R² are all explained, with whether higher or lower is better.

---

## What you will learn

By playing with this project you will build an intuition for:

- the difference between **supervised** and **unsupervised** learning
- why we split data into **training and test sets**
- what **overfitting** and **underfitting** look like
- the **bias-variance trade-off**
- why **feature scaling** matters for some algorithms but not others
- how to choose the **right metric** for the problem

---

## Roadmap

- [x] **Phase 1:** project structure, app shell, Overview dashboard, experiment database
- [ ] **Phase 2:** dataset generation, CSV upload, data validation, dataset charts
- [ ] **Phase 3:** training and evaluation for classification and regression
- [ ] **Phase 4:** clustering, model comparison, model visualisations
- [ ] **Phase 5:** Learning Center, experiment history, export
- [ ] **Phase 6:** full test coverage, final polish, complete documentation

---

## Limitations

- Designed for learning and small-to-medium datasets (CSV uploads are capped at 25 MB).
- Runs locally. There are no user accounts, and experiments are stored on your own machine.
- Includes classic scikit-learn algorithms only. Deep learning is outside the scope of this project.

## Future ideas

- Cross-validation and hyperparameter search with visual results
- Dimensionality reduction (PCA, t-SNE) for exploring high-dimensional data
- Feature importance and model explanation tools
- One-click deployment to Streamlit Community Cloud

---

## Built with

[Python](https://www.python.org/) · [Streamlit](https://streamlit.io/) · [scikit-learn](https://scikit-learn.org/) · [NumPy](https://numpy.org/) · [pandas](https://pandas.pydata.org/) · [Matplotlib](https://matplotlib.org/) · [Plotly](https://plotly.com/python/) · [Joblib](https://joblib.readthedocs.io/) · SQLite

<div align="center">

**If this project helped you understand ML a little better, consider giving it a star.**

</div>
