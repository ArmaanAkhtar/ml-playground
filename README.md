<div align="center">

# ML Playground

### Explore. Train. Understand.

**A hands-on machine learning playground where you learn by experimenting, not just by reading.**

Generate a dataset, pick an algorithm, move a slider, and watch the model change in front of you.
Then read a plain-English explanation of what just happened and why.

![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-1f3a5f?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-2563EB?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-1f3a5f?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Charts-2563EB?logo=plotly&logoColor=white)
[![Tests](https://github.com/ArmaanAkhtar/ml-playground/actions/workflows/tests.yml/badge.svg)](https://github.com/ArmaanAkhtar/ml-playground/actions/workflows/tests.yml)

[Why it exists](#why-this-project-exists) ·
[Features](#features) ·
[Getting started](#getting-started) ·
[How to use it](#how-to-use-it) ·
[Algorithms](#algorithms-included) ·
[Testing](#testing)

</div>

---

## Why this project exists

Most people learn machine learning in one of two ways:

- **Reading theory** full of equations, without ever seeing what a model actually does.
- **Copying code** that works, without understanding *why* it works.

ML Playground sits in the middle. Every concept is something you can **touch**:

- Change `K` in K-Nearest Neighbors from 1 to 30 and *see* overfitting turn into underfitting.
- Add noise to a dataset and *watch* the decision boundary get confused.
- Train five models on the same data and *find out* which one really wins, and by which measure.

The goal is simple: by the time you leave, you should understand the **why**, not just the **how**.

---

## Screenshots

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/overview.png" alt="Overview dashboard"/></td>
    <td width="50%"><img src="docs/screenshots/dataset_studio.png" alt="Dataset Studio scatter plot"/></td>
  </tr>
  <tr>
    <td align="center"><b>Overview</b>: experiments, best models and recent history</td>
    <td align="center"><b>Dataset Studio</b>: a generated dataset coloured and shaped by class</td>
  </tr>
  <tr>
    <td colspan="2"><img src="docs/screenshots/model_laboratory.png" alt="Model Laboratory results"/></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><b>Model Laboratory</b>: test-set metrics, an overfitting check and actual vs predicted values</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/decision_boundary.png" alt="SVM decision boundary on the Moons dataset"/></td>
    <td width="50%"><img src="docs/screenshots/model_comparison.png" alt="Model comparison chart"/></td>
  </tr>
  <tr>
    <td align="center"><b>Decision boundary</b>: an SVM on Moons, with misclassified test rows marked</td>
    <td align="center"><b>Model Comparison</b>: cross-validation vs test scores, best model on top</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/learning_center.png" alt="Learning Center overfitting demo"/></td>
    <td width="50%"><img src="docs/screenshots/experiment_history.png" alt="Experiment History"/></td>
  </tr>
  <tr>
    <td align="center"><b>Learning Center</b>: an interactive overfitting demo with a real model</td>
    <td align="center"><b>Experiment History</b>: saved runs with filters, details, comparison and export</td>
  </tr>
</table>

---

## Features

### Overview dashboard
A home screen that shows your **real** activity: total saved experiments, the algorithm library, the active dataset, the last trained model, the best model for each problem type and your recent experiments. A new install shows helpful empty states, never invented numbers.

### Dataset Studio
- **Generate synthetic datasets**: Blobs, Moons and Circles for classification, plus linear and nonlinear datasets for regression. You control the number of samples, features, classes, noise and random seed. The same seed always gives the same data.
- **Upload your own CSV**: comma, semicolon and tab separated files, in UTF-8 or older Windows encodings.
- **Automatic quality checks**: missing values, duplicate rows, duplicate or identical columns, ID-like columns, date and free-text columns, single-class targets, imbalanced classes and datasets that are too small.
- **Nothing is deleted silently.** Every excluded column comes with a reason, and every removed row is counted and reported.
- **Explore visually**: target distribution, scatter plots, histograms, a correlation heatmap and feature box plots.
- **Download** the prepared dataset as CSV.

### Model Laboratory
- Choose **classification**, **regression** or **clustering**, then pick from 14 algorithms.
- Every algorithm comes with a short explanation, the intuition behind it, its important parameters and interactive controls.
- Training runs through a **scikit-learn Pipeline**, so preprocessing (filling missing values, scaling, one-hot encoding) is learned from the **training data only**.
- **Stratified** train/test splits for classification and fixed random seeds for reproducible results.

### Model visualisation
| Problem type | Charts |
|---|---|
| Classification | Decision boundary, confusion matrix, ROC curve, precision-recall curve, actual vs predicted |
| Regression | Actual vs predicted, regression fit, residual plot, residual distribution |
| Clustering | Cluster map, cluster sizes, silhouette analysis |

When a dataset has more than two features, the app says clearly that a 2D picture is a **projection** of a selected pair of features, not the model's full decision boundary.

### Model evaluation
Every metric comes with a plain-English definition and says whether higher or lower is better.

| Problem type | Metrics |
|---|---|
| Classification | Accuracy, Precision, Recall, F1-score, ROC-AUC, Confusion matrix |
| Regression | MAE, MSE, RMSE, R² |
| Clustering | Silhouette score, Davies-Bouldin index |

Edge cases are handled honestly, for example a model that predicts only one class, or a test set that is too small to measure.

### Model comparison
Train several algorithms on the **same dataset and the same split**, then compare their metrics and training times side by side, with charts. Models are ranked on **cross-validation scores from the training rows**; the test set is used once, as a final check, and never to choose the winner. The app picks the best model **for the metric you choose**, says so honestly when models tie, and explains why "best" always depends on the problem.

### Learning Center
A built-in guide for every algorithm: what it is, what problem it solves, how it works, the intuition, key equations, strengths, weaknesses, use cases, a worked example and common mistakes. It also covers the core ideas:

> Supervised vs unsupervised learning · Regression · Classification · Clustering · Training and testing · Overfitting and underfitting · Bias-variance trade-off · Gradient descent · Feature scaling · Cross-validation · Regularization · Model evaluation

Five concepts come with **interactive demos that train real models as you move the sliders**: watch test error rise as a polynomial overfits, make gradient descent explode with too large a learning rate, see KNN accuracy collapse without feature scaling, compare cross-validation folds with lucky and unlucky single splits, and watch Ridge regularisation shrink the weights.

### Experiment history and export
- **Save experiments** with their name, date, dataset, algorithm, hyperparameters, metrics and training time, stored in a local SQLite database.
- **Compare, export and delete** saved experiments.
- **Download** datasets and comparison results as CSV, experiment reports, and trained models as Joblib files **with their preprocessing pipeline included**, so a saved model can be used on new data straight away.

---

## How it works

```mermaid
flowchart LR
    A[Dataset Studio<br/>generate or upload] --> B[Model Laboratory<br/>choose and tune]
    B --> C[Evaluation<br/>metrics and charts]
    C --> D[Experiment History<br/>save and export]
    C --> E[Model Comparison<br/>which model wins?]
    F[Learning Center<br/>understand the why] -.-> B
```

1. **Bring data**: generate a synthetic dataset or upload a CSV.
2. **Check it**: the app flags quality problems before they become model problems.
3. **Choose a model**: classification, regression or clustering.
4. **Train it**: the data is split into training and test sets *before* any preprocessing, so the model never peeks at the test data.
5. **Understand it**: read the metrics, study the charts and open the Learning Center.
6. **Save and compare**: keep the experiment and compare it with other attempts.

---

## Algorithms included

### Classification: *"Which group does this belong to?"*

| Algorithm | In one sentence | Good for |
|---|---|---|
| Logistic Regression | Draws a straight boundary and gives a probability for each side. | A fast, explainable baseline |
| K-Nearest Neighbors | Looks at the closest examples and goes with the majority. | Small datasets with local patterns |
| Decision Tree | Asks a series of yes/no questions about the features. | Rules that humans can read |
| Random Forest | Asks many different trees and takes a vote. | Strong accuracy with little tuning |
| Support Vector Machine | Finds the boundary with the widest safety gap between classes. | Complex boundaries on medium-sized data |
| Gaussian Naive Bayes | Uses probability, assuming each feature acts independently. | Very fast training, simple data |

### Regression: *"What number should I predict?"*

| Algorithm | In one sentence | Good for |
|---|---|---|
| Linear Regression | Fits the best straight line through the data. | Simple, explainable relationships |
| Polynomial Regression | Fits a curve instead of a line. | Smooth curved trends |
| Decision Tree Regressor | Splits the data into regions and predicts each region's average. | Step-like, non-linear patterns |
| Random Forest Regressor | Averages the predictions of many trees. | Strong general-purpose predictions |
| Support Vector Regression | Fits a line while ignoring small errors inside a tolerance band. | Data with outliers and noise |

### Clustering: *"Which points naturally belong together?"*

| Algorithm | In one sentence | Good for |
|---|---|---|
| K-Means | Places K centres and moves them until each sits in the middle of its group. | Round, similar-sized groups |
| DBSCAN | Finds dense crowds of points and marks loners as noise. | Odd shapes and outlier detection |
| Agglomerative Clustering | Starts with every point alone and keeps merging the closest groups. | Understanding group hierarchy |

---

## Getting started

### Requirements
- **Python 3.11 or 3.12**
- **Git**
- About 500 MB of free disk space for the libraries

### Windows: quickest way

```powershell
git clone https://github.com/ArmaanAkhtar/ml-playground.git
cd ml-playground
.\setup.bat                     # finds Python 3.12 or 3.11, creates .venv, installs everything
.venv\Scripts\Activate.ps1
streamlit run app.py
```

### Windows: step by step (PowerShell)

```powershell
# 1. Install Python and Git (skip if you already have them)
winget install -e --id Python.Python.3.12
winget install -e --id Git.Git

# 2. Download the project
git clone https://github.com/ArmaanAkhtar/ml-playground.git
cd ml-playground

# 3. Create and activate a virtual environment
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# 4. Install the libraries
python -m pip install --upgrade pip
pip install -r requirements-dev.txt

# 5. Launch the app
streamlit run app.py
```

### macOS / Linux

```bash
git clone https://github.com/ArmaanAkhtar/ml-playground.git
cd ml-playground
bash setup.sh                    # or: python3.12 -m venv .venv && pip install -r requirements-dev.txt
source .venv/bin/activate
streamlit run app.py
```

The app opens automatically at **http://localhost:8501**.

### Using VS Code
1. Open the `ml-playground` folder.
2. When asked, select the `.venv` interpreter (or press `Ctrl+Shift+P` and choose **Python: Select Interpreter**).
3. Press **F5** and choose **Run ML Playground (Streamlit)**.
4. Open the **Testing** panel on the left to run the tests with one click.

### Next time
```powershell
.venv\Scripts\Activate.ps1     # macOS/Linux: source .venv/bin/activate
streamlit run app.py
```

---

## How to use it

1. **Start in the Dataset Studio.** Generate *Moons* with 300 samples, or upload your own CSV. Read the quality checks, choose the target column (what you want to predict) and the feature columns (the inputs), then click **Use this dataset**.
2. **Explore before training.** Open the **Visualise** tab. Can you already see the classes separating in the scatter plot? Are the classes balanced?
3. **Train in the Model Laboratory.** Pick an algorithm, read its short explanation, adjust a parameter and train. Look at more than accuracy: check precision, recall and the confusion matrix.
4. **Experiment.** Change one parameter at a time and watch how the decision boundary and the metrics respond. Save the runs you want to keep.
5. **Compare.** Run several algorithms in **Model Comparison** on the same split and see which one wins for the metric you care about.
6. **Learn.** Whenever something surprises you, open the **Learning Center** for that algorithm or concept.

**Try this first:** generate *Circles*, train Logistic Regression, then train an SVM with the RBF kernel. Logistic Regression can only draw straight boundaries, so it struggles. Seeing *why* is the whole point of this project.

---

## Project structure

```
ml-playground/
├── app.py                       # Starts the app: page setup, shared state, navigation
├── views/                       # One file per screen (user interface only)
│   ├── overview.py
│   ├── dataset_studio.py
│   ├── model_laboratory.py
│   ├── model_comparison.py
│   ├── learning_center.py
│   └── experiment_history.py
├── core/                        # Machine learning logic (no user interface code)
│   ├── data_generator.py        #   synthetic datasets
│   ├── data_processor.py        #   CSV loading, profiling, validation and preparation
│   ├── model_factory.py         #   registry of all 14 algorithms and their settings
│   ├── model_trainer.py         #   leakage-safe pipelines, training, clustering, 2D views
│   ├── evaluator.py             #   metrics with plain-English meanings
│   ├── comparison.py            #   fair multi-model comparison with cross-validation
│   ├── experiment_manager.py    #   SQLite storage for experiments
│   ├── model_exporter.py        #   Joblib model files, Markdown reports, CSV tables
│   ├── learning_content.py      #   Learning Center text for algorithms and concepts
│   └── learning_demos.py        #   real experiments behind the interactive demos
├── visualizations/              # Plotly chart builders
│   ├── dataset.py  classification.py  regression.py  clustering.py
│   └── comparison.py  learning.py
├── utils/
│   ├── validation.py            # Input and dataset validation rules
│   └── helpers.py               # Session state, formatting and styling
├── tests/                       # 198 automated tests (pytest)
├── data/                        # Local database and exports (not uploaded to Git)
├── docs/screenshots/            # Images used in this README
├── .github/workflows/tests.yml  # Runs the tests on every push (Python 3.11 and 3.12)
├── .streamlit/config.toml       # Theme and upload size limit
├── .vscode/                     # One-click run, debug and test settings
├── setup.bat / setup.sh         # One-step setup for Windows / macOS and Linux
├── requirements.txt             # Libraries needed to run the app
└── requirements-dev.txt         # Adds the testing tools
```

**Design rule:** the code in `core/` never touches the user interface. That makes the machine learning logic easy to test and easy to reuse later, for example behind an API.

---

## Principles this project follows

| Principle | What it means in practice |
|---|---|
| **No fake numbers** | Every metric, chart and dashboard figure comes from a real trained model or a real saved result. |
| **No data leakage** | Preprocessing learns only from the training data. The test set is never used to fill values, scale or tune. |
| **Reproducible** | Fixed random seeds, so the same settings give the same results every time. |
| **Nothing silently removed** | Excluded columns and removed rows are always counted and explained. |
| **Honest charts** | A 2D picture of a many-feature model is clearly labelled as a projection. |
| **Accuracy is not everything** | Several metrics are shown side by side, each with its meaning and direction. |
| **Accessible visuals** | A colour-blind-checked palette, with marker shapes as well as colours to tell classes apart. |
| **Safe file handling** | Uploaded files are only parsed as data. Nothing is executed and nothing is written to disk. |

---

## What you will learn

- The difference between **supervised** and **unsupervised** learning
- Why we split data into **training and test sets**, and what **data leakage** is
- What **overfitting** and **underfitting** look like, and the **bias-variance trade-off**
- Why **feature scaling** matters for some algorithms (KNN, SVM) but not others (trees)
- How to read a **confusion matrix**, **ROC curve** and **residual plot**
- How to choose the **right metric** for the problem, especially with **imbalanced classes**
- How clustering algorithms find structure **without labels**

---

## Testing

```bash
pytest
```

**198 automated tests** cover:
- every algorithm training on suitable data, including a messy real-world-style CSV (missing values, text categories, ID and date columns, duplicate rows, imbalanced classes) pushed through every stage
- dataset generation, CSV parsing and validation, including broken, binary, oversized and wrongly encoded files
- **no data leakage**: preprocessing statistics must come from the training rows only
- metric calculations checked against hand-worked examples, and edge cases such as single-class predictions, one-class test sets and constant targets
- honest charts: a many-feature model's decision boundary must be flagged as a separate 2-feature model
- fair comparison: models are ranked on cross-validation scores, never on the test set
- exported models predicting raw new data, including unseen categories and missing values
- saving, reading and deleting experiments, and every screen of the app opening and working

**Verified environments.** The full suite passes on Python 3.11 and 3.12, both with the latest libraries and with the oldest versions allowed by `requirements.txt` (Streamlit 1.59, scikit-learn 1.5, pandas 2.2.2, NumPy 2.0, Plotly 5.20). GitHub Actions runs the tests on every push; the badge at the top shows the latest result.

---

## Development history

The project was built in six phases, each tested before the next began.

| Phase | Scope |
|---|---|
| 1 | Project structure, application shell, Overview dashboard, experiment database |
| 2 | Dataset Studio: generation, CSV upload, validation, dataset charts |
| 3 | Model Laboratory: classification and regression training and evaluation |
| 4 | Clustering, decision boundaries, regression fit, model comparison |
| 5 | Learning Center with interactive demos, experiment history, model and report export |
| 6 | Bug audit, performance fixes, verified version support, automated testing, final documentation |

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `running scripts is disabled on this system` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once in PowerShell, then activate again. |
| `'streamlit' is not recognized` | The virtual environment is not active. Run `.venv\Scripts\Activate.ps1` first. |
| `py -3.12` not found, or `setup.bat` says Python was not found | Install Python 3.12 with `winget install -e --id Python.Python.3.12`, then close and reopen VS Code. |
| Training feels slow | SVMs and random forests slow down on large data (see Limitations). Try a smaller dataset or a faster algorithm. |
| Port 8501 already in use | Close the other Streamlit window, or run `streamlit run app.py --server.port 8502`. |
| CSV upload rejected | Check that it is a real `.csv` file (not a renamed `.xlsx`), has a header row, and is under 25 MB. |

---

## Limitations

- Designed for learning and small-to-medium datasets. CSV uploads are capped at **25 MB** and generated datasets at 20,000 rows.
- Some algorithms slow down on large data. Measured at 20,000 rows and 20 features: most models train in under 3 seconds, but Random Forest Regressor takes about 16 seconds and Support Vector Regression about 19 seconds. The app warns before slow runs.
- Agglomerative clustering is limited to 5,000 rows, because its memory use grows with the square of the row count.
- Runs locally on your machine. There are no user accounts, and experiments are stored on your own computer.
- Uses classic scikit-learn algorithms. Deep learning is outside the scope of this project.
- Decision boundaries can only be drawn for two features at a time; for wider data the app draws a clearly labelled 2-feature model instead.
- Downloaded `.joblib` model files should only be loaded if you trust their source, because loading one can run code.

## Future improvements

- Automatic hyperparameter search (grid or random search) with visual results
- t-SNE and UMAP views for exploring high-dimensional data
- Feature importance and model explanation tools
- More dataset sources, such as built-in real-world datasets
- One-click deployment to Streamlit Community Cloud

---

## Technology

| Purpose | Tools |
|---|---|
| Application | [Python](https://www.python.org/), [Streamlit](https://streamlit.io/) |
| Machine learning | [scikit-learn](https://scikit-learn.org/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/) |
| Visualisation | [Plotly](https://plotly.com/python/) (interactive charts) |
| Storage and export | SQLite, [Joblib](https://joblib.readthedocs.io/) |
| Testing | [pytest](https://docs.pytest.org/), [GitHub Actions](https://docs.github.com/actions) |

---

## Author

**Armaan Akhtar** · [GitHub](https://github.com/ArmaanAkhtar)

Feedback, ideas and bug reports are welcome. Please open an [issue](https://github.com/ArmaanAkhtar/ml-playground/issues).

<div align="center">

**If this project helped you understand machine learning a little better, consider giving it a star.**

</div>
