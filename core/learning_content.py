"""Learning Center content: plain-English guides to every algorithm and core concept.

Kept as data (no Streamlit code) so it can be tested and reused. Each algorithm
guide pairs with the matching entry in ``core.model_factory.ALGORITHMS``, which
already holds the one-line summary, the intuition and the headline equation.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Equation:
    latex: str
    meaning: str


@dataclass(frozen=True)
class AlgorithmGuide:
    key: str
    what: str
    problem: str
    how: tuple[str, ...]
    equations: tuple[Equation, ...]
    advantages: tuple[str, ...]
    disadvantages: tuple[str, ...]
    use_cases: tuple[str, ...]
    example: str
    mistakes: tuple[str, ...]


@dataclass(frozen=True)
class Topic:
    key: str
    title: str
    summary: str
    body: str                                  # Markdown
    equations: tuple[Equation, ...] = ()
    demo: str | None = None                    # key of an interactive demo
    related: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# Algorithms
# ---------------------------------------------------------------------------
ALGORITHM_GUIDES: dict[str, AlgorithmGuide] = {g.key: g for g in [
    AlgorithmGuide(
        key="logistic_regression",
        what="A classification model that predicts the probability that a row belongs to a class. Despite the "
             "name, it is used for classification, not for predicting numbers.",
        problem="Deciding between categories (spam or not spam, will churn or will stay) when you also want a "
                "probability and an explanation of which features push the decision each way.",
        how=("Multiply each feature by a weight and add them up, plus a bias term.",
             "Pass that sum through the sigmoid function, which squashes any number into the range 0 to 1.",
             "Treat the result as the probability of the positive class; predict that class if it is above 0.5.",
             "During training, adjust the weights to make the probabilities of the true classes as high as "
             "possible (this is called minimising log loss)."),
        equations=(
            Equation(r"\sigma(z) = \frac{1}{1 + e^{-z}}",
                     "The sigmoid turns any score z into a probability between 0 and 1."),
            Equation(r"L = -\frac{1}{n}\sum_i \bigl[y_i \log p_i + (1-y_i)\log(1-p_i)\bigr]",
                     "Log loss: confident wrong answers are punished heavily. Training makes this as small as "
                     "possible."),
        ),
        advantages=("Fast to train and to predict.", "Outputs probabilities, not just labels.",
                    "Weights are easy to interpret: positive weights push towards the positive class.",
                    "A strong baseline that is hard to beat on simple problems."),
        disadvantages=("Can only draw straight-line boundaries unless you add features by hand.",
                       "Sensitive to features on very different scales (scaling helps).",
                       "Struggles when features are strongly correlated with each other."),
        use_cases=("Credit approval and fraud flags", "Medical risk scores", "Email spam filtering",
                   "Any first baseline for a classification problem"),
        example="A bank wants to estimate the chance that a loan applicant will default, using income, existing "
                "debt and years employed. Logistic regression gives a probability for each applicant and shows "
                "that higher debt raises the risk while longer employment lowers it.",
        mistakes=("Using it on data with curved class boundaries (try Moons) and concluding the data is "
                  "'unpredictable'.",
                  "Forgetting to scale features, which slows training and distorts regularisation.",
                  "Reading weights as importance when features have different units."),
    ),
    AlgorithmGuide(
        key="knn_classifier",
        what="A classifier that labels a new point by looking at the k most similar training points and taking a "
             "majority vote.",
        problem="Classification where similar inputs should have similar labels and you do not want to assume "
                "any particular shape for the boundary.",
        how=("Store all training rows. There is no real training step.",
             "For a new point, measure its distance to every training point.",
             "Pick the k closest points (the neighbours).",
             "Predict the class that most of those neighbours have."),
        equations=(
            Equation(r"d(x, x') = \sqrt{\sum_j (x_j - x'_j)^2}",
                     "Euclidean distance: the straight-line distance between two points."),
            Equation(r"\hat{y} = \operatorname{mode}\{\, y_i : x_i \in N_k(x) \,\}",
                     "The prediction is the most common label among the k nearest neighbours."),
        ),
        advantages=("Simple to understand and explain.", "Can model very irregular boundaries.",
                    "No training time; new data can be added instantly."),
        disadvantages=("Slow predictions on large datasets, because every prediction compares with every row.",
                       "Very sensitive to feature scale: always standardise.",
                       "Performs poorly with many irrelevant features (the 'curse of dimensionality')."),
        use_cases=("Recommendation by similarity", "Small tabular datasets", "Pattern recognition with few features"),
        example="A music app suggests a genre for a new song by finding the 5 songs with the most similar tempo, "
                "energy and loudness, and using their most common genre.",
        mistakes=("Using k = 1, which memorises noise. Compare train and test scores as k grows.",
                  "Not scaling features, so one large-unit feature decides every distance.",
                  "Using an even k for two classes, which can produce ties."),
    ),
    AlgorithmGuide(
        key="decision_tree_classifier",
        what="A model that classifies by asking a sequence of yes/no questions about the features, like a "
             "flowchart.",
        problem="Classification where you want rules a person can read, and where features interact in "
                "non-linear ways.",
        how=("Start with all training rows in one group.",
             "Try every feature and threshold, and pick the question that makes the two resulting groups as pure "
             "as possible.",
             "Repeat inside each group until groups are pure or a limit (such as maximum depth) is reached.",
             "A new row follows the questions down to a leaf and gets that leaf's majority class."),
        equations=(
            Equation(r"\text{Gini}(S) = 1 - \sum_k p_k^2",
                     "Gini impurity: 0 when a group holds one class only, higher when classes are mixed."),
            Equation(r"\text{Entropy}(S) = -\sum_k p_k \log_2 p_k",
                     "An alternative purity measure from information theory."),
        ),
        advantages=("Easy to visualise and explain.", "No feature scaling needed.",
                    "Handles non-linear patterns and feature interactions."),
        disadvantages=("Overfits easily if allowed to grow deep.",
                       "Small changes in the data can produce a completely different tree.",
                       "Boundaries are made of axis-aligned steps, which approximate smooth curves poorly."),
        use_cases=("Business rules and eligibility checks", "Medical triage flowcharts",
                   "Explaining decisions to non-technical people"),
        example="A clinic triages patients: 'Is temperature above 38°C? If yes, is the heart rate above 100?' "
                "Each path ends in a priority level, and staff can follow the logic by hand.",
        mistakes=("Leaving max depth unlimited and trusting a 100% training score.",
                  "Assuming the first split is the 'most important' feature overall.",
                  "Using a single tree when a random forest would be far more stable."),
    ),
    AlgorithmGuide(
        key="random_forest_classifier",
        what="An ensemble of many decision trees. Each tree sees a random sample of rows and features, and the "
             "forest takes a vote.",
        problem="Accurate classification on tabular data with little tuning, when one tree is too unstable.",
        how=("Draw a random sample of rows (with replacement) for each tree, called bootstrapping.",
             "Grow a deep tree on that sample, but at each split only consider a random subset of features.",
             "Repeat for many trees.",
             "Predict by majority vote across all trees."),
        equations=(
            Equation(r"\hat{y} = \operatorname{mode}\{h_1(x), \dots, h_T(x)\}",
                     "The forest's prediction is the most common prediction among its T trees."),
            Equation(r"\operatorname{Var}(\bar{h}) = \rho\sigma^2 + \frac{1-\rho}{T}\sigma^2",
                     "Averaging T trees cuts variance, especially when the trees are not strongly correlated "
                     "(small ρ). Random feature choice keeps ρ low."),
        ),
        advantages=("Strong accuracy out of the box.", "Resistant to overfitting compared with one tree.",
                    "No scaling needed; handles mixed feature types.", "Gives feature-importance estimates."),
        disadvantages=("Slower and larger than a single tree.", "Harder to explain than one tree.",
                       "Cannot extrapolate beyond the range of the training data."),
        use_cases=("Customer churn prediction", "Fraud detection", "Most tabular classification problems"),
        example="A telecom company predicts which customers will cancel next month from usage, contract type and "
                "support calls. A forest of 200 trees gives stable, accurate predictions where one tree "
                "changed with every data refresh.",
        mistakes=("Believing more trees can cause overfitting; extra trees mostly just cost time.",
                  "Ignoring class imbalance; consider class weights or a different metric.",
                  "Treating impurity-based feature importance as exact."),
    ),
    AlgorithmGuide(
        key="svm_classifier",
        what="A classifier that finds the boundary with the widest possible margin between classes, and can use "
             "kernels to draw curved boundaries.",
        problem="Classification with clear but possibly curved separation, on small to medium datasets.",
        how=("Look for the boundary that leaves the widest empty gap (margin) between the classes.",
             "Allow some points inside the margin or on the wrong side, with a penalty controlled by C.",
             "With a kernel, compare points in a richer feature space without computing it directly, which "
             "allows curved boundaries.",
             "Only the points on or inside the margin (the support vectors) shape the final boundary."),
        equations=(
            Equation(r"\min_{w,b}\ \tfrac12\lVert w\rVert^2 + C\sum_i \max(0,\ 1 - y_i(w^\top x_i + b))",
                     "Keep the margin wide (small ‖w‖) while paying a cost C for each margin violation."),
            Equation(r"K(x, x') = \exp(-\gamma \lVert x - x' \rVert^2)",
                     "The RBF kernel: similarity that fades with distance. Larger γ means more local, wigglier "
                     "boundaries."),
        ),
        advantages=("Effective in high-dimensional spaces.", "Kernels capture complex boundaries.",
                    "Only support vectors matter, which makes the model compact."),
        disadvantages=("Training gets slow on large datasets (tens of thousands of rows and up).",
                       "Requires feature scaling.", "C and γ need tuning; results are sensitive to them.",
                       "Does not give calibrated probabilities by default."),
        use_cases=("Text classification", "Image and signal classification on modest datasets",
                   "Bioinformatics"),
        example="A lab classifies tissue samples as healthy or diseased from 500 gene-expression measurements but "
                "only 200 patients. An SVM with a linear kernel separates them well despite there being more "
                "features than samples.",
        mistakes=("Forgetting to scale features.", "Using a huge C, which fits every noisy point.",
                  "Running an RBF SVM on a very large dataset and waiting a long time."),
    ),
    AlgorithmGuide(
        key="gaussian_nb",
        what="A probabilistic classifier based on Bayes' rule, which assumes the features are independent and "
             "each follows a bell curve within each class.",
        problem="Fast classification, especially as a baseline or when training data is limited.",
        how=("For each class, learn the average and spread of every feature.",
             "Also learn how common each class is overall (the prior).",
             "For a new row, compute how likely its feature values are under each class.",
             "Multiply by the prior and pick the class with the highest result."),
        equations=(
            Equation(r"P(y \mid x) = \frac{P(x \mid y)\,P(y)}{P(x)}",
                     "Bayes' rule: update the prior belief P(y) using the evidence x."),
            Equation(r"P(x \mid y) = \prod_j \mathcal{N}(x_j;\ \mu_{y,j}, \sigma^2_{y,j})",
                     "The 'naive' assumption: multiply the probabilities of each feature as if they were "
                     "independent."),
        ),
        advantages=("Extremely fast to train and predict.", "Works with little data.",
                    "Handles many features well.", "Simple and transparent."),
        disadvantages=("The independence assumption is rarely true.",
                       "Its probabilities tend to be over-confident.",
                       "Can only draw quadratic (gently curved) boundaries."),
        use_cases=("Text classification such as spam filtering", "Real-time prediction with tight limits",
                   "Quick baselines"),
        example="A support system routes incoming tickets to billing, technical or account teams. Naive Bayes "
                "trains in milliseconds on thousands of tickets and gives a good first routing guess.",
        mistakes=("Trusting its probabilities as exact.",
                  "Including several copies of the same information, which it counts multiple times.",
                  "Expecting it to beat flexible models on complex boundaries."),
    ),
    AlgorithmGuide(
        key="linear_regression",
        what="A model that predicts a number as a weighted sum of the features: the best-fitting straight line "
             "(or flat plane).",
        problem="Predicting a continuous value when the relationship is roughly linear, and you want to know how "
                "much each feature contributes.",
        how=("Guess a weight for each feature and an intercept.",
             "Compute the prediction for every training row.",
             "Measure the squared difference between each prediction and the true value.",
             "Choose the weights that make the total squared error as small as possible; for linear regression "
             "this has an exact formula."),
        equations=(
            Equation(r"\hat{y} = w_0 + w_1 x_1 + \dots + w_p x_p",
                     "Each weight w_j is how much the prediction changes when x_j increases by 1."),
            Equation(r"\text{MSE} = \frac1n \sum_i (y_i - \hat{y}_i)^2",
                     "The training objective: average squared error."),
        ),
        advantages=("Very fast and simple.", "Coefficients are easy to interpret.",
                    "A strong baseline that shows how much is explained by straight-line effects."),
        disadvantages=("Cannot capture curves without extra features.", "Sensitive to outliers.",
                       "Unstable coefficients when features are strongly correlated."),
        use_cases=("Estimating house prices from size", "Sales forecasting with clear trends",
                   "Measuring the effect of one factor while controlling for others"),
        example="A café estimates daily coffee sales from temperature and day of the week. The model shows sales "
                "drop by about 12 cups for every extra degree of heat.",
        mistakes=("Fitting a line to clearly curved data (try the Nonlinear regression dataset).",
                  "Reading correlation as causation from the coefficients.",
                  "Extrapolating far outside the range of the training data."),
    ),
    AlgorithmGuide(
        key="polynomial_regression",
        what="Linear regression on expanded features (x², x³, x₁·x₂ and so on), so the fitted curve can bend.",
        problem="Predicting a number when the relationship is smooth but curved.",
        how=("Create new columns: powers of each feature and products of pairs, up to the chosen degree.",
             "Fit ordinary linear regression on the expanded columns.",
             "The model is still linear in its weights, but the curve it draws is not a straight line."),
        equations=(
            Equation(r"\hat{y} = w_0 + w_1 x + w_2 x^2 + \dots + w_d x^d",
                     "A degree-d polynomial in one feature."),
            Equation(r"\binom{p + d}{d}",
                     "The number of terms grows quickly with p features and degree d, which is why high degrees "
                     "overfit."),
        ),
        advantages=("Captures curved relationships with a simple, fast model.",
                    "Still has an exact solution, like linear regression."),
        disadvantages=("High degrees overfit and swing wildly at the edges of the data.",
                       "The number of features explodes with many inputs.", "Needs scaling for stability."),
        use_cases=("Physical relationships such as speed and stopping distance", "Growth curves",
                   "Smoothing a trend with one or two inputs"),
        example="An engineer models how a car's stopping distance grows with speed. A straight line underestimates "
                "at high speed; a degree-2 polynomial matches the physics.",
        mistakes=("Raising the degree until training error is zero.", "Using it with many input features.",
                  "Trusting predictions outside the training range, where polynomials shoot off."),
    ),
    AlgorithmGuide(
        key="decision_tree_regressor",
        what="A decision tree that predicts numbers: each leaf predicts the average target of the training rows "
             "that reach it.",
        problem="Predicting a number when the relationship has thresholds, steps or interactions.",
        how=("Start with all rows.",
             "Pick the feature and threshold that most reduce the spread (variance) of the target in the two "
             "resulting groups.",
             "Keep splitting until a stopping rule is met.",
             "Predict the average target of the leaf a new row lands in."),
        equations=(
            Equation(r"\hat{y}(x) = \frac{1}{|L(x)|}\sum_{i \in L(x)} y_i",
                     "A prediction is the mean of the training targets in the same leaf."),
            Equation(r"\Delta = \operatorname{Var}(S) - \tfrac{|S_L|}{|S|}\operatorname{Var}(S_L) - "
                     r"\tfrac{|S_R|}{|S|}\operatorname{Var}(S_R)",
                     "A split is chosen to maximise this reduction in variance."),
        ),
        advantages=("Readable rules.", "No scaling needed.", "Captures thresholds and interactions."),
        disadvantages=("Predictions form a staircase, not a smooth curve.", "Overfits when deep.",
                       "Cannot predict values outside the training range."),
        use_cases=("Pricing with clear tiers", "Explaining what drives a numeric outcome"),
        example="An insurer predicts claim cost: 'Driver under 25? Car older than 10 years?' Each leaf gives an "
                "average expected cost that an underwriter can check.",
        mistakes=("Unlimited depth: one leaf per training row, perfect training score, poor test score.",
                  "Expecting smooth predictions."),
    ),
    AlgorithmGuide(
        key="random_forest_regressor",
        what="Many regression trees trained on random samples of rows and features, with their predictions "
             "averaged.",
        problem="Accurate numeric prediction on tabular data with little tuning.",
        how=("Bootstrap a random sample of rows for each tree.",
             "Grow each tree using a random subset of features at every split.",
             "Average the predictions of all trees."),
        equations=(
            Equation(r"\hat{y}(x) = \frac1T\sum_{t=1}^{T} h_t(x)",
                     "The forest's prediction is the average of its trees."),
        ),
        advantages=("Strong accuracy without much tuning.", "Smoother than a single tree.",
                    "Robust to outliers and irrelevant features."),
        disadvantages=("Cannot extrapolate beyond training targets.", "Larger and slower than one tree.",
                       "Less interpretable."),
        use_cases=("House price prediction", "Demand forecasting with many features",
                   "Energy consumption estimates"),
        example="A delivery company predicts delivery times from distance, traffic, weather and driver. The forest "
                "is far more accurate than one tree and does not need the features scaled.",
        mistakes=("Using it to forecast beyond the range seen in training (for example, record-high values).",
                  "Comparing training R² instead of test R²."),
    ),
    AlgorithmGuide(
        key="svr",
        what="The regression version of the support vector machine: it fits a function that keeps most points "
             "inside a tube of width ε and ignores small errors.",
        problem="Numeric prediction on small to medium datasets, especially with noise and outliers.",
        how=("Define a tube of half-width ε around the prediction.",
             "Errors inside the tube cost nothing.",
             "Points outside the tube are penalised in proportion to how far out they are, weighted by C.",
             "Kernels allow curved functions, just as in SVM classification."),
        equations=(
            Equation(r"\min\ \tfrac12\lVert w\rVert^2 + C\sum_i \max(0,\ |y_i - \hat{y}_i| - \varepsilon)",
                     "Keep the function flat, and only pay for errors larger than ε."),
        ),
        advantages=("Robust to small noise.", "Kernels capture non-linear relationships.",
                    "Works well with few rows."),
        disadvantages=("Slow on large datasets.", "Requires scaling.", "Three settings (C, ε, kernel) to tune."),
        use_cases=("Small scientific datasets", "Financial time-series features",
                   "Engineering measurements with noise"),
        example="A materials lab predicts a polymer's strength from its composition using 150 measured samples. "
                "SVR with an RBF kernel fits the curved relationship without chasing measurement noise.",
        mistakes=("Leaving ε at a value that is huge compared with the target's scale.",
                  "Not scaling the features."),
    ),
    AlgorithmGuide(
        key="kmeans",
        what="A clustering algorithm that splits the data into k groups, each represented by its centre (the mean "
             "of its points).",
        problem="Finding natural groups in unlabelled data when you expect roughly round, similar-sized groups.",
        how=("Choose k starting centres (k-means++ spreads them out sensibly).",
             "Assign every point to its nearest centre.",
             "Move each centre to the average of its assigned points.",
             "Repeat the last two steps until assignments stop changing."),
        equations=(
            Equation(r"\min \sum_{j=1}^{k}\sum_{x \in C_j} \lVert x - \mu_j\rVert^2",
                     "Make the total squared distance from points to their cluster centre as small as possible."),
            Equation(r"\mu_j = \frac{1}{|C_j|}\sum_{x \in C_j} x",
                     "Each centre is the mean of its cluster's points."),
        ),
        advantages=("Fast and scales to large datasets.", "Simple to understand.",
                    "Can assign new points to clusters."),
        disadvantages=("You must choose k.", "Assumes round, similar-sized clusters.",
                       "Sensitive to outliers and feature scale.", "Results depend on the starting centres."),
        use_cases=("Customer segmentation", "Image colour compression", "Grouping documents or products"),
        example="A retailer groups 50,000 customers by spending, visit frequency and basket size into 4 segments, "
                "then designs a different promotion for each.",
        mistakes=("Picking k without comparing several values (use the silhouette score).",
                  "Using it on curved or very uneven clusters (try Moons and compare with DBSCAN).",
                  "Forgetting to scale features."),
    ),
    AlgorithmGuide(
        key="dbscan",
        what="A density-based clustering algorithm: clusters are dense regions of points, and isolated points are "
             "labelled as noise.",
        problem="Finding clusters of any shape, without choosing their number, while flagging outliers.",
        how=("For each point, count the neighbours within distance eps.",
             "Points with at least min_samples neighbours are core points.",
             "Core points within eps of each other join the same cluster, along with their neighbours.",
             "Points that are not reachable from any core point are noise."),
        equations=(
            Equation(r"N_\varepsilon(x) = \{\, y : \lVert x - y \rVert \le \varepsilon \,\}",
                     "The eps-neighbourhood of a point."),
            Equation(r"|N_\varepsilon(x)| \ge m \Rightarrow x \text{ is a core point}",
                     "A point is a core point if its neighbourhood holds at least m points."),
        ),
        advantages=("Finds clusters of arbitrary shape.", "Detects outliers automatically.",
                    "No need to choose the number of clusters."),
        disadvantages=("One eps must suit every cluster, so clusters of different densities are hard.",
                       "Sensitive to eps and min_samples.", "Cannot assign new points after fitting.",
                       "Struggles in high dimensions."),
        use_cases=("Geographic hotspots (crime, taxi pick-ups)", "Anomaly detection", "Irregularly shaped groups"),
        example="A city maps taxi pick-up locations. DBSCAN finds the dense hotspots (stations, airports) of any "
                "shape and ignores scattered one-off pick-ups as noise.",
        mistakes=("Keeping the default eps on every dataset; tune it, since scaled data changes the right value.",
                  "Reading noise points as errors; often they are the interesting outliers."),
    ),
    AlgorithmGuide(
        key="agglomerative",
        what="A hierarchical clustering algorithm that starts with every point alone and repeatedly merges the "
             "two closest clusters.",
        problem="Grouping data when you want to see how groups nest inside each other, on small to medium "
                "datasets.",
        how=("Treat every point as its own cluster.",
             "Find the two closest clusters, according to the linkage rule, and merge them.",
             "Repeat until the chosen number of clusters remains.",
             "The full merge history forms a tree called a dendrogram."),
        equations=(
            Equation(r"d_{\text{single}}(A,B) = \min_{a\in A, b\in B} \lVert a - b \rVert",
                     "Single linkage: the closest pair of points. Follows chains and long shapes."),
            Equation(r"d_{\text{complete}}(A,B) = \max_{a\in A, b\in B} \lVert a - b \rVert",
                     "Complete linkage: the farthest pair. Produces compact clusters."),
        ),
        advantages=("Shows a hierarchy of groups.", "Different linkages suit different shapes.",
                    "Deterministic: no random start."),
        disadvantages=("Memory and time grow with the square of the number of rows.",
                       "Merges cannot be undone.", "Cannot assign new points after fitting."),
        use_cases=("Biological taxonomies", "Grouping documents by topic", "Small customer or product datasets"),
        example="A biologist clusters 300 plant samples by leaf measurements and sees how species group into "
                "families at different levels of the hierarchy.",
        mistakes=("Running it on tens of thousands of rows.",
                  "Using ward linkage and expecting it to follow curved shapes; try single linkage."),
    ),
]}


# ---------------------------------------------------------------------------
# Core concepts
# ---------------------------------------------------------------------------
TOPICS: dict[str, Topic] = {t.key: t for t in [
    Topic(
        "supervised", "Supervised learning",
        "Learning from examples that come with the right answer.",
        """In supervised learning every training row has a **label**: the answer we want the model to predict.
The model studies many (input, answer) pairs and learns a rule that maps inputs to answers, so it can
answer for new inputs it has never seen.

- **Classification** predicts a category (spam / not spam).
- **Regression** predicts a number (a house price).

The key question is always: *does the rule work on new data?* That is why we hold back a test set.""",
        related=("views/model_laboratory.py",),
    ),
    Topic(
        "unsupervised", "Unsupervised learning",
        "Finding structure in data that has no answers attached.",
        """In unsupervised learning there are **no labels**. The algorithm looks for patterns on its own: groups of
similar rows (clustering), the main directions of variation (dimensionality reduction, such as PCA), or
unusual rows (anomaly detection).

Because there is no right answer, judging quality is harder. Scores like the silhouette describe how
*well-formed* the groups are, not whether they are *meaningful*. Always look at the result and ask whether it
makes sense for your problem.""",
        related=("views/model_laboratory.py",),
    ),
    Topic(
        "regression", "Regression",
        "Predicting a number.",
        """Regression models predict a continuous value: a price, a temperature, a delivery time. They are judged by
how far their predictions are from the truth.

- **MAE** is the average size of an error, in the target's units.
- **RMSE** punishes big errors more than small ones.
- **R²** is the share of the target's variation the model explains (1 is perfect, 0 is no better than always
  predicting the average).

Always look at the residual plot as well: a pattern in the errors means the model is missing something.""",
        equations=(Equation(r"R^2 = 1 - \frac{\sum_i (y_i - \hat{y}_i)^2}{\sum_i (y_i - \bar{y})^2}",
                            "R² compares the model's errors with the errors of always predicting the mean."),),
        related=("views/model_laboratory.py",),
    ),
    Topic(
        "classification", "Classification",
        "Predicting a category.",
        """Classification models assign each row to a class. Many also give a probability or score, which lets you
choose a **threshold**: a lower threshold catches more positives but raises more false alarms.

Accuracy alone can mislead. If 95% of emails are not spam, a model that never flags spam is 95% accurate and
completely useless. Look at **precision** (how many alarms were right), **recall** (how many real cases were
found), their balance **F1**, and the **confusion matrix**.""",
        equations=(Equation(r"\text{Precision} = \frac{TP}{TP + FP}, \qquad \text{Recall} = \frac{TP}{TP + FN}",
                            "TP = true positives, FP = false positives, FN = false negatives."),),
        related=("views/model_laboratory.py",),
    ),
    Topic(
        "clustering", "Clustering",
        "Grouping similar rows without labels.",
        """Clustering puts similar rows into the same group. Different algorithms have different ideas of a 'group':

- **K-Means**: round blobs around a centre. You choose how many.
- **DBSCAN**: dense regions of any shape, with outliers left out as noise.
- **Agglomerative**: groups built by repeatedly merging the closest pairs.

There is no single correct clustering. Try several algorithms, compare silhouette scores, and look at the
cluster map. On Moons, K-Means scores well on silhouette while cutting both moons in half; DBSCAN follows
their shape.""",
        related=("views/model_laboratory.py", "views/model_comparison.py"),
    ),
    Topic(
        "train_test", "Training and testing",
        "Why we hide some data from the model.",
        """A model can always look perfect on data it has already seen. The real question is how it performs on
**new** data. So before training we split the rows:

- the **training set** (typically 70–80%) is what the model learns from;
- the **test set** is locked away and used once, at the end, to measure performance honestly.

Everything the model learns, including filling missing values and scaling, must come from the training set
only. Using test data in any of these steps is called **data leakage**, and it makes scores look better than
they will be in real use. In this app, preprocessing lives inside a scikit-learn Pipeline that is fitted on
the training rows only.

For classification, a **stratified** split keeps the same class proportions in both sets.""",
        related=("views/model_laboratory.py",),
    ),
    Topic(
        "overfitting", "Overfitting and underfitting",
        "Too complex memorises noise; too simple misses the pattern.",
        """- **Underfitting**: the model is too simple to capture the real pattern. Training and test scores are
  both poor.
- **Overfitting**: the model is so flexible that it learns the noise in the training data. The training score
  is excellent, but the test score is much worse.
- **A good fit** sits in between: the training score is good and the test score is close to it.

The demo below fits polynomials of increasing degree to noisy data. Watch the training error keep falling
while the test error first falls, then rises.""",
        demo="overfitting",
        related=("views/model_laboratory.py",),
    ),
    Topic(
        "bias_variance", "Bias-variance trade-off",
        "Every model balances being too rigid against being too sensitive.",
        """A model's error on new data comes from three sources:

- **Bias**: error from wrong assumptions (a straight line for a curve). High bias leads to underfitting.
- **Variance**: error from being too sensitive to the particular training sample. High variance leads to
  overfitting: train on a different sample and you get a very different model.
- **Noise**: randomness in the data that no model can remove.

Making a model more flexible lowers bias but raises variance. The best model finds the balance. Random forests
reduce variance by averaging many high-variance trees; regularisation reduces variance by limiting how far
weights can grow.""",
        equations=(Equation(r"\mathbb{E}\big[(y - \hat{f}(x))^2\big] = \text{Bias}^2 + \text{Variance} + "
                            r"\sigma^2_{\text{noise}}",
                            "Expected test error splits into bias, variance and irreducible noise."),),
        demo="overfitting",
    ),
    Topic(
        "gradient_descent", "Gradient descent",
        "How many models find good weights: by walking downhill on the error.",
        """Many models (logistic regression, neural networks) learn by **gradient descent**:

1. Start with some weights.
2. Measure the error (the *loss*).
3. Work out which direction of change reduces the loss fastest: the negative **gradient**.
4. Take a small step in that direction. The step size is the **learning rate**.
5. Repeat until the loss stops falling.

If the learning rate is too small, training crawls. If it is too large, each step overshoots and the loss can
explode. The demo fits a line to data with gradient descent so you can try different learning rates.""",
        equations=(Equation(r"w \leftarrow w - \eta \, \nabla_w L(w)",
                            "Update the weights by a step of size η (the learning rate) against the gradient."),),
        demo="gradient_descent",
    ),
    Topic(
        "scaling", "Feature scaling",
        "Putting features on comparable scales so none dominates by accident.",
        """Features often use very different units: age in years (0–100), income in rupees (0–10,000,000).
Algorithms that measure **distance** (KNN, SVM, K-Means, DBSCAN) or use **gradient descent** (logistic regression)
are thrown off: the large-unit feature dominates simply because its numbers are bigger.

**Standardisation** rescales each feature to mean 0 and standard deviation 1. Trees and forests split on
one feature at a time and do not need it.

The scaler's mean and standard deviation must be learned from the **training set only**. The demo trains KNN on
data where one feature is stretched by a factor of 1,000, with and without scaling.""",
        equations=(Equation(r"z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}",
                            "Standardisation, using statistics from the training data."),),
        demo="scaling",
    ),
    Topic(
        "cross_validation", "Cross-validation",
        "A more reliable score than a single split.",
        """One train/test split can be lucky or unlucky. **K-fold cross-validation** uses the training data more
fully:

1. Split the training rows into k equal folds.
2. Train on k−1 folds and score on the remaining one.
3. Repeat k times so every fold is used once for scoring.
4. Report the average score and its spread.

Use cross-validation scores to **choose** between models and settings. Keep the test set for one final check.
Choosing by test score again and again quietly turns the test set into training data. The Model Comparison
page follows exactly this protocol.""",
        demo="cross_validation",
        related=("views/model_comparison.py",),
    ),
    Topic(
        "regularization", "Regularisation",
        "Penalising complexity so the model generalises better.",
        """Regularisation adds a penalty for large weights to the training objective. The model then prefers simpler
explanations, which reduces overfitting.

- **L2 (Ridge)** shrinks all weights smoothly towards zero.
- **L1 (Lasso)** can push some weights exactly to zero, which removes those features.

In scikit-learn's logistic regression and SVM, the setting **C** is the *inverse* of regularisation
strength: a small C means strong regularisation. The demo shows Ridge regression weights shrinking as the
penalty grows.""",
        equations=(Equation(r"L_{\text{ridge}} = \sum_i (y_i - \hat{y}_i)^2 + \alpha \sum_j w_j^2",
                            "Ridge: squared error plus α times the sum of squared weights."),),
        demo="regularization",
    ),
    Topic(
        "evaluation", "Model evaluation",
        "Choosing the right measure, and reading it honestly.",
        """A metric only means something if it matches your goal:

- Missing a disease is worse than a false alarm, so prioritise **recall**.
- Flagging honest customers as fraud is costly, so prioritise **precision**.
- If big prediction errors hurt much more than small ones, use **RMSE**; otherwise **MAE** is easier to
  explain.

Habits that keep evaluation honest:

- Always compare against a simple baseline.
- Report test scores, not training scores.
- Check scores across several random seeds or folds; a single number hides variability.
- Look at the errors themselves: the confusion matrix and residual plots, not just a summary score.""",
        related=("views/model_laboratory.py", "views/model_comparison.py"),
    ),
]}
