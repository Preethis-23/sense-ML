# Antigravity Master Prompt – SenseML Beginner Learning Mode

## 1. Project Context

You are working on **SenseML**, an existing Automated Machine Learning (AutoML) platform built using Python, Streamlit, Scikit-learn, and other supporting technologies.

The existing project has:

- 9 modular ML engines.
- 20 ML algorithms:
  - 9 Classification algorithms.
  - 8 Regression algorithms.
  - 3 Clustering algorithms.
- Dataset profiling and data quality diagnosis.
- Automated preprocessing and Scikit-learn pipeline generation.
- 5-fold cross-validation.
- 12 evaluation metrics.
- Model comparison and leaderboard.
- 3 explainability methods.
- Model and artifact export functionality.
- An existing 11-page Streamlit application.

**IMPORTANT:** This is an enhancement to an existing project, not a new project. First inspect the entire existing codebase, understand its architecture, identify the existing algorithms, their training implementations, preprocessing logic, and visualization capabilities.

Do not rewrite existing functionality unnecessarily.

---

## 2. Main Objective

Build a comprehensive **Beginner Learning Mode** that transforms SenseML from a conventional AutoML platform into an interactive Machine Learning learning and experimentation platform.

The target user is a beginner who understands basic Python but does not understand how Machine Learning algorithms actually work.

The platform should help beginners understand ML concepts through:

- Interactive visualizations.
- Step-by-step algorithm explanations.
- Real dataset experimentation.
- Dynamic parameter adjustments.
- Training process visualization.
- Prediction visualization.
- Model performance interpretation.
- Interactive experimentation.

The objective is NOT to display static charts with explanations.

The objective is to let users interact with the data, change parameters, observe model behaviour, and understand WHY the algorithm produces a particular result.

A beginner should be able to upload their own dataset and visually explore how different algorithms learn from it.

---

## 3. User Workflow

Implement the following workflow:

### Step 1: Enter Learning Mode

Introduce a dedicated Learning Mode in the existing application.

The landing page should clearly distinguish:

- Learning Mode – Understand ML algorithms visually.
- Professional Mode – Train and evaluate ML models using AutoML.

For this task, focus on implementing Learning Mode. Preserve the existing Professional Mode.

### Step 2: Upload Dataset

Allow users to upload CSV datasets.

After uploading:

1. Display a dataset preview.
2. Display the number of rows and columns.
3. Identify numerical and categorical features.
4. Identify missing values and duplicates.
5. Allow users to select the target column.
6. Allow users to select input features.
7. Infer the problem type where possible.
8. Let users manually override the inferred problem type.

Support classification, regression, and clustering.

Provide understandable explanations for each dataset characteristic.

### Step 3: Select an Algorithm

Display the available algorithms grouped into:

- Classification.
- Regression.
- Clustering.

For every algorithm, provide:

- Algorithm name.
- Simple explanation.
- What problem it solves.
- When to use it.
- How it learns.
- Advantages and limitations.
- Important hyperparameters.

Allow users to select an algorithm and enter its interactive learning workspace.

---

## 4. Core Requirement: Interactive Algorithm Visualizations

This is the most important part of the implementation.

Create dedicated visualization experiences for the existing 20 algorithms.

Do not use the same generic visualization for every algorithm.

Each visualization must represent the actual working principle of its corresponding algorithm.

### A. Classification Algorithms

Implement suitable interactive visualizations for the existing classification algorithms.

Examples of required behaviour:

**1. Logistic Regression**
- Display a 2D scatter plot.
- Visualize the classification decision boundary.
- Show predicted probabilities.
- Allow users to adjust the classification threshold.
- Show how changing the threshold affects predictions.
- Explain decision boundaries and probability-based classification.

**2. Decision Tree**
- Visually display the decision tree structure.
- Show how the dataset is divided into branches.
- Explain feature selection and splitting.
- Allow users to change maximum depth.
- Show how increasing tree depth affects complexity and overfitting.

**3. K-Nearest Neighbors**
- Display data points in a 2D feature space.
- Allow users to select a new observation.
- Display its nearest neighbors.
- Allow adjustment of K.
- Show how the predicted class changes when K changes.

**4. Random Forest**
- Visualize multiple decision trees contributing to a final prediction.
- Explain voting and ensemble learning.
- Allow adjustment of the number of trees.
- Show how individual predictions contribute to the final result.

**5. Support Vector Machine**
- Display the separating hyperplane.
- Visualize support vectors and margins.
- Allow users to change relevant parameters such as C and kernel.
- Explain how the decision boundary changes.

Implement appropriate visualizations for the remaining classification algorithms based on their actual mathematical and computational principles.

### B. Regression Algorithms

Implement suitable visualizations for all 8 existing regression algorithms.

Examples:

**1. Linear Regression**
- Display observations as a scatter plot.
- Display the fitted regression line.
- Show predicted values.
- Visualize residual errors using vertical lines.
- Allow users to manipulate observations and observe how the fitted line changes.
- Explain slope, intercept, predictions, and residuals.

**2. Decision Tree Regression**
- Display how the feature space is divided into regions.
- Show the prediction for each region.
- Allow users to adjust tree depth.
- Explain how the model creates piecewise predictions.

**3. Random Forest Regression**
- Display predictions from individual trees.
- Show how predictions are aggregated.
- Explain ensemble averaging.

**4. KNN Regression**
- Allow users to select an observation.
- Display its nearest neighbors.
- Show how their target values contribute to the prediction.
- Allow adjustment of K.

Implement equivalent algorithm-specific experiences for the remaining regression algorithms.

### C. Clustering Algorithms

Implement suitable interactive visualizations for all 3 existing clustering algorithms.

Examples:

**1. K-Means**
- Display observations in a 2D feature space.
- Show cluster centroids.
- Visualize the assignment of observations to clusters.
- Animate or step through centroid updates.
- Allow users to change K.
- Explain assignment and centroid recalculation.

**2. DBSCAN**
- Display clusters and noise points.
- Allow users to adjust epsilon and minimum samples.
- Show how changing these parameters affects cluster formation.
- Explain core points, border points, and noise points.

**3. Third Existing Clustering Algorithm**
- Inspect the actual implementation.
- Create an algorithm-specific visualization.
- Explain its underlying working principle.
- Provide interactive parameter adjustments where applicable.

**Important:** Do not assume the algorithms listed in these examples are the exact existing implementations. Inspect the repository and map the visualizations to the actual 20 supported algorithms.

---

## 5. Training Process Visualization

Users must understand what happens when an algorithm is trained.

For each algorithm, provide an appropriate visual representation of its training process.

Examples:

- Linear Regression: fitting a line by minimizing prediction errors.
- KNN: finding nearest observations during prediction.
- Decision Tree: recursively splitting the dataset.
- Random Forest: training multiple decision trees.
- K-Means: assigning points and updating centroids.
- DBSCAN: identifying density-connected regions.

Where appropriate, provide:

- Step-by-step execution.
- Play, pause, and reset controls.
- Training progress.
- Current parameter values.
- Intermediate model states.
- Final predictions.

Do not fake training animations. Visualizations should be connected to real computations or clearly identified illustrative simulations.

If an algorithm does not expose intermediate training states, create a faithful educational simulation that demonstrates its underlying principle.

Clearly distinguish the educational simulation from the actual Scikit-learn model execution.

---

## 6. Interactive Experiment Playground

Create a dedicated experimentation area for each algorithm.

Users should be able to modify relevant parameters and immediately observe their effects.

Examples:

- Change K in KNN.
- Change maximum depth in Decision Trees.
- Change C and kernel in SVM.
- Change the number of estimators in Random Forest.
- Change K in K-Means.
- Change epsilon in DBSCAN.

Display the impact of these changes on:

1. Decision boundaries or model behaviour.
2. Predictions.
3. Training performance.
4. Validation or test performance.
5. Relevant evaluation metrics.

Include reset-to-default functionality.

Where possible, allow users to compare two parameter configurations side by side.

Ensure parameter changes trigger the correct computation without unnecessarily retraining unrelated models.

---

## 7. Visual Explanation of Important ML Concepts

Build contextual explanations alongside the visualizations.

Cover concepts such as:

- Features and target variables.
- Training and testing datasets.
- Training versus prediction.
- Underfitting and overfitting.
- Bias and variance.
- Model complexity.
- Noise and outliers.
- Missing values.
- Feature scaling.
- Decision boundaries.
- Hyperparameters.
- Cross-validation.
- Generalization.
- Evaluation metrics.

Explanations must be simple, technically correct, and connected to the user's current experiment.

For example, when a user increases Decision Tree depth, explain why the model may start memorizing the training data rather than learning general patterns.

Avoid dumping lengthy textbook explanations.

Use short explanations, diagrams, examples, and contextual tooltips.

---

## 8. Experiment Results and Performance Visualization

After training an algorithm, display its actual results.

For classification:
- Confusion matrix.
- Accuracy.
- Precision.
- Recall.
- F1-score.
- ROC-AUC where applicable.

For regression:
- Actual versus predicted values.
- Residual distribution.
- MAE.
- MSE.
- RMSE.
- R².

For clustering:
- Cluster visualization.
- Cluster distribution.
- Silhouette score where applicable.
- Davies-Bouldin index where applicable.

Explain what each metric means and whether a higher or lower value is better.

Clearly distinguish training performance from validation and test performance.

Do not present accuracy as the universal measure of model quality.

---

## 9. AI Learning Assistant – Prepare the Integration Architecture

Design the Learning Mode so that an AI tutor can be integrated without major architectural changes.

The future AI tutor should understand:

- The uploaded dataset and its schema.
- The selected algorithm.
- Current hyperparameters.
- Current experiment state.
- Model predictions.
- Evaluation results.
- Visualizations and observed behaviour.

Users should eventually be able to ask:

- Why did my model predict this?
- Why is my decision tree overfitting?
- What happens if I change this parameter?
- Why is this point classified as noise?
- Explain this graph.
- Which algorithm should I try next?

For this implementation, create the necessary integration interfaces and structured experiment context.

Do not introduce a dummy chatbot or claim AI functionality has been implemented if it has not.

Keep the AI integration modular so an LLM-backed assistant can be connected in a later phase.

---

## 10. UI/UX Requirements

The interface must be intuitive for someone learning ML for the first time.

Design a clean, modern, professional educational experience.

Suggested workspace layout:

**Top section**
- Algorithm name.
- Short description.
- Problem type.
- Current dataset.

**Main workspace**
- Interactive visualization.
- Dataset controls.
- Algorithm parameters.

**Side panel**
- Step-by-step explanation.
- Important concepts.
- Contextual guidance.

**Bottom section**
- Predictions.
- Evaluation metrics.
- Experiment observations.

Use:
- Interactive charts.
- Scatter plots.
- Decision boundaries.
- Tree diagrams.
- Animated transitions where meaningful.
- Tooltips.
- Expandable explanations.
- Clear legends and labels.

Avoid:
- Excessive text.
- Crowded dashboards.
- Unnecessary animations.
- Static charts presented as interactive experiences.
- Generic visualizations reused across unrelated algorithms.

The UI should be responsive and consistent with the existing SenseML design system.

---

## 11. Technical and Architectural Requirements

Before implementation:

1. Inspect the existing project structure.
2. Identify all 20 algorithm implementations.
3. Identify the 9 existing modular engines.
4. Understand existing dataset preprocessing and feature selection.
5. Identify existing charting and visualization libraries.
6. Identify reusable components.
7. Identify existing session-state and experiment-management mechanisms.
8. Identify possible conflicts with existing functionality.

Then implement the Learning Mode using the existing architecture wherever possible.

Technical requirements:

- Python and Streamlit compatibility.
- Reuse existing Scikit-learn implementations.
- Separate visualization logic from ML training logic.
- Create reusable algorithm-specific visualization components.
- Use a consistent experiment context.
- Maintain session state correctly.
- Handle numerical and categorical features.
- Support dimensionality reduction for datasets with more than two features when visualizing in 2D.
- Clearly explain that 2D projections may not represent the complete feature space.
- Handle missing values and unsupported dataset formats gracefully.
- Prevent unnecessary recomputation.
- Validate user inputs.
- Handle large datasets without freezing the UI.
- Avoid data leakage between training and test sets.

Use existing dependencies wherever practical. Introduce additional dependencies only when necessary.

Do not hardcode datasets or algorithm results.

All actual training results must come from the uploaded dataset.

---

## 12. Testing and Validation

Test the implementation using different datasets.

Include:

- Binary classification.
- Multiclass classification.
- Regression.
- Clustering.
- Datasets with missing values.
- Datasets with categorical features.
- Datasets with imbalanced classes.
- Datasets with outliers.
- Datasets with more than two features.

Verify:

1. Every supported algorithm has an appropriate learning visualization.
2. Visualizations correspond to the correct algorithm.
3. Parameter changes update the expected outputs.
4. Predictions are based on actual model computations.
5. Evaluation metrics are calculated correctly.
6. Session state does not mix experiments.
7. Dataset uploads do not break existing functionality.
8. Existing Professional Mode continues to work.
9. Existing model export functionality remains functional.
10. No regressions are introduced in the existing application.

Add automated tests for the new reusable components and core visualization logic.

---

## 13. Implementation Strategy

Implement this in logical stages rather than attempting to create all 20 visualizations in one unverified step.

Suggested stages:

**Stage 1:** Repository analysis, Learning Mode navigation, dataset upload, and feature selection.

**Stage 2:** Build reusable visualization architecture and implement interactive visualizations for representative algorithms across all three problem types.

**Stage 3:** Complete the algorithm-specific visualizations for all 20 existing algorithms.

**Stage 4:** Implement training process demonstrations, experiment playground, and parameter controls.

**Stage 5:** Implement contextual explanations and evaluation visualizations.

**Stage 6:** Prepare the AI tutor integration interface.

**Stage 7:** Testing, performance optimization, and integration verification.

At the end of each stage, test the implementation before proceeding.

---

## 14. Final Acceptance Criteria

The implementation is complete only when:

- A beginner can upload their own CSV dataset.
- They can select a target column and an algorithm.
- They can understand the algorithm through its own interactive visualization.
- They can modify parameters and observe changes.
- They can understand how the algorithm learns and makes predictions.
- They can observe the impact of noise, outliers, and data changes where relevant.
- They can inspect actual model performance.
- All 20 existing algorithms have appropriate educational experiences.
- The existing Professional AutoML workflow remains functional.

**Most important product principle:**

Do not build another dashboard that simply displays model metrics.

Build an environment where users can SEE how Machine Learning works, INTERACT with its underlying mechanisms, EXPERIMENT with different configurations, and UNDERSTAND why a model behaves the way it does.

The final product should make Machine Learning understandable through experimentation rather than memorization.

Before finishing, provide an implementation report containing:

1. Existing architecture discovered.
2. Files created and modified.
3. Features implemented.
4. Algorithms covered.
5. Visualizations implemented.
6. Tests executed and their results.
7. Known limitations.
8. Remaining work.

Do not report a feature as complete unless it has actually been implemented and tested.