# Machine Learning for Academic Performance Prediction

An academic machine learning project examining how student characteristics contribute to exam-score prediction. Linear models, random forests, and multilayer perceptrons (MLPs) are compared across three feature groups and three prediction tasks.

**Focus:** feature-set comparisons, preprocessing pipelines, model selection, and evaluation.

**Stack:** Python · pandas · scikit-learn · Matplotlib · seaborn

## Results

The full-feature MLP achieves the strongest saved results among the compared models:

| Task | Held-out result |
| --- | ---: |
| Exam-score regression | R² = **0.7230** |
| Four-class classification | Accuracy = **0.8669** |
| Binary classification | Accuracy = **0.9425** |

Academic-performance-related features predict more effectively than the indirect/contextual group alone; combining all 19 predictors improves results. These are saved notebook outputs from one dataset and split, not external validation or causal findings.

![Project results summary](https://github.com/user-attachments/assets/d113b37d-ef9b-4d4c-91af-539218efbfa1)

*Original project summary; the notebook contains the precise metrics above.*

## Explore the project

- [Notebook](<Final_ML_project%20(1).ipynb>) — experiments and saved outputs.
- [Report](REPORT.pdf) — methodology and discussion.
- [Dataset](StudentPerformanceFactors.csv) — 6,607 rows, 19 predictors, and exam scores.

## Run locally

```sh
python -m pip install jupyterlab pandas numpy scikit-learn matplotlib seaborn imbalanced-learn
jupyter lab
```

Open the notebook and apply the data-path and missing-import corrections in the details below. Dependencies are unpinned. The models have not been validated for admissions or student assessment.

<details>
<summary><strong>Feature sets, methodology, complete results, setup corrections, and references</strong></summary>

## Research objectives

- Compare indirect student characteristics with features more directly related to academic performance.
- Measure the predictive contribution of combining these feature groups.
- Compare linear, ensemble, and neural models across three target formulations.

## Data and repository structure

| File | Purpose |
| --- | --- |
| [Final_ML_project (1).ipynb](<Final_ML_project%20(1).ipynb>) | Exploration, preprocessing pipelines, model selection, saved metrics, and plots. |
| [StudentPerformanceFactors.csv](StudentPerformanceFactors.csv) | 6,607 rows and 20 columns: 19 predictors and the `Exam_Score` target. |
| [REPORT.pdf](REPORT.pdf) | Methodology, result tables, discussion, and references. |

The predictors comprise **13 categorical and 6 numerical variables**. The report attributes the data to the [Student Performance Factors dataset on Kaggle](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors).

| Feature set | Predictors |
| --- | --- |
| Academic-performance-related (5) | `Teacher_Quality`, `Tutoring_Sessions`, `Hours_Studied`, `Attendance`, `Previous_Scores` |
| Indirect/contextual (14) | `Parental_Involvement`, `Access_to_Resources`, `Extracurricular_Activities`, `Motivation_Level`, `Internet_Access`, `Family_Income`, `School_Type`, `Peer_Influence`, `Learning_Disabilities`, `Parental_Education_Level`, `Distance_from_Home`, `Gender`, `Sleep_Hours`, `Physical_Activity` |
| Full (19) | Both groups combined |

The indirect group includes behavioral and contextual variables as well as socioeconomic variables; it is not a socioeconomic-only experiment. Feature selection is manual grouping. Missing values occur in `Teacher_Quality` (78), `Parental_Education_Level` (90), and `Distance_from_Home` (67).

## Methodology

```mermaid
flowchart LR
    A[Student dataset] --> B[Define target and select feature group]
    B --> C[80/20 train-test split]
    C --> D[Pipeline: imputation, encoding, scaling]
    D --> E[Model training and hyperparameter search]
    E --> F[Cross-validation and held-out evaluation]
    F --> G[Performance comparison]
```

### Preprocessing and evaluation

Categorical features use most-frequent imputation and `OrdinalEncoder`, with unseen categories mapped to -1. Numerical features use mean imputation and `StandardScaler`. A `ColumnTransformer` and scikit-learn `Pipeline` fit preprocessing inside each training fold.

All tasks use an 80/20 split (`random_state=42`): **5,285 training rows and 1,322 test rows**. Classification splits are stratified; regression is not. Tuned models use 10 configurations in `RandomizedSearchCV` with five-fold CV, scored by negative MSE for regression and accuracy for classification. Linear regression is untuned. The selected configuration is also evaluated with shuffled 20-fold `KFold` on training data, then refitted for held-out testing. This additional CV is not nested model selection; its classification folds are not stratified.

| Task | Target | Models | Metrics |
| --- | --- | --- | --- |
| Regression | Original `Exam_Score` | Linear regression, random forest regressor, MLP regressor | R², MSE, MAE |
| Four-class classification | `pd.qcut(Exam_Score, q=4)` labels 0–3 | Logistic regression, random forest classifier, MLP classifier | Accuracy, weighted precision/recall/F1, average one-vs-rest specificity, confusion matrix |
| Binary classification | 0 below the dataset mean; 1 at or above it | Same classifiers | Accuracy, positive-class precision/recall/F1, average one-vs-rest specificity, confusion matrix |

Repeated scores make the four quantile groups unequal: 2,131 / 1,468 / 1,383 / 1,625 rows. Binary counts are 3,599 / 3,008. Label thresholds are computed before splitting, using the full dataset.

### Neural network configurations

The search considers hidden layers `(50,)`, `(100,)`, `(50, 50)`, and `(100, 50)`, ReLU/tanh activations, and L2 regularization. Saved full-feature selections are:

| Model | Selected configuration |
| --- | --- |
| MLP regressor | 100-unit ReLU hidden layer, Adam, `alpha=0.01`, `learning_rate_init=0.01`, `max_iter=1000` |
| Four-class MLP | Two 50-unit ReLU hidden layers, Adam, `alpha=0.0001`, constant learning rate, `max_iter=500` |
| Binary MLP | 100-unit ReLU hidden layer, Adam, `alpha=0.01`, adaptive learning-rate setting, `max_iter=300` |

These come from the notebook. The report's Table 5 repeats a different configuration for the multiclass MLP; the saved notebook selection above is the implementation evidence.

## Experimental results

Values below are transcribed from saved notebook outputs, not a new execution. Higher R² and accuracy are better; R² is not classification accuracy.

| Task / metric | Model | Indirect (14) | Academic (5) | Full (19) |
| --- | --- | ---: | ---: | ---: |
| Regression R² | Linear regression | 0.0311 | 0.6433 | 0.6888 |
| Regression R² | Random forest | 0.0581 | 0.6092 | 0.6686 |
| Regression R² | MLP | 0.0353 | 0.6438 | **0.7230** |
| Four-class accuracy | Logistic regression | 0.3714 | 0.6551 | 0.7269 |
| Four-class accuracy | Random forest | 0.3812 | 0.6384 | 0.7209 |
| Four-class accuracy | MLP | 0.3918 | 0.6573 | **0.8669** |
| Binary accuracy | Logistic regression | 0.6029 | 0.8646 | 0.8949 |
| Binary accuracy | Random forest | 0.6142 | 0.8502 | 0.8949 |
| Binary accuracy | MLP | 0.6104 | 0.8616 | **0.9425** |

The full-feature MLP also records regression **MSE = 3.9148**, **MAE = 0.7784**, multiclass **weighted F1 = 0.8671**, and binary **F1 = 0.9374**. Full-feature performance exceeds either subset for all compared models. MLPs lead on the full set but do not consistently lead on narrower sets. These are predictive associations, not evidence of causal effects.

![Original project results comparison](https://github.com/user-attachments/assets/d113b37d-ef9b-4d4c-91af-539218efbfa1)

*Original results visualization retained from the previous README. The notebook supplies precise values; the report presents rounded tables.*

## Installation and execution

No pinned dependency file is provided. Notebook imports require pandas, NumPy, scikit-learn, Matplotlib, seaborn, and imbalanced-learn. SMOTE and ADASYN are imported but not applied in the saved experiment code. Saved warning paths indicate Python 3.11; exact package versions are unrecorded.

```sh
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead:
# .\.venv\Scripts\Activate.ps1
python -m pip install jupyterlab pandas numpy scikit-learn matplotlib seaborn imbalanced-learn
jupyter lab
```

Open `Final_ML_project (1).ipynb`. For classic Notebook, install `notebook` and run `jupyter notebook`. Before rerunning, address these existing issues in a working copy:

1. Replace `/content/StudentPerformanceFactors.csv` with the local CSV path, or provide that path in Colab.
2. Run these missing imports in a setup cell before the regression trials:

   ```python
   from sklearn.impute import SimpleImputer
   from sklearn.ensemble import RandomForestRegressor
   from sklearn.neural_network import MLPRegressor
   from sklearn.linear_model import LogisticRegression
   from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
   ```

3. Execute cells in order. Classification sections redefine the target, split variables, and `model_trials` function. Searches and 20-fold evaluations can take substantial time.

Some saved MLP runs emit convergence warnings. A clean-kernel run requires the import and path corrections above; unpinned packages may also change results. No new training or validation is implied.

## Limitations

- Dataset provenance, collection population, and the meaning of the exam are insufficiently documented for generalization. The CSV and notebook contain 6,607 rows; the report abstract's 3,607 is inconsistent.
- Results use one held-out split, without external, institutional, temporal, or repeated-seed validation. Hyperparameter selection precedes the additional CV, so its averages are not independent estimates of the complete selection procedure.
- Full-dataset quantile/mean thresholds introduce test-distribution information into label construction. Future evaluation should define thresholds on training data or use predefined educational criteria.
- Ordinal encoding imposes numerical relationships on nominal categories. Sensitive variables and proxies may encode bias; no subgroup fairness or privacy audit is included. Real student records require appropriate consent, access control, and data minimization.
- Predictive accuracy does not establish causality or justify interventions. This is an illustrative academic project, not a validated admissions or student assessment system.

## References and license

References retained from the report:

- Hsu, S. D., & Schombert, J. (2010). *Data mining the university: College GPA predictions from SAT scores.* [DOI: 10.2139/ssrn.1589792](https://doi.org/10.2139/ssrn.1589792).
- Rodríguez-Hernández, C. F., Cascallar, E., & Kyndt, E. (2020). *Socio-economic status and academic performance in higher education: A systematic review.* Educational Research Review, 29, 100305. [DOI: 10.1016/j.edurev.2019.100305](https://doi.org/10.1016/j.edurev.2019.100305).
- *Student Performance Factors*, Kaggle (2024), [dataset source](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors).

No repository license file is present. Public access alone does not establish reuse or redistribution permission; verify applicable code and dataset terms before reuse.

</details>
