# Diabetes Prediction with Traditional Machine Learning

This project predicts whether a person has been diagnosed with diabetes, using classical
supervised learning models. It uses the data from the Kaggle **Playground Series, Season 5,
Episode 12** (`playground-series-s5e12`).

## What problem does it solve?

Given a person's health and lifestyle information (age, BMI, blood pressure, cholesterol,
physical activity, diet and so on), the model estimates the **probability that they have
diabetes**.

* **Type of problem:** binary classification (0 = no diabetes, 1 = diabetes)
* **Target column:** `diagnosed_diabetes`
* **Evaluation metric:** ROC-AUC (1.0 is perfect; 0.5 is no better than guessing)

## Files

| File | Purpose |
|---|---|
| `diabetes_prediction.ipynb` | The complete, executed notebook (code, charts and results) |
| `submission.csv` | Predicted probabilities for the test set, in the competition format |
| `train.csv` | 700,000 labelled rows used to train the models |
| `test.csv` | 300,000 unlabelled rows to be predicted |
| `sample_submission.csv` | Example of the required submission format |

## The data in brief

* 700,000 training rows and 300,000 test rows, with **no missing values**
* 24 input features, in three groups:
  * **Body and clinical measures:** age, BMI, waist-to-hip ratio, blood pressure, heart rate, cholesterol (total, HDL, LDL), triglycerides
  * **Lifestyle:** alcohol consumption, physical activity, diet score, sleep hours, screen time, smoking status
  * **Background and history:** gender, ethnicity, education, income, employment, family history of diabetes, hypertension history, cardiovascular history
* About 62% of people in the training data have diabetes, so the classes are moderately imbalanced.

## How the notebook works

1. **Load the data.** Files are read from the local folder, or downloaded from GitHub if they are not present.
2. **Explore the data.** Charts show the target balance, how each numerical feature relates to diabetes, and diabetes rates across categories.
3. **Prepare the features.**
   * Three new features are created: `pulse_pressure`, `chol_hdl_ratio` and `non_hdl`.
   * Ordered categories (education, income) are converted to ordered numbers.
   * Unordered categories (gender, ethnicity, smoking, employment) are one-hot encoded.
   * Numerical columns are standardised.
4. **Train three models.**
   * **Logistic Regression:** a simple linear baseline.
   * **Random Forest:** many decision trees whose votes are averaged.
   * **Gradient Boosting:** trees built in sequence, each correcting the errors of the last.
5. **Compare the models** on a held-out validation set (20% of the training data) using ROC-AUC, accuracy and F1 score, with ROC curves and a confusion matrix.
6. **Explain the result.** Permutation importance shows which features influence the best model most.
7. **Predict the test set.** The best model is retrained on all training data and writes `submission.csv`.

## Results

Validation scores on the 20% hold-out set (140,000 rows):

| Model | ROC-AUC |
|---|---|
| Gradient Boosting | **0.724** |
| Random Forest | 0.700 |
| Logistic Regression | 0.695 |

Gradient Boosting performed best and was used for the final predictions. Its accuracy on the
validation set was about 68%. The notebook contains the full table, charts and feature
importance ranking.

## How to run it

**1. Install the requirements**

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```

**2. Place the data**

Put `train.csv`, `test.csv` and `sample_submission.csv` in the same folder as the notebook.
(If they are missing, the notebook downloads them automatically from the GitHub repository.)

**3. Open and run**

```bash
jupyter notebook diabetes_prediction.ipynb
```

Choose **Kernel → Restart & Run All**. A new `submission.csv` is written at the end.

### Running faster

The full run trains on 700,000 rows and may take several minutes. For a quick trial, set
this near the top of the notebook:

```python
SAMPLE_SIZE = 100_000
```

Set it back to `None` for the full dataset.

## Settings you can change

| Setting | Location | Meaning |
|---|---|---|
| `SAMPLE_SIZE` | Setup cell | Number of training rows to use (`None` = all) |
| `DATA_DIR` | Setup cell | Folder containing the CSV files |
| `RANDOM_STATE` | Setup cell | Seed that makes results repeatable |
| Model parameters | Model training cell | Tree depth, number of trees, learning rate |

## Ideas for improvement

* Tune hyperparameters with cross-validation (for example `RandomizedSearchCV`).
* Create further features, such as BMI-by-age groups or interaction terms.
* Average the predictions of several models (ensembling).
* Try XGBoost or LightGBM, which are also traditional tree-based methods and often score slightly higher.

## Tools used

Python, pandas, NumPy, scikit-learn, Matplotlib and Seaborn.

## Data source

Kaggle Playground Series, Season 5, Episode 12. The data are synthetic and were generated
from a deep learning model trained on a real diabetes dataset. They are intended for
learning and practice, not for clinical use.
