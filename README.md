# KNN Imputer: Filling Missing Values Using Similar Rows

A hands-on Jupyter notebook that shows how to fill missing values with scikit-learn's **`KNNImputer`**, and compares it with simple **mean imputation** on the Titanic dataset.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

---

## Overview

Mean and median imputation give every missing value the same number. **KNN imputation** is smarter: for each row with a missing value, it finds the `k` most similar rows (the nearest neighbours, based on the other columns) and fills the gap with their values. A passenger with a missing `Age` is filled using passengers with a similar `Pclass` and `Fare`.

## Dataset

Titanic `train.csv`, using four columns:

| Column | Description | Missing |
| ------ | ----------- | ------- |
| `Age` | Age in years | 19.87% |
| `Pclass` | Ticket class (1, 2, 3) | 0% |
| `Fare` | Ticket fare | 0% |
| `Survived` | Target: 1 = survived, 0 = did not survive | 0% |

## What the Notebook Covers

1. **Loading the data** and checking the percentage of missing values.
2. **Train/test split:** 80/20 with `random_state=2`.
3. **KNN imputation:** `KNNImputer(n_neighbors=3, weights='distance')`, so closer neighbours count more. It is fitted on the training set and applied to the test set.
4. **Model:** Logistic Regression trained on the imputed data.
5. **Comparison:** the same model with `SimpleImputer` (mean).

## Results

| Imputation method | Test accuracy |
| ----------------- | ------------- |
| Mean (`SimpleImputer`) | 0.693 |
| **KNN (`KNNImputer`, k=3, distance weights)** | **0.715** |

KNN imputation gave about 2 points higher accuracy. The test set has 179 passengers, so this is a difference of about 4 predictions, which is a promising sign and not proof. Repeating the comparison with cross-validation would make it more reliable.

## Key Takeaways

- `KNNImputer` uses the **relationships between columns**, so it usually keeps the data more realistic than a single mean value.
- It works on **numeric data** and is **distance-based**, so features should be on a similar scale. Otherwise a large-valued column like `Fare` dominates the distance. Scale first (for example with `StandardScaler`).
- It is **slower** than simple imputation on large datasets, because it compares every row with the others.
- Choosing `k` matters: a small `k` is noisy, and a large `k` behaves more like mean imputation.
- Fit on the training set only, then use `transform` on the test set.

## Tech Stack

- Python
- NumPy
- Pandas
- scikit-learn

## Getting Started

```bash
git clone https://github.com/RahulBhavsar7982/<your-repo-name>.git
cd <your-repo-name>
pip install numpy pandas scikit-learn jupyter
jupyter notebook KNN-Imputer.ipynb
```

Download `train.csv` from the [Kaggle Titanic competition](https://www.kaggle.com/c/titanic/data) and place it next to the notebook.

## Example

```python
from sklearn.impute import KNNImputer

knn = KNNImputer(n_neighbors=3, weights='distance')
X_train_t = knn.fit_transform(X_train)
X_test_t = knn.transform(X_test)
```

## Author

**Rahul Bhavsar**
B.Sc. Computer Science student | Aspiring Data Scientist
GitHub: [@RahulBhavsar7982](https://github.com/RahulBhavsar7982)

## Next Steps

- Scale the features before KNN imputation and compare the results
- Tune `n_neighbors` with `GridSearchCV` inside a `Pipeline`
- Compare with iterative imputation (`IterativeImputer`)
