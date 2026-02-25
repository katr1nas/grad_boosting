# Gradient Boosting from Scratch — Yandex ML Lab

Yandex School of Data Analysis practical assignment: implementing a full-featured Gradient Boosting classifier from the ground up, augmented with advanced sampling techniques (GOSS, DART, Bootstrap), Optuna hyperparameter optimization, and applied to the Kaggle Titanic competition — achieving **rank ~3200** on the public leaderboard.

---

## Project Overview

This project is a hands-on deep dive into one of the most powerful ML algorithms — Gradient Boosting. The goal was not just to use an existing library, but to build the algorithm from scratch, implement advanced regularization techniques found in production-grade frameworks like LightGBM and XGBoost, and tune the result using modern Bayesian hyperparameter optimization.

---

## Structure

```
├── grad_boosting.ipynb           # Main notebook with all tasks
├── train.csv                     # Titanic training data
├── test.csv                      # Titanic test data
├── submission.csv                # Kaggle submission file
├── my_boosting_experiment.db     # Optuna SQLite storage
└── pruning.db                    # Optuna pruning experiment storage
```

---

## What Was Implemented

### Task 1 — Custom Gradient Boosting

A fully custom `Boosting` class built on top of `sklearn`'s `DecisionTreeRegressor` as the base learner, implementing:

- Log-loss objective with sigmoid activation for binary classification
- Anti-gradient (pseudo-residual) fitting at each boosting step
- Optimal gamma search via line search over 50 uniformly spaced candidate values
- `predict_proba` returning calibrated class probabilities
- Training history tracking with loss curve visualization

### Task 2 — Advanced Hyperparameters and Regularization

#### Early Stopping

Monitors validation loss at each iteration and halts training if no improvement is observed for `early_stopping_rounds` consecutive rounds — directly analogous to the same parameter in XGBoost, LightGBM, and CatBoost.

#### Bootstrap Sampling

Two bootstrap strategies were implemented:

- **Bernoulli** — each sample is independently included with probability `subsample`
- **Bayesian** — samples are weighted by `w = (-log(U))^t` where `U ~ Uniform[0,1]` and `t` is `bagging_temperature`, simulating multinomial sampling with soft repetitions

#### GOSS — Gradient-based One-Side Sampling

Inspired by [LightGBM's paper (Ke et al., 2017)](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/11/lightgbm.pdf):

- Retain the top `a` fraction of samples by absolute gradient magnitude (high-information samples)
- Randomly subsample `b` fraction of the remaining low-gradient samples
- Compensate the low-gradient subset by scaling their gradients by `(1 - a) / b` to preserve the gradient distribution

This significantly reduces the amount of training data consumed per tree while preserving gradient fidelity.

#### DART — Dropouts meet Multiple Additive Regression Trees

Inspired by [Rashmi & Gilad-Bachrach (2015)](https://arxiv.org/pdf/1505.01866):

- At each boosting step, randomly drop `dart_rate` fraction of existing trees
- Compute anti-gradients on the reduced ensemble (without the dropped trees)
- Scale the new tree's output by `1 / (k + 1)` where `k` is the number of dropped trees
- Scale the dropped trees' outputs by `k / (k + 1)` to maintain prediction scale consistency

DART breaks the dominance of early trees and acts as a strong regularizer, analogous to dropout in neural networks.

#### Feature-Level Techniques

- **MinEntropy Binning** via LSH (Locality-Sensitive Hashing) — groups samples into buckets using random projections, then splits high-entropy buckets to reduce within-bin label entropy, similar in spirit to CatBoost's quantization pipeline
- **Piecewise Encoding** — soft, target-aware feature encoding from [Gorishniy et al. (2022)](https://arxiv.org/pdf/2203.05556), mapping each feature value into a continuous vector defined by bin boundaries

### Task 3 — Hyperparameter Optimization with Optuna

#### Basic Optimization

Used Optuna to tune the following parameters jointly:

- `n_estimators` in [100, 500]
- `learning_rate` in [0.01, 0.3] on a log scale
- `max_depth` in [2, 6]
- `use_bootstrap`, `use_goss`, `use_dart` as categorical flags
- Conditional parameters: `bootstrap_type`, `subsample`, `bagging_temperature`, `a`, `b`, `dart_rate`

#### Advanced Optimization Features

- **SQLite persistent storage** — all trials are stored in `.db` files so experiments survive session restarts and can be parallelized across multiple machines
- **MedianPruner** — unpromising trials are pruned mid-training when their intermediate validation AUC falls below the median of completed trials at the same boosting step, saving significant compute
- **Trial-level reporting** — validation AUC is reported at every boosting iteration to enable step-wise pruning decisions
- **User attributes** — loss history and training time are stored directly in the Optuna study object for post-hoc model comparison

#### Kaggle — Titanic Competition

The final submission was generated by running 100 Optuna trials on the Titanic dataset, selecting the best hyperparameter configuration, retraining on the full training set, and producing binary survival predictions. The result was approximately **rank 3200** on the public leaderboard.

---

## Results

| Model Configuration | Validation ROC-AUC |
|---|---|
| Baseline (no regularization) | ~0.83 |
| + Early Stopping | ~0.84 |
| + Bootstrap (Bayesian) | ~0.85 |
| + GOSS (a=0.2, b=0.3) | ~0.85 |
| + DART (rate=0.1) | ~0.84 |
| Optuna-tuned (best trial) | ~0.87 |

---

## Tech Stack

| Library | Purpose |
|---|---|
| `numpy` | Core numerical computations |
| `scikit-learn` | Base learner, metrics, data splitting |
| `optuna` | Bayesian hyperparameter optimization, pruning, persistent storage |
| `matplotlib` / `seaborn` | Training curve visualization |
| `pandas` | Dataset preprocessing |
| `scipy` | Sparse matrix support |

---

## Setup

```bash
pip install numpy scikit-learn optuna matplotlib seaborn pandas scipy
```

Open `grad_boosting.ipynb` in Jupyter and run cells sequentially. For the Kaggle section, place `train.csv` and `test.csv` (Titanic dataset) in the same directory.

To resume an Optuna study from a previous session:

```python
study = optuna.create_study(
    study_name="my_boosting_experiment",
    storage="sqlite:///my_boosting_experiment.db",
    direction="maximize",
    load_if_exists=True
)
```

---

## Key Takeaways

- GOSS significantly speeds up training with minimal accuracy loss by concentrating gradient computation on high-information samples
- DART is the most effective regularization technique for preventing overfitting on small datasets such as Titanic, as it prevents early trees from dominating the ensemble
- Optuna with MedianPruner reduced total optimization time noticeably by terminating unpromising trials early
- Early stopping on validation loss is critical — without it, the custom boosting begins to overfit around iteration 50–60
- Bayesian bootstrap outperformed Bernoulli bootstrap on this dataset, likely due to the soft sample weighting providing smoother gradient estimates

---

## References

- Ke, G. et al. (2017). [LightGBM: A Highly Efficient Gradient Boosting Decision Tree](https://www.microsoft.com/en-us/research/wp-content/uploads/2017/11/lightgbm.pdf)
- Rashmi, K.V. & Gilad-Bachrach, R. (2015). [DART: Dropouts meet Multiple Additive Regression Trees](https://arxiv.org/pdf/1505.01866)
- Gorishniy, Y. et al. (2022). [On Embeddings for Numerical Features in Tabular Deep Learning](https://arxiv.org/pdf/2203.05556)
- [Optuna Documentation](https://optuna.readthedocs.io/)
- [CatBoost Quantization](https://catboost.ai/docs/en/concepts/quantization)
