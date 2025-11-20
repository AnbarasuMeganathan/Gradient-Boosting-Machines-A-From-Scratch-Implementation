
# GBM From Scratch (Modular Version)

This repository contains a clean, modular, NumPy-only implementation of a Gradient Boosting Machine (GBM) from scratch.

## 📁 Project Structure

```
gbm_project_modular/
│── src/
│   ├── stump.py          # Decision stump regression base learner
│   ├── gbm.py            # Core GBM algorithm
│   ├── grid_search.py    # Manual hyperparameter search
│
│── main.py               # Example experiment runner
│── README.md             # Documentation
│── requirements.txt
```

## 🚀 Features

- Pure NumPy implementation
- Decision stump weak learners
- Learning rate (shrinkage)
- L2-regularized leaf outputs
- Manual grid search
- Modular code layout
- Fully commented and extensible

## 📦 Installation

```
pip install -r requirements.txt
```

## ▶️ Running

```
python main.py
```

## 🙌 Notes

You can extend this with:
- Deeper custom trees
- Classification loss
- Early stopping
- K-fold grid search
