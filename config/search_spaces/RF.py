"""Archived search space only. Used by search_cv.py."""
from hyperopt import hp
space = {
    'n_estimators': hp.randint('n_estimators', 10, 1001),
    'max_depth': hp.randint('max_depth', 1, 51),
    'min_samples_split': hp.randint('min_samples_split', 2, 11),
    'min_samples_leaf': hp.randint('min_samples_leaf', 1, 11),
}
