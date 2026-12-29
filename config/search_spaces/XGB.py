"""Archived search space only. Used by search_cv.py."""
from hyperopt import hp
space = {
    'n_estimators': hp.randint('n_estimators', 10, 2001),

    'max_depth': hp.randint('max_depth', 1, 201),

    'learning_rate': hp.uniform('learning_rate', 0.001, 1.0),

    'min_child_weight': hp.randint('min_child_weight', 1, 21),

    'gamma': hp.uniform('gamma', 0, 1.0),

    'reg_alpha': hp.uniform('reg_alpha', 0, 10.0),
    'reg_lambda': hp.uniform('reg_lambda', 0, 10.0),
    'subsample': hp.uniform('subsample', 0.5, 1.0),

    'colsample_bytree': hp.uniform('colsample_bytree', 0.5, 1.0),

    'colsample_bylevel': hp.uniform('colsample_bylevel', 0.5, 1.0),
}
