"""Archived search space only. Used by search_cv.py."""
from hyperopt import hp
space = {
    'p': hp.randint('p', 1, 2),
    'n_neighbors': hp.randint('n_neighbors', 1, 11),
    'leaf_size': hp.randint('leaf_size', 10, 50),
}
