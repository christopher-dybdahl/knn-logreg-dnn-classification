# -*- coding: utf-8 -*-

import numpy as np

# helpers for logistic regression


def f_softmax(data, w):
    """
    Softmax function.

    Args:
        data: ndarray
            Input data of shape (N, D)
        w: ndarray
            Weights of shape (D, C) where C is # of classes.

    Returns:
        ndarray
            Probabilites of shape (N, C), where each value is in range [0, 1] and each row sums to 1.
    """
    scores = data.dot(w)

    # shifted so the highest value is 0
    scores -= np.max(scores)

    return np.exp(scores) / np.sum(np.exp(scores))


def gradient_logistic_multi(data, labels, w):
    """
    Gradient function for multi class logistic regression.

    Args:
        data: ndarray
            Input data of shape (N, D)
        labels: ndarray
            Labels of shape  (N, C)  (in one-hot representation)
        w: ndarray
            Weights of shape (D, C).

    Returns:
        np.array
            Gradients of shape (D, C).
    """
    return data.T.dot((f_softmax(data, w) - labels))
