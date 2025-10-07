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
    top = np.exp(data.dot(w))
    bottom = np.sum(np.exp(data.dot(w)), axis=1)
    bottom = bottom[:, np.newaxis]
    return top / bottom


def gradient_logistic_multi(data, labels, w):
    """ Gradient function for multi class logistic regression.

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


def accuracy_fn(labels_gt, labels_pred):
    """ Computes accuracy

    Args:
        labels_gt: ndarray
            GT labels of shape (N, ).
        labels_pred: ndarray
            Predicted labels of shape (N, ).

    Returns:
        float 
            Accuracy, in range [0, 1].
    """
    return len(labels_gt[labels_gt == labels_pred]) / len(labels_gt)
