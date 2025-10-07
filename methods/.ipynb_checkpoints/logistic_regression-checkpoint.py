# -*- coding: utf-8 -*-

import numpy as np
import sys

sys.path.append("..")
from utils import label_to_onehot, onehot_to_label
from metrics import accuracy_fn 
from helpers import *


class LogisticRegression(object):
    """
    LogisticRegression classifier object.
    """

    def __init__(self, *args, **kwargs):
        """
        Initialize the task_kind and call set_arguments function of this class.
        """
        self.task_kind = "classification"
        self.set_arguments(*args, **kwargs)

    def set_arguments(self, *args, **kwargs):
        """
        Setting the arguments.
        """
        # check if 'lr' is passed as kwarg
        if "lr" in kwargs:
            self.lr = kwargs["lr"]

        # check if args is a list with size bigger than 0
        elif len(args) > 0:
            self.lr = args[0]

        else:
            self.lr = 1e-5

        # check if 'max_iters' is passed as kwarg
        if "max_iters" in kwargs:
            self.max_iters = kwargs["max_iters"]

        elif len(args) > 1:
            self.max_iters = args[1]

        else:
            self.max_iters = 1000


    def fit(self, training_data, training_labels):
        """
        Trains the model, returns predicted labels for training data.
        Arguments:
            training_data (np.array): training data of shape (N,D)
            training_labels (np.array): regression target of shape (N, )
        Returns:
            pred_labels (np.array): target of shape (N, )
        """
        
        # computing the onehot representation of the training labels
        training_onehot = label_to_onehot(training_labels)
        
        # initiating the weights randomly
        w = np.random.normal(0, 0.1, [training_data.shape[1], np.max(training_labels)+1])

        for it in range(self.max_iters):

            # computing the gradient
            gradient = gradient_logistic_multi(training_data, training_onehot, w)

            # updatig w
            lr = self.lr
            w -= self.lr * gradient

            # predicting
            scores = f_softmax(training_data, w)
            pred_labels = onehot_to_label(scores)
            
            
            # checking if we have reached optimum
            if accuracy_fn(training_labels, pred_labels) == 1:
                break

        # setting the trained weights
        self.w = w

        return pred_labels

    def predict(self, test_data):
        """
        Runs prediction on the test data.

        Arguments:
            test_data (np.array): Test data of shape (N,D)
        Returns:
            test_labels (np.array): Labels of shape (N,)
        """

        # predicting
        scores = f_softmax(test_data, self.w)
        pred_labels = onehot_to_label(scores)

        return pred_labels
