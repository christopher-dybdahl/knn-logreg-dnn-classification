import numpy as np
import sys


class LinearRegression(object):
    """
    Linear regressor object.
    Note: This class will implement BOTH linear regression and ridge regression.
    Recall that linear regression is just ridge regression with lambda=0.
    Feel free to add more functions to this class if you need.
    But make sure that __init__, set_arguments, fit and predict work correctly.
    """

    def __init__(self, *args, **kwargs):
        """
        Initializing the task_kind to 'regression'
        and call set_arguments function of this class.
        """
        self.task_kind = "regression"
        self.set_arguments(*args, **kwargs)

    def set_arguments(self, *args, **kwargs):
        """
        args and kwargs are super easy to use! See dummy_methods.py
        In case of ridge regression, you need to define lambda regularizer(lmda).

        You can either pass these as args or kwargs.
        """

        # first checks if "lambda" was passed as a kwarg.
        if "lambda_" in kwargs:
            self.lambda_ = kwargs["lambda_"]
            
        # if not, then check if args is a list with size bigger than 0.
        elif len(args) > 0:
            self.lambda_ = args[0]
            
        # if there were no args or kwargs passed, we set the lambda to 0 (linear regression).
        else:
            self.lambda_ = 0

    def fit(self, training_data, training_labels):
        """
        Trains the model, returns predicted labels for training data.
        Arguments:
            training_data (np.array): training data of shape (N,D)
            training_labels (np.array): regression target of shape (N,regression_target_size)
        Returns:
            pred_regression_targets (np.array):predicted target of shape (N,regression_target_size)
        """

        aI = (
            2
            * training_data.shape[0]
            * self.lambda_
            * np.identity(training_data.shape[1])
        )
        a = training_data.T.dot(training_data) + aI
        b = training_data.T.dot(training_labels)
        w = np.linalg.solve(a, b)
        self.weights = w
        
        # computing the predicted targets
        pred_regression_targets = training_data.dot(w)

        return pred_regression_targets

    def predict(self, test_data):
        """
        Runs prediction on the test data.

        Arguments:
            test_data (np.array): test data of shape (N,D)
        Returns:
            pred_regression_targets (np.array): predicted targets of shape (N,regression_target_size)
        """
        
        # computing the predicted targets
        pred_regression_targets = test_data.dot(self.weights)
        
        return pred_regression_targets
