import numpy as np


class PCA(object):
    """
    PCA dimensionality reduction object.
    Feel free to add more functions to this class if you need.
    But make sure that __init__, find_principal_components, and reduce_dimension work correctly.
    """

    def __init__(self, *args, **kwargs):
        """
        You don't need to initialize the task kind for PCA.
        Call set_arguments function of this class.
        """
        self.set_arguments(*args, **kwargs)
        # the mean of the training data (will be computed from the training data and saved to this variable)
        self.mean = None
        # the principal components (will be computed from the training data and saved to this variable)
        self.W = None

    def set_arguments(self, *args, **kwargs):
        """
        args and kwargs are super easy to use! See dummy_methods.py
        The PCA class should have a variable defining the number of dimensions (d).
        You can either pass this as an arg or a kwarg.
        """
        # check if 'd' is passed as kwarg
        if "d" in kwargs:
            self.d = kwargs["d"]

        # check if args is a list with size bigger than 0
        elif len(args) > 0:
            self.d = args[0]

        else:
            self.d = 10

    def find_principal_components(self, training_data):
        """
        Finds the principal components of the training data. Returns the explained variance in percentage.
        IMPORTANT:
        This function should save the mean of the training data and the principal components as
        self.mean and self.W, respectively.

        Arguments:
            training_data (np.array): training data of shape (N,D)
        Returns:
            exvar (float): explained variance
        """

        # compute the mean for each feature
        self.mean = training_data.mean(axis=0)

        # center the data
        X_tilde = training_data - self.mean

        # create the covariance matrix
        C = X_tilde.T @ X_tilde

        # compute the eigenvectors and eigenvalues
        eigvals, eigvecs = np.linalg.eigh(C)

        # sort and select the d greatest eigenvectors and eigenvalues
        self.W = eigvecs[:, ::-1][:, : self.d]
        eg = eigvals[::-1][: self.d]

        # compute the explained variance
        exvar = 100 * eg.sum() / eigvals.sum()

        return exvar

    def reduce_dimension(self, data):
        """
        Reduce the dimensions of the data, using the previously computed
        self.mean and self.W.

        Arguments:
            data (np.array): data of shape (N,D)
        Returns:
            data_reduced (float): reduced data of shape (N,d)
        """

        # center the data
        X_tilde = data - self.mean

        # reduce the data using W
        data_reduced = X_tilde @ self.W

        return data_reduced
