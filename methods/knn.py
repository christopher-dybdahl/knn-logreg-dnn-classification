import numpy as np
from utils import normalize_fn
import matplotlib


class KNN(object):
    """
    kNN classifier object.
    Feel free to add more functions to this class if you need.
    But make sure that __init__, set_arguments, fit and predict work correctly.
    """

    def __init__(self, *args, **kwargs):
        """
        Initializing the task_kind to 'classification'
        and call set_arguments function of this class.
        """
        self.k = None
        self.training_data = None
        self.mean_train = None
        self.std_train = None
        self.training_labels = None
        self.task_kind = "classification"
        self.set_arguments(*args, **kwargs)

    def set_arguments(self, *args, **kwargs):
        """
        Setting the arguments.
        """
        # Check if 'k' is passed as kwarg
        if "k" in kwargs:
            self.k = kwargs["k"]

        elif len(args) > 0:
            self.k = args[0]

        else:
            self.k = 6

        # 'k' cannot be 0
        if self.k == 0:
            self.k = 1

    def fit(self, training_data, training_labels):
        """
        Trains the model, returns predicted labels for training data.
        Hint: Since KNN does not really have parameters to train, you can try saving the training_data
        and training_labels as part of the class. This way, when you call the "predict" function
        with the test_data, you will have already stored the training_data and training_labels
        in the object.

        Arguments:
            training_data (np.array): training data of shape (N,D)
            training_labels (np.array): labels of shape (N,)
        Returns:
            pred_labels (np.array): labels of shape (N,)
        """

        # Normalize training_data and save in class
        self.mean_train = training_data.mean(axis=0, keepdims=True)
        self.std_train = training_data.std(axis=0, keepdims=True)
        self.training_data = normalize_fn(
            training_data, self.mean_train, self.std_train
        )

        # Save training_labels in class
        self.training_labels = training_labels

        return self.training_labels

    def predict(self, test_data):
        """
        Runs prediction on the test data.

        Arguments:
            test_data (np.array): test data of shape (N,D)
        Returns:
            test_labels (np.array): labels of shape (N,)
        """

        # Normalize test_data
        normalized_test = normalize_fn(test_data, self.mean_train, self.std_train)

        return np.apply_along_axis(self.predict_sample, 1, normalized_test)

    def predict_sample(self, test_sample):
        # Compute Euclidean distances between test_sample and all training data
        distances = np.sqrt(np.sum((self.training_data - test_sample) ** 2, axis=1))

        # Find k nearest neighbors
        nn_indices = np.argsort(distances)[: self.k]

        # Find labels of k nearest neighbors
        neighbor_labels = np.take(self.training_labels, nn_indices)

        # Predict label of sample
        labels_count = np.bincount(neighbor_labels)
        # If labels appear same number of times, choose label whose samples have the smallest avg distance to test
        if (
            np.size(labels_count) > 1
            and np.sort(labels_count)[-1] == np.sort(labels_count)[-2]
        ):
            label_dist_averages = {}
            for label in set(neighbor_labels):
                label_dist_averages[label] = np.average(
                    np.take(distances, nn_indices[neighbor_labels == label])
                )
            best_label = min(label_dist_averages, key=label_dist_averages.get)
        else:
            best_label = np.argmax(labels_count)

        return best_label
