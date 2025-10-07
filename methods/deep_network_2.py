import torch
import torch.nn as nn
import torch.nn.functional as F
from metrics import accuracy_fn, macrof1_fn


class SimpleNetwork(nn.Module):
    """
    A baseline network which does classification!
    Baseline model consists of two layers
            Args:
                    input_size (int): number of features/variables
                    num_classes (int): number of classes to predict
                    hidden_size (int): number of hidden layers
            Returns:
                    output_class (torch.tensor): shape (N, C) (logits)
    """

    def __init__(self, input_size, num_classes, hidden_size=32):

        super(SimpleNetwork, self).__init__()

        # double layer NN
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, num_classes)

        # activation function relu
        self.relu = nn.ReLU()

        # dropout layer with probability 0.25
        self.dropout = nn.Dropout(p=0.25)  # maybe reduce the probability

    # forward pass
    def forward(self, x):
        """
        Takes as input the data x and outputs the
        classification outputs.
        Args:
                x (torch.tensor): shape (N, D)
        Returns:
                output_class (torch.tensor): shape (N, C) (logits)
        """
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)

        output_class = self.linear2(x)
        return output_class


class Trainer(object):

    """
    Trainer class for the deep network.
    """

    def __init__(
        self, model, lr, epochs, beta=100, classification_criterion=None, optimizer=None
    ):
        self.lr = lr
        self.epochs = epochs
        self.model = model
        self.beta = beta

        # baseline classification criteria if not given as input
        if classification_criterion is None:
            self.classification_criterion = nn.CrossEntropyLoss()
        else:
            self.classification_criterion = classification_criterion

        # baseline optimizer if not given as input
        if optimizer is None:
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr)
        else:
            self.optimizer = optimizer

    def train_all(self, dataloader_train, dataloader_val):
        """
        Method to iterate over the epochs. In each epoch, it should call the functions
        "train_one_epoch" (using dataloader_train) and "eval" (using dataloader_val).
        """
        # loop over epochs
        for ep in range(self.epochs):
            self.train_one_epoch(dataloader_train)
            self.eval(dataloader_val)
            self.eval(dataloader_train)

        # reduce learning rate every 50 epochs
        if (ep + 1) % 50 == 0:
            print("Reduce Learning rate")
            for g in self.optimizer.param_groups:
                g["lr"] = g["lr"] * 0.8

    def train_one_epoch(self, dataloader):
        """
        Method to train for ONE epoch.
        Should loop over the batches in the dataloader. (Recall the exercise session!)
        Don't forget to set your model to training mode!
        i.e. self.model.train()
        """
        # sets model to train mode
        self.model.train()

        # loop over batches
        for batch_idx, (data, _, labels) in enumerate(dataloader):

            # removing previous epoch gradients
            self.optimizer.zero_grad()
            self.model.zero_grad()

            # forward propagation
            predictions = self.model(data)

            # compute loss
            loss = self.classification_criterion(predictions, labels)

            # backward propagation
            loss.backward()

            # update weights
            self.optimizer.step()

    def eval(self, dataloader):
        """
        Method to evaluate model using the validation dataset OR the test dataset.
        Don't forget to set your model to eval mode!
        i.e. self.model.eval()

        Returns:
                Note: N is the amount of validation/test data.
                We return one torch tensor which we will use to save our results (for the competition!)
                results_class (torch.tensor): classification results of shape (N,)
        """

        # sets model to eval mode
        self.model.eval()

        # initialize predictions and true labels list
        results_class = []
        with torch.no_grad():
            for data, _, labels in dataloader:

                # make predictions
                preds = torch.sigmoid(self.model(data))
                class_preds = torch.max(preds.data, 1)[1]

                # appending predictions to results list
                results_class.extend(class_preds.tolist())

        # transforms results class to a tensor
        results_class = torch.tensor(results_class)

        # return predictions
        return results_class
