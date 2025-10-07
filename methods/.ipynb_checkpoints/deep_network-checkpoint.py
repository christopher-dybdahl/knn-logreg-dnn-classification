import torch
import torch.nn as nn
import torch.nn.functional as F
from metrics import accuracy_fn, macrof1_fn

# added
from tqdm import tqdm
import numpy as np

## MS2!!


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
		
		# double layer NN. Expand later
		self.linear1 = nn.Linear(input_size, hidden_size)
		self.linear2 = nn.Linear(hidden_size, num_classes)
		
	def forward(self, x):
		"""
		Takes as input the data x and outputs the 
		classification outputs.
		Args: 
			x (torch.tensor): shape (N, D)
		Returns:
			output_class (torch.tensor): shape (N, C) (logits)
		"""
		output_class = torch.sigmoid(self.linear1(x))
		output_class = self.linear2(output_class)
		return output_class
		
		
class Trainer(object):

	"""
		Trainer class for the deep network.
	"""

	def __init__(self, model, lr, epochs, beta=100, classification_criterion=None, optimizer=None):
		self.lr = lr
		self.epochs = epochs
		self.model= model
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
		
		# initializing list of f1 scores and accuracies
		self.f1_scores_val = []
		self.accuracies_val = []
		
		self.f1_scores_train = []
		self.accuracies_train = []
		

	def train_all(self, dataloader_train, dataloader_val):
		"""
		Method to iterate over the epochs. In each epoch, it should call the functions
		"train_one_epoch" (using dataloader_train) and "eval" (using dataloader_val).
		"""
		for ep in range(self.epochs):
			self.train_one_epoch(dataloader_train)
			self.eval(dataloader_val, train=False)
			self.eval(dataloader_train, train=True)

		if (ep+1) % 50 == 0:
			print("Reduce Learning rate")
			for g in self.optimizer.param_groups:
				g["lr"] = g["lr"]*0.8


	def train_one_epoch(self, dataloader):
		"""
		Method to train for ONE epoch.
		Should loop over the batches in the dataloader. (Recall the exercise session!)
		Don't forget to set your model to training mode!
		i.e. self.model.train()
		"""
		# sets model to training mode
		self.model.train()
				
		# tqdm allows us to print progress bar to output
		loop = tqdm(dataloader)
	
		# training loop
		# regression target is not used
		for batch_idx, (data, regression_target, labels) in enumerate(loop):
			
			# removing previous epoch gradients
			self.optimizer.zero_grad()
			self.model.zero_grad()

			# forward propagation
			predictions = self.model(data)
			
			loss = self.classification_criterion(predictions, labels)
			# to track loss, maybe later (add more metrics for plots etc)
			# loss_list.append(loss.item())
			
			# backward propagation
			loss.backward()
			
			# optimize
			self.optimizer.step()

			# update tqdm loop
			loop.set_postfix(loss=loss.item())
		

	def eval(self, dataloader, train=False):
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
		labels_list = []
		with torch.no_grad():
			for data, regression_target, labels in dataloader:	
				
				# making prediction
				preds = torch.sigmoid(self.model(data))
				class_preds = torch.max(preds.data,1)[1]
				
				# adds predictions and labels to list
				results_class.extend(class_preds.tolist())
				labels_list.extend(labels.tolist())
				
		# saves accuracies and f1 scores to train or validation metrics
		if train:
			self.accuracies_train.append(accuracy_fn(np.array(results_class), np.array(labels_list)))
			self.f1_scores_train.append(macrof1_fn(results_class, labels_list))
		else:
			self.accuracies_val.append(accuracy_fn(np.array(results_class), np.array(labels_list)))
			self.f1_scores_val.append(macrof1_fn(results_class, labels_list))
				
		# transforms results class to a tensor		
		results_class = torch.tensor(results_class)
		
		# return predictions
		return results_class