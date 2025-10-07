# CS-233 - PROJECT 2 - haMLet

## Description

This project is the second of two in the EPFL course CS-233 Introduction to machine learning. It builds upon the skills and knowledge developed in the first project, where we implemented `ridge regression` and `logistic regression`, by requiring the implementation of three additional machine learning models: `PCA`, `KNN`, and a `deep network`. These models will be applied to the `CMU movie summary corpus` dataset. The implementation of these models can be found in the `methods/` folder.

**Implemented in Project 1:**

- `linear_regression.py`: linear (ridge) regression. When `lambda_` is set to zero, the method becomes linear regression. Takes `lambda_` as argument.

- `logistic_regression.py`: logistic regression using gradient descent. Takes `lr` (learning rate) and `max_iters` (maximum number of iterations) as arguments.

- `cross_validation.py`: cross validation using k-fold. The defult is 4-fold.

- `dummy_methods.py`: example file provided by the course staff for the project.

**Implemented in Project 2:**
- `deep_network.py`: a simple deep network consisting of two layers. It takes the following parameters as input:

    - `input_size`: the number of features in the input data
    - `num_classes`: the number of classes in the classification task
    - `hidden_size`: the number of units in the hidden layer

- `deep_network2.py`: similar to deep_network.py, but with additional features such as dropout and the ability to specify different loss functions and optimizers. It takes the same parameters as deep_network.py.

- `deep_network3.py`: a simple 3-layer feed-forward network with dropout. It takes the same parameters as deep_network.py.

- `knn.py`: an implementation of the K-nearest neighbors algorithm for classification. It takes the following parameters as input:

    - `k`: the number of nearest neighbors to consider
    - `training_data`: the training data used to fit the model
    - `mean_train`: the mean of the training data
    - `std_train`: the standard deviation of the training data
    - `training_labels`: the labels for the training data
    - `task_kind`: the type of task (e.g. binary or multiclass classification)

- `pca.py`: an implementation of Principal Component Analysis. It takes the following parameter as input:

    - `d`: the number of dimensions to reduce the data to."

A complete description of the dataset can be found at: \
http://www.cs.cmu.edu/~ark/personas/

## Installing and running the code
To run the project, you have to download the data files from the courses webpage on [moodle](https://moodle.epfl.ch/), as the files are too large to be pushed to GitHub. The files can be found by the following path: \
CS-233(a) > Project > Milestone 1 data - Movie Summaries

Afterwards, you have to put the files in the `/Movie_data` folder of the project.

## Overview of folder structure

```
.
├── Movie_data
│   ├── movie_test1_data.npy
│   ├── movie_test1_labels.npy
│   ├── movie_test2_data.npy
│   ├── movie_test2_labels.npy
│   ├── movie_val_data.npy
│   ├── movie_val_labels.npy
│   ├── movie_train_data.npy
│   └── movie_train_labels.npy
├── README.md
├── __init__.py
├── data.py
├── helpers.py
├── img
│   ├── logistic_lr.png
│   └── ridge_regression_lambda.png
├── main.py
├── methods
│   ├── __init__.py
│   ├── cross_validation.py
│   ├── deep_network.py
│   ├── dummy_methods.py
│   ├── knn.py
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   └── pca.py
├── metrics.py
├── DN1.ipynb
├── DN2.ipynb
├── DN3.ipynb
├── exploratory_analysis.ipynb
├── KNN.ipynb
├── report.pdf
├── runtime_analysis.ipynb
├── test
│   ├── test_ms1.py
│   └── test_ms2.py
└── utils.py
```


## Overview of files
**Folders:** \
The folder `img/` contains the plots generated from running the machine learning models.

The folder `methods/` contains the implimentations of the machine learning models.

The folder `Movie_data/` contains the data to which the methods are utilized on.

The folder `test/` contains test files provided by the staff of the course.

**Files:** \
`__init__.py` file required to make Python treat directories containing the file as packages.

`data.py` file for loading data provided by the course staff for the project.

`helpers.py` helper methods implemented by the team.

`metrics.py` contains methods to evaluate the performance of the models.

`utils.py` helper methods provided by the course staff for the project.

**Notebooks:** \
The notebook `runtime_analysis.ipynb` contains the runtime analysis of our models.

The notebook `KNN.ipynb` is used to plot our choice of k in k-nearest neighbors.

The notebook `DN1.ipynb` notebook intends to test the first deep network. 

The notebook `DN2.ipynb` notebook intends to test the second deep network. 

The notebook `DN3.ipynb` notebook intends to test the third deep network. 

**Main deliverables:** \
The script `main.py` generates the results for the machine learning models.

The file `report.pdf` contains our report documenting the project.



## Authors

Christopher L. Dybdahl - christopher.dybdahl@epfl.ch\
Olav A. Seim - olav.seim@epfl.ch\
Torkel M. Westby - torkel.westby@epfl.ch


[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
