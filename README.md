# Drawing vs. Photo Classification — CNN Experiment

## Overview

This project is a small experimental lab for exploring how Convolutional Neural Networks (CNNs) work in PyTorch.

The goal of this project is **not to build a production-ready or highly accurate image classifier**. Instead, I use a simple binary classification problem — distinguishing drawings from photographs — as a practical environment for experimenting with neural network architecture, training, and hyperparameters.
I was using my own drawings and photo references. 
The project was created primarily to understand what happens inside a CNN rather than to optimize for the best possible classification result.

## What I Experimented With

Throughout the project, I experimented with different combinations of:

- Number of convolutional output channels
- Convolution kernel sizes
- Learning rates
- Max pooling configurations
- Different CNN depths and layer combinations
- ReLU activation
- Fully connected (`Linear`) layers
- Training for different numbers of epochs

I also implemented a simple manual grid search to compare different combinations of hyperparameters.

## Model Architecture

The experiments started with a very simple network:

Conv2D → ReLU → Flatten → Linear

The loss (BCE for this model is 0.40 

I then added a MaxPool layer to see how it will differ from just convolution. 

Conv2D → ReLU → MaxPool → Flatten → Linear
It got a little worse pretty much same 0.45

Then I used transfer learning using ResNet by deleting the last layer and replacing it with Linear and updating the weights for the last layer based on my train data.
The loss of transfer learning and ResNet 0.34
## Training

The models are trained manually using a standard PyTorch training loop:

1. Forward pass
2. Loss calculation
3. Gradient reset with `optimizer.zero_grad()`
4. Backpropagation with `loss.backward()`
5. Weight update with `optimizer.step()`

For binary classification, I use `BCEWithLogitsLoss`.

The model outputs raw logits during training. A sigmoid function is applied afterward when probabilities are needed for interpretation.

## Dataset Split

The dataset is divided into three parts:

- **Training set** — used to update the neural network weights
- **Development / validation set** — used to compare architectures and hyperparameters
- **Test set** — used only for the final evaluation of the selected model

Because the dataset is relatively small, validation and test results can vary significantly depending on the particular split.

## Hyperparameter Experiments

Instead of using an automated framework such as `GridSearchCV`, I implemented the parameter search manually using `itertools.product`.

For each parameter combination, a new neural network is created and trained from scratch.

The validation loss is then used to compare the models and select the best-performing configuration.

## Important Note

This is intentionally a **learning-oriented laboratory project, not a result-oriented machine learning project**.

The dataset is small, the architectures are intentionally simple, and achieving high classification accuracy is not the primary objective.

The purpose is to experiment, change parameters, inspect predictions, understand tensor shapes, observe loss behavior, and develop a practical understanding of:

- Convolution
- Feature maps
- Activation functions
- Pooling
- Fully connected layers
- Logits and sigmoid
- Loss functions
- Gradient descent
- Backpropagation
- Optimizers
- Train / validation / test separation
- Hyperparameter tuning

In other words, this repository documents the process of learning how CNN training works by building and modifying the components directly in PyTorch.
