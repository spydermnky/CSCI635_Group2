# CSCI635 Final Project: Image Classification
Repository for Group 2 of CSCI 635: Intro to Machine Learning

Peter Khomchenko

Walter Mihalenko

Timothy Ockrin

## Overview
Image classification is a rapidly expanding problem space in machine learning, with many applications to real-world problems.
The scope of this project is to develop, refine, and test several methods of performing image classification on a dataset of images of cats and dogs. These methods include a CNN model and a HOG/SVM model, as well as a pre-trained CNN model.

The dataset can be found at https://www.kaggle.com/datasets/bhavikjikadara/dog-and-cat-classification-dataset/data

## How to Run

### Confirm packages from requirements.txt

### 01_data_exploration.ipynb

This code filters out small, oddly sized, or incorrect format files and splits the data into training, validation, and test sets. Run all cells in this notebook.

### 02_transfer_learning_mobilenetv2.ipynb

This code fine-tunes and tests the pre-trained CNN model on our dataset. Run all cells in this notebook to view this model implementation and results.

### PureConvolution.ipynb

This code creates, trains, and tests our from-scratch CNN model. Run all cells in this notebook to view this model implementation and results.

### hog_model.py

This code creates, trains, and tests our Histogram of Oriented Gradients into Support Vector Machine model. To confirm that this code will run successfully, take note of the save variable. The first time running this code, ensure that it is set to True to create the HOG file. On future runs, this variable can be set to False to read this file and save the time taken to perform the feature extraction. The forest variable signifies whether the defunct Random Forest model should be created and trained, which is left in our code for the purpose of exploring our previous work but is not a part of our final 3 models for this project.

### data_separation.py

This code creates subfolders in the data/ folder for each of training, validation, and test pet images.
