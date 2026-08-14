# Artificial Intelligence & Machine Learning – Task 5

## Ensemble Learning, Model Optimization & Real-World ML Pipeline

### Project Overview

This project focuses on ensemble learning, model optimization, model comparison, feature importance, and building an end-to-end machine learning pipeline for house price prediction.

The project uses the California Housing dataset and implements multiple ensemble learning techniques using Python and Scikit-learn.

## Objectives

* Understand ensemble learning
* Implement Random Forest Regression
* Implement Gradient Boosting Regression
* Perform K-Fold Cross-Validation
* Perform hyperparameter tuning using GridSearchCV
* Compare different machine learning models
* Analyze feature importance
* Build an end-to-end machine learning pipeline
* Save and reload the trained model

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* Joblib
* Jupyter Notebook

## Dataset

The project uses the California Housing dataset provided through Scikit-learn.

The dataset contains:

* 20,640 samples
* 8 input features

## Models Implemented

### 1. Random Forest Regressor

Random Forest combines multiple decision trees to improve predictive performance and reduce overfitting.

### 2. Gradient Boosting Regressor

Gradient Boosting builds models sequentially, with each stage attempting to improve the errors made by previous stages.

### 3. Tuned Random Forest

GridSearchCV is used to search for better Random Forest hyperparameters using cross-validation.

## Evaluation Metrics

The models are evaluated using:

* RMSE (Root Mean Squared Error)
* R² Score

Lower RMSE indicates better performance, while a higher R² Score indicates better model performance.

## Results

Initial model results:

| Model               |                         RMSE |                     R² Score |
| ------------------- | ---------------------------: | ---------------------------: |
| Random Forest       |                       0.5057 |                       0.8049 |
| Gradient Boosting   |                       0.5422 |                       0.7756 |
| Tuned Random Forest |           0.5040508927949187 |           0.8061160242747909 |

The Random Forest model initially produced the best performance among the two ensemble models tested.

## Machine Learning Pipeline

The project also demonstrates an end-to-end pipeline:

```text
Input Data
    ↓
Preprocessing
    ↓
Random Forest Model
    ↓
Prediction
    ↓
Model Evaluation
```

## Model Saving

The trained Random Forest model is saved using Joblib:

```text
best_random_forest_model.pkl
```

The saved model can also be loaded and used to generate predictions.

## Project Files

```text
Task_5/
│
├── task5_ensemble_learning.ipynb
├── best_random_forest_model.pkl
└── README.md
```

## Conclusion

This project demonstrates how ensemble learning and hyperparameter optimization can be used to improve machine learning model performance. Random Forest and Gradient Boosting were implemented and evaluated, followed by cross-validation, hyperparameter tuning, feature importance analysis, and development of an end-to-end machine learning pipeline.
