# Deep Learning for Credit Card Fraud Detection

This repository contains a deep learning project focused on building and evaluating an Artificial Neural Network (ANN) to detect fraudulent credit card transactions. The primary goal is to create a robust classifier that can accurately identify fraudulent activities in a highly imbalanced dataset.

## Project Overview

Credit card fraud is a significant challenge in the financial industry. This project leverages deep learning techniques to address this issue by training a neural network on a real-world dataset of credit card transactions. The analysis includes comprehensive data preprocessing, model architecture design, and a comparative study of two different implementation approaches in Keras: the Sequential API and the Functional API.

## Methodology

### Data Preprocessing
The dataset used is highly imbalanced, with fraudulent transactions representing a very small minority. To prepare the data for modeling, the following steps were taken:
* **Data Splitting**: The data was divided into training, validation, and testing sets.
* **Feature Scaling**: All numerical features were standardized using `StandardScaler` to ensure that the model is not biased by the scale of input values.
* **Handling Imbalance**: The class imbalance was addressed during the model training phase by assigning higher weights to the minority class (fraudulent transactions).

### Model Architecture & Training
Two distinct Artificial Neural Network (ANN) models were constructed and compared:

1.  **Sequential Model**: A straightforward, linear stack of layers, including dense layers with ReLU activation, dropout for regularization, and a final Sigmoid activation layer for binary classification.
2.  **Functional Model**: A more flexible architecture built using the Keras Functional API, allowing for more complex model designs. This model also incorporated dense layers, ReLU activation, dropout, and a Sigmoid output.

Both models were compiled with the Adam optimizer and binary cross-entropy loss function. They were trained over several epochs with early stopping to prevent overfitting and save the best-performing weights.

## Results & Conclusion

The performance of both models was evaluated using standard classification metrics, including accuracy, precision, recall, and the F1-score, with a particular focus on performance for the minority (fraud) class.

The final comparison revealed that while both models achieved high overall accuracy, the **Functional API model demonstrated a slightly superior F1-score (0.80 vs. 0.77)** for the fraud class on the test set. This indicates a better balance between precision (minimizing false positives) and recall (catching actual fraud). Therefore, the Functional model is recommended as the slightly more effective solution for this specific fraud detection task.

## Technologies & Libraries

* **Language**: Python
* **Core Libraries**: TensorFlow, Keras, Scikit-learn, Pandas, NumPy
* **Data Visualization**: Matplotlib, Seaborn
* **Environment**: Jupyter Notebook
