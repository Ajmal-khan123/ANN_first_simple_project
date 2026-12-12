# ANN_first_simple_project

# Red Wine Quality Prediction using Artificial Neural Networks (TensorFlow/Keras)

A deep learning regression project built with TensorFlow and Keras to predict the quality score of red wine based on its physicochemical properties.

## 📌 Project Overview
This project implements a feedforward Artificial Neural Network (ANN) trained on the Red Wine Quality dataset (`winequality-red.csv`, 1,599 samples and 11 input features). The workflow covers data loading, train-validation splitting, Min-Max feature scaling, neural network architecture design, model training, and loss visualization.

## 🛠️ Tech Stack
* **Python 3**
* **TensorFlow / Keras** (Model building & training)
* **Pandas** (Data loading & manipulation)
* **NumPy** (Numerical operations)
* **Matplotlib** (Training & validation loss visualization)

## 📊 Dataset Features
The model uses 11 physicochemical attributes as input features to predict the target `quality` score:
* Fixed acidity, Volatile acidity, Citric acid
* Residual sugar, Chlorides
* Free sulfur dioxide, Total sulfur dioxide
* Density, pH, Sulphates, Alcohol

## ⚙️ Workflow & Architecture
1. **Train-Validation Split:** 75% training set (1,199 samples) and 25% validation set (400 samples).
2. **Feature Scaling:** Applied Min-Max normalization using training set statistics to scale values between 0 and 1.
3. **Model Architecture (`tf.keras.Sequential`):**
   * **Hidden Layer 1:** Dense layer with 64 units and ReLU activation
   * **Hidden Layer 2:** Dense layer with 64 units and ReLU activation
   * **Output Layer:** Dense layer with 1 unit (regression output)
   * **Total Trainable Parameters:** 4,993
4. **Compilation & Training:** Compiled with the `Adam` optimizer and Mean Absolute Error (`mae`) loss function, trained for 10 epochs with a batch size of 256.

## 🚀 Getting Started

### Prerequisites
Install the required dependencies:
```bash
pip install numpy pandas tensorflow matplotlib
```

### Running the Notebook
1. Clone this repository and ensure `winequality-red.csv` is in the root directory.
2. Open `ANN_using_TF_p4xAmR.ipynb` in Jupyter Notebook or JupyterLab.
3. Run all cells sequentially to train the model and view the loss curves.

## 💡 Future Improvements
* Scale only the input features (`X`) while keeping the target (`y`) unscaled—or inverse-transform predictions—so predicted values align directly with the original wine quality scale.
* Experiment with additional epochs, learning rate tuning, and dropout layers to minimize validation MAE.
