# Electricity Consumption Forecasting

## Project Overview

This project focuses on forecasting daily electricity consumption using deep learning models implemented with PyTorch. Historical electricity consumption data is used to predict the next day's consumption based on the previous seven days.

The project compares three deep learning architectures and investigates whether incorporating weather and temporal features can improve forecasting performance.

## Objectives

- Develop deep learning models for time series forecasting.
- Compare the performance of RNN, LSTM, and Transformer models.
- Investigate the impact of weather and temporal features on prediction accuracy.
- Evaluate model performance using multiple regression metrics.

## Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook

## Dataset

**Source:** [Electricity Consumption Based on Weather Data – Kaggle](https://www.kaggle.com/datasets/sudhirsingh27/electricity-consumption-based-on-weather-data)

The preprocessed dataset contains 1,418 daily observations, including electricity consumption, weather conditions, and temporal information.

### Features

| Feature | Description |
|---------|-------------|
| daily_consumption | Daily electricity consumption |
| AWND | Average daily wind speed |
| PRCP | Daily precipitation |
| TMAX | Maximum daily temperature |
| TMIN | Minimum daily temperature |
| year | Year |
| month | Month |
| date | Day of the month |
| weekday | Day of the week |
| isweekend | Weekend indicator |
| season | Season category |

### Feature Sets

Two feature sets were evaluated in this project.

- **Electricity Only:** Historical electricity consumption.
- **Electricity + Weather + Time:** Historical electricity consumption combined with weather conditions and temporal features.

## Data Preprocessing

### 1. Sliding Window

A sliding window approach was applied to transform time series data into supervised learning sequences.

- Window size: 7 days
- Forecast horizon: 1 day
- Total sequences: 1,411

Each input sequence contains observations from the previous seven days to predict electricity consumption on the following day.

### 2. Data Splitting

The dataset was split chronologically to preserve temporal relationships and prevent future data from leaking into the training set.

| Dataset | Ratio | Samples |
|---------|-------|---------|
| Training | 80% | 1,128 |
| Validation | 10% | 141 |
| Testing | 10% | 142 |

### 3. Feature Scaling

StandardScaler was applied to both input features and target values.

The scalers were fitted exclusively on the training set and subsequently applied to the validation and test sets to prevent data leakage.

## Model Architectures

### 1. Recurrent Neural Network (RNN)

A recurrent neural network that captures sequential relationships in historical electricity consumption data.

### 2. Long Short-Term Memory (LSTM)

An extension of RNN that uses memory cells and gating mechanisms to capture longer-term dependencies in sequential data.

### 3. Transformer

An attention-based architecture that uses self-attention and positional encoding to capture relationships between different time steps.

## Model Training

The models were implemented and trained using PyTorch.

| Hyperparameter | Value |
|----------------|-------|
| Window Size | 7 |
| Batch Size | 32 |
| Learning Rate | 0.001 |
| Maximum Epochs | 30 |
| Optimizer | Adam |
| Loss Function | Mean Squared Error |
| Early Stopping Patience | 5 |
| Random Seed | 17 |

Early stopping was implemented to reduce overfitting. The model weights with the lowest validation loss were restored before evaluation.

## Evaluation Metrics

Three regression metrics were used to evaluate model performance.

- **MSE (Mean Squared Error):** Measures the average squared prediction error.
- **RMSE (Root Mean Squared Error):** Measures prediction error in the original target scale.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between predicted and actual values.

Predictions were inverse-transformed before evaluation.

Lower values indicate better model performance.

## Results

### 1. Model Performance Comparison

All three models were evaluated using historical electricity consumption as the only input feature.

| Model | MSE | RMSE | MAE |
|-------|----:|-----:|----:|
| **RNN** | **141,962.27** | **376.78** | **277.00** |
| LSTM | 231,235.53 | 480.87 | 383.51 |
| Transformer | 149,107.78 | 386.14 | 301.64 |

The RNN achieved the lowest prediction errors across all three evaluation metrics, followed by the Transformer and LSTM.

### 2. Feature Set Comparison

The RNN was further evaluated using additional weather and temporal features to investigate their impact on forecasting performance.

| Feature Set | MSE | RMSE | MAE |
|-------------|----:|-----:|----:|
| **Electricity Only** | **141,962.27** | **376.78** | **277.00** |
| Electricity + Weather + Time | 149,722.88 | 386.94 | 284.37 |

Adding weather and temporal features increased RMSE by approximately 2.70% in this experiment.

## Key Findings

- RNN achieved the best forecasting performance among the three evaluated models.
- Transformer achieved competitive results with an RMSE of 386.14.
- LSTM produced the highest prediction errors under the selected training configuration.
- Additional weather and temporal features did not improve RNN forecasting accuracy in this experiment.
- A more complex model architecture does not necessarily guarantee better forecasting performance.

These findings are based on a single chronological split and training configuration. Further experiments are required to assess their generalizability.

## Project Structure

```text
Electricity-Consumption-Forecasting/
├── electricity_consumption_forecasting.ipynb
├── requirements.txt
└── README.md
```

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the Dataset

Download the original dataset from the Kaggle link provided above.

The notebook requires a preprocessed dataset named:

```text
problem3_dataset.csv
```

Prepare the required features listed in the Dataset section, arrange observations in chronological order, and place the CSV file in the same directory as the notebook.

The original preprocessed dataset and preprocessing script are not included in this repository. Exact reproduction of the reported results requires the original prepared dataset.

### 3. Run the Notebook

Open the following notebook using Jupyter Notebook, VS Code, or Google Colab.

```text
electricity_consumption_forecasting.ipynb
```

Run all cells sequentially to train and evaluate the models.

The notebook includes saved training curves, validation loss comparisons, and model evaluation results.

## Future Improvements

- Perform hyperparameter tuning.
- Experiment with different sliding window sizes.
- Explore additional feature engineering techniques.
- Evaluate models using time series cross-validation.
- Compare deep learning models against traditional forecasting baselines.
- Visualize predicted and actual electricity consumption over time.

## Conclusion

This project demonstrates the application of deep learning techniques to electricity consumption forecasting, covering time series preprocessing, feature engineering, model development, training, and performance evaluation.

The RNN achieved the best performance with an RMSE of 376.78 and an MAE of 277.00. The results highlight the importance of evaluating model complexity and feature selection through empirical experiments.
