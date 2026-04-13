# Car Price Prediction

This project is a Machine Learning model that predicts the selling price of used cars based on various features.

## Dataset
The dataset used for this project is provided in the `car data.csv` file. It contains the following columns:
- **Car_Name**: The name of the car.
- **Year**: The year the car was purchased.
- **Selling_Price**: The price the car is being sold for (Target Variable).
- **Present_Price**: The current ex-showroom price of the car.
- **Driven_kms**: The total distance the car has been driven in kilometers.
- **Fuel_Type**: The type of fuel the car uses (Petrol/Diesel/CNG).
- **Selling_type**: Identifies if the seller is a Dealer or Individual.
- **Transmission**: The transmission type of the car (Manual/Automatic).
- **Owner**: The number of previous owners.

## Model Overview
The core of this project uses a **Linear Regression** algorithm from `scikit-learn` to identify the relationship between the car's features and its selling price. Categorical variables are converted into numerical formats using `LabelEncoder`.

## Project Structure
- `carprice_prediction.ipynb`: A Jupyter Notebook containing the step-by-step code for data exploration, preprocessing, model training, and evaluation.
- `car data.csv`: The dataset file required to train the model.

## Prerequisites
To run this project, make sure you have Python installed along with the following libraries:
- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`
- `scikit-learn`

You can install these dependencies using pip:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Use
1. Clone or download this project to your local machine.
2. Ensure that the `car data.csv` file is located in the same directory as the notebook.
3. Open `carprice_prediction.ipynb` using Jupyter Notebook, JupyterLab, or VS Code.
4. Run the cells sequentially to observe data loading, preprocessing, model fitting, and performance metrics evaluations (like MAE, MSE, and R2 Score).
