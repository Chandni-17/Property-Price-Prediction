# Property Price Prediction using Linear Regression

An academic machine-learning project that compares simple and multiple linear regression models for predicting California median house values.

## Project Overview

The notebook explores the California Housing dataset, prepares its numeric and categorical features, and evaluates two `LinearRegression` models. The simple model uses median income alone; the multiple model uses the remaining dataset features.

## Student Details

| Detail | Information |
| --- | --- |
| Student | Chandni Dewangan |
| Branch | AIML |
| Semester | 5th |
| Section | A |

## Training Details

| Detail | Information |
| --- | --- |
| Training platform | Internshala Trainings |
| Programme | Certificate Program in Machine Learning with AI |
| Duration | 8 weeks |
| Training period | 6 May to 30 June 2026 |

## Problem Statement

Estimate a California housing district's median house value from the information available in the dataset, and compare a one-feature linear regression model with a model using multiple features.

## Project Objectives

- Inspect and summarize the housing dataset.
- Explore feature distributions and relationships.
- Prepare numeric and categorical data for linear regression.
- Train simple and multiple linear regression models.
- Compare regression performance with MAE, RMSE, and R².

## Dataset Description

The notebook identifies the data as the California Housing dataset. Its recorded shape is **20,640 rows by 10 columns**. The target is `median_house_value`; the predictors include location, housing, household, population, income, and `ocean_proximity` fields.

The notebook's recorded target-value summary is a mean of **206,855.82**, a median of **179,700**, a minimum of **14,999**, and a maximum of **500,001**. These are dataset values, not model predictions.

The existing CSV in this project folder is named `Data_file - data_file.csv`. **The notebook currently reads `Data_file.csv`**, so the filenames do not match. The notebook and CSV have intentionally not been modified for this documentation-only task; align the filename or notebook path before running it.

## Technologies Used

- Python
- Jupyter Notebook
- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn

## Project Folder Structure

```text
Property_Price_Prediction/
├── Property_Price_Prediction.ipynb
├── Data_file - data_file.csv
├── Data Information.pdf
├── Property_Price_Prediction.pdf
├── README.md
├── requirements.txt
└── .gitignore
```

## Project Methodology

1. Import the data analysis, visualization, and machine-learning libraries.
2. Load the CSV and inspect its shape, columns, data types, missing values, and summary statistics.
3. Explore feature and target distributions and numeric correlations.
4. Impute the missing bedroom values and encode the categorical ocean-proximity feature.
5. Split the data into training and testing sets.
6. Train simple and multiple linear regression models and compare their test-set metrics.

## Data Preprocessing

The notebook reports **207 missing values** in `total_bedrooms`. It fills these values with that column's median, recorded as **435**. The categorical `ocean_proximity` column is converted to indicator columns using `pandas.get_dummies` with `drop_first=True`. The multiple-regression feature matrix contains 12 columns after encoding.

The notebook uses an 80/20 train-test split with `random_state=42`, resulting in 16,512 training rows and 4,128 testing rows. No scaling step is shown in the notebook.

## Exploratory Data Analysis

The notebook checks dataset dimensions, data types, missing values, and descriptive statistics. It also visualizes numeric feature distributions, the median house value distribution, ocean-proximity category counts, and a correlation heatmap for numeric columns.

## Simple Linear Regression

The simple model uses `median_income` as its sole predictor of `median_house_value`. It is trained and evaluated using the notebook's 80/20 split. The notebook also plots actual test values and the fitted relationship.

## Multiple Linear Regression

The multiple model uses the dataset's remaining predictors, including the encoded ocean-proximity indicators, to predict `median_house_value`. The notebook includes an actual-versus-predicted plot and a coefficient chart.

## Model Performance Comparison

The values below are copied from the notebook's recorded test-set outputs. MAE and RMSE are in the target's value units; R² is a regression metric and is **not classification accuracy**.

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Simple Linear Regression | 62,990.87 | 84,209.01 | 0.4589 |
| Multiple Linear Regression | 50,670.74 | 70,060.52 | 0.6254 |

In these recorded results, the multiple linear regression model has lower MAE and RMSE and a higher R² than the simple model.

## Installation Instructions

1. Install Python and a terminal appropriate for your operating system.
2. Open a terminal in the project folder.
3. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   On Windows:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

   On macOS or Linux:

   ```bash
   source .venv/bin/activate
   ```

4. Install the project dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

## How to Run the Project

First resolve the CSV filename mismatch described in [Dataset Description](#dataset-description). Then, from the project folder with the virtual environment activated, start Jupyter:

```bash
jupyter notebook
```

Open `Property_Price_Prediction.ipynb` in the browser and run its cells from top to bottom. Running the notebook trains the models; the metrics in this README are the notebook's existing recorded results.

## Conclusion

The project demonstrates how a one-feature baseline and a multiple-feature linear regression model can be compared on the same housing dataset. The notebook's recorded test results favor the multiple-feature model on the reported metrics.

## Limitations

- The notebook's CSV path does not match the CSV filename currently in the project folder; the path must be aligned before execution.
- The notebook uses linear regression, which may not capture complex or nonlinear housing-price relationships.
- The California Housing dataset has a capped maximum target value of 500,001 in the recorded summary.
- The reported results are from the notebook's saved outputs and have not been independently reproduced as part of this README update.

## Future Scope

- Resolve the dataset path and rerun the notebook to verify the recorded results.
- Evaluate additional regression approaches and compare them using the same held-out data.
- Investigate feature transformations and residual patterns while keeping evaluation on unseen data.

## Repository

[Chandni-17/Property-Price-Prediction](https://github.com/Chandni-17/Property-Price-Prediction)
