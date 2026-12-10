# House Price Prediction Using Linear Regression

**DATA 3402 - Python II**

**Fall 2026**

This project applies Linear Regression to predict residential house prices using data from the [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

## Project Overview

Our final Linear Regression model achieved an official Kaggle score of 0.15233, a validation R² of 0.9134, and a mean absolute error of $16,574.63. Compared to our baseline model, we reduced our average absolute prediction error by approximately 72%. The goal of this project was to predict residential house prices in Ames, Iowa. Our approach included exploratory data analysis, data cleaning, feature engineering, and model evaluation. After encountering extreme and negative predictions, we reduced our model from 282 features to 10 meaningful features, applied a logarithmic transformation, and removed two influential outliers.

## Dataset Description

Our dataset was obtained from Kaggle's House Prices competition and provided in CSV format. The dataset describes residential properties in Ames, Iowa, including their size, quality, condition, and location.

| Dataset Information | Value |
|---|---:|
| Training properties | 1,460 |
| Kaggle testing properties | 1,459 |
| Original explanatory features | 79 |
| Features after engineering and ID removal | 80 |
| Numerical features after engineering | 35 |
| Categorical features after engineering | 45 |
| Target variable | SalePrice |

### Price Groups

Since SalePrice is a continuous numerical variable, we divided the properties into four groups using quartiles for exploratory analysis.

| Price Group | Number of Houses | Price Range |
|---|---:|---:|
| Low Price | 365 | $34,900 - $129,900 |
| Lower Middle Price | 367 | $130,000 - $163,000 |
| Upper Middle Price | 366 | $163,500 - $214,000 |
| High Price | 362 | $214,500 - $755,000 |

These groups allowed us to compare housing characteristics across different price ranges. They were used for exploratory analysis, not as inputs to our prediction model.

### Data Split

| Dataset | Percentage | Properties |
|---|---:|---:|
| Training | 80% | 1,168 |
| Validation | 10% | 146 |
| Internal Testing | 10% | 146 |

We used a random state of 42 to make our data split reproducible. The separate Kaggle testing dataset was reserved for generating our final submission.

## Exploratory Data Analysis

For our EDA, we looked into the relationships between different housing features and sale prices. We found that overall quality had the strongest positive correlation with sale price at 0.791, followed by living area at 0.709. House age had a negative correlation of -0.523, suggesting that newer houses generally sold for higher prices. Another finding was that the sale price distribution was right-skewed, with a smaller number of properties selling at higher prices.

Using histograms, scatter plots, correlation analysis, and categorical comparisons helped us identify which features would be useful for our model.

### Sale Price Distribution

![Sale Price Distribution](figures/sale_price_distribution.png)

The distribution shows that most properties sold within the lower and middle price ranges, with fewer properties selling at significantly higher prices. This supported our decision to investigate a logarithmic transformation of SalePrice.

### Living Area vs. Sale Price

![Living Area vs Sale Price](figures/living_area.png)

We found a positive relationship between living area and sale price. We also identified two unusually large properties that sold for unexpectedly low prices.

### Living Area Distribution by Price Group

![Living Area Distribution](figures/GrLivArea_distribution.png)

Higher-priced houses generally had larger living areas than lower-priced houses. This supported our decision to include living area in the final model.

### Year Sold Distribution by Price Group

![Year Sold Distribution](figures/YrSold_distribution.png)

The distributions largely overlap across all four price groups, suggesting that the year sold did not strongly distinguish the price groups.

Both comparison histograms use normalized densities and shared bins to allow for fair comparisons between price groups.

### Garage Type by Price Group

| Garage Type | Low Price | Lower Middle | Upper Middle | High Price |
|---|---:|---:|---:|---:|
| Two Garage Types | 0.27% | 0.54% | 0.82% | 0.00% |
| Attached | 22.74% | 56.95% | 78.96% | 79.83% |
| Basement | 1.37% | 1.63% | 1.37% | 0.83% |
| Built-In | 1.10% | 1.63% | 6.83% | 14.64% |
| Carport | 2.19% | 0.00% | 0.27% | 0.00% |
| Detached | 54.25% | 35.97% | 10.93% | 4.70% |
| No Garage | 18.08% | 3.27% | 0.82% | 0.00% |

We found that 79.83% of houses in the high-price group had attached garages, compared to only 22.74% in the low-price group. We also found that 18.08% of houses in the low-price group had no garage, while every house in the high-price group had a garage.

These findings suggest that garage characteristics are associated with house prices. Each column represents the percentage distribution within its respective price group.

## Data Cleaning and Feature Engineering

### Handling Missing Values

Our original dataset contained 7,829 missing values. Before removing or replacing them, we investigated whether they represented missing information or the absence of a housing feature.

| Feature | Cleaning Method | Reason |
|---|---|---|
| Pool Quality | Replaced with "None" | Property had no pool |
| Fireplace Quality | Replaced with "None" | Property had no fireplace |
| Fence | Replaced with "None" | Property had no fence |
| Alley | Replaced with "None" | Property had no alley access |
| Miscellaneous Features | Replaced with "None" | Feature did not exist |
| Garage | Replaced appropriate categorical values with "None" | Property had no garage |
| Basement | Used "None" or "Unknown" | Distinguished nonexistent basements from missing information |
| Masonry Veneer Type | Used "None" or "Unknown" | Distinguished absent features from missing information |
| Lot Frontage | Training neighborhood median | Accounted for differences between neighborhoods |
| Masonry Veneer Area | Training median | Reduced the influence of extreme values |
| Electrical | Most frequent training value | Replaced missing categorical information |

For LotFrontage, we used the overall training median as a fallback when a neighborhood median was unavailable.

### Missing Values Before and After Cleaning

| Cleaning Stage | Missing Values |
|---|---:|
| Original Dataset | 7,829 |
| After Initial Cleaning | 268 |
| After Imputation in Model Inputs | 0 |

Our initial cleaning resolved most missing values without removing any properties. The remaining missing values were handled using median and mode imputation based on training data.

### Feature Engineering

We created two new features to better understand how the age of a property and its garage affected sale prices.

| New Feature | Calculation |
|---|---|
| HouseAge | Year Sold - Year Built |
| GarageAge | Year Sold - Garage Year Built |

For example, a house built in 1990 and sold in 2010 would have a HouseAge of 20 years. Properties without garages were assigned a GarageAge of zero.

We removed GarageYrBlt after creating GarageAge and excluded Id from our model because it was only used to identify individual properties. SalePrice was separated from the input features because it was our target variable.

### Categorical Encoding

We used OneHotEncoder to convert categorical features into numerical values. We also treated MSSubClass and MoSold as categorical features because their numerical values represent categories.

Our 45 categorical features expanded into 247 encoded features. We dropped the first category from each feature to reduce redundancy and configured the encoder to handle unfamiliar categories.

Four categories appeared in the validation or internal testing datasets that were not present in the training dataset. These were handled using the encoder's handle_unknown="ignore" setting.

### Numerical Standardization

We used StandardScaler to place our 35 numerical features on comparable scales.

Both the encoder and scaler were fitted using training data and then applied to validation and internal testing data to prevent leakage during preprocessing.

After preprocessing, our dataset contained 282 potential model inputs.

| Feature Type | Number of Features |
|---|---:|
| Encoded Categorical Features | 247 |
| Standardized Numerical Features | 35 |
| Total Processed Features | 282 |

Although we prepared all 282 features, our final model only used 10 selected numerical features.

## Machine Learning Methodology

### Problem Formulation

Our objective was to predict the selling price of a residential property using its housing characteristics. The final model's inputs were 10 numerical housing features, and the output was a predicted sale price in dollars.

We selected Linear Regression because it is a simple and interpretable supervised learning algorithm suitable for predicting continuous numerical values.

### Baseline Model

Before training our Linear Regression model, we established a baseline by predicting the average training sale price of $181,441.54 for every property.

This gave us a starting point to determine whether our machine learning model improved prediction performance.

### Initial Linear Regression Model

Our initial model used all 282 processed features. However, it produced extreme predictions ranging from approximately -$907,125 to $1,240,883.

We also found that the model had a rank of 269 despite having 282 input features, indicating linear dependencies among some features.

### Feature Selection

Based on our exploratory analysis and initial model performance, we reduced our model to 10 meaningful numerical features.

| Selected Feature | Description |
|---|---|
| OverallQual | Overall material and finish quality |
| GrLivArea | Above-ground living area |
| HouseAge | Age of the property when sold |
| GarageCars | Garage vehicle capacity |
| TotalBsmtSF | Total basement square footage |
| FullBath | Number of full bathrooms |
| OverallCond | Overall property condition |
| YearRemodAdd | Year of remodeling |
| LotArea | Total lot size |
| Fireplaces | Number of fireplaces |

Reducing the number of features improved our validation performance and made the model easier to interpret.

### Logarithmic Transformation

Since house prices were right-skewed and our initial model produced negative predictions, we applied a natural logarithmic transformation to SalePrice before training.

After generating predictions, we used the exponential function to convert the predicted logarithmic values back into dollar amounts.

This reduced the influence of large dollar differences between expensive properties, ensured positive predictions, and aligned our training objective with Kaggle's evaluation metric.

### Outlier Removal

During exploratory analysis, we identified two properties with IDs 524 and 1299 that had unusually large living areas but unexpectedly low sale prices.

We compared model performance with and without these properties. Removing the outliers alone did not improve our ordinary Linear Regression model. However, combining outlier removal with the logarithmic transformation produced our best validation results.

The two properties were excluded from model training, not from the validation or internal testing datasets.

### Final Model Selection

Our final model used Linear Regression with:

- 10 selected numerical features
- Standardized numerical inputs
- Logarithmic transformation of SalePrice
- Two influential training outliers removed
- Default Scikit-learn LinearRegression settings
- Model selection based on validation Log RMSE

## Challenges and Solutions

| Challenge | Solution |
|---|---|
| Missing housing information | Distinguished absent features from genuinely missing values |
| Categorical data | Applied one-hot encoding |
| Redundant input features | Reduced the model from 282 to 10 features |
| Extreme and negative predictions | Applied a logarithmic target transformation |
| Influential outliers | Compared model performance with and without two unusual properties |
| Right-skewed sale prices | Trained the model using logarithmic prices |
| Potential data leakage during preprocessing | Fitted preprocessing transformations using training data |
| Unfamiliar categorical values | Configured the encoder to handle unknown categories |

## Model Performance and Evaluation

### Evaluation Metrics

We used four evaluation metrics to compare the performance of our models.

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error measures the average absolute difference between actual and predicted prices in dollars. |
| RMSE | Root Mean Squared Error penalizes larger prediction errors more heavily. |
| R² | Measures the proportion of variation in house prices explained by the model on the evaluated dataset. |
| Log RMSE | Measures the root mean squared difference between the natural logarithms of actual and predicted prices. This is Kaggle's evaluation metric. |

Lower MAE, RMSE, and Log RMSE values indicate better performance, while an R² closer to 1 indicates a better fit.

### Validation Model Performance

| Model | MAE ($) | RMSE ($) | R² | Log RMSE |
|---|---:|---:|---:|---:|
| Baseline | 59,149.28 | 77,028.49 | -0.0128 | 0.4479 |
| All Features | 30,272.21 | 123,772.89 | -1.6149 | N/A |
| Selected Features | 21,550.75 | 28,806.71 | 0.8584 | N/A |
| Selected Features Without Outliers | 21,639.70 | 28,961.65 | 0.8568 | N/A |
| Log Target Model | 17,275.31 | 23,369.99 | 0.9068 | 0.1561 |
| **Log Target Without Outliers** | **16,574.63** | **22,528.58** | **0.9134** | **0.1504** |

Log RMSE could not be calculated for three of our models because they generated nonpositive predictions.

Our initial model using all 282 features performed worse than the baseline in terms of RMSE. Reducing the number of features significantly improved performance, while applying a logarithmic transformation and removing two influential outliers produced our best results.

Our final model reduced MAE by approximately 72% compared to the baseline. The validation R² of 0.9134 indicates that the model explained approximately 91.34% of the variation in validation house prices.

### Internal Test Performance

After selecting our best model based on validation performance, we evaluated it using our internal testing dataset of 146 properties.

| Metric | Baseline | Final Model |
|---|---:|---:|
| MAE | $66,002.58 | $19,689.99 |
| RMSE | $97,060.81 | $31,491.78 |
| R² | -0.0013 | 0.8946 |
| Log RMSE | 0.4442 | 0.1422 |

The final model continued to outperform the baseline across all four evaluation metrics on the internal testing dataset.

### Actual vs. Predicted House Prices

![Actual vs Predicted Prices](figures/model_predictions.png)

The diagonal red line represents perfect predictions. Points closer to the line indicate smaller prediction errors. Points above the line represent overestimated prices, while points below the line represent underestimated prices.

### Prediction Error Analysis

| Measurement | Result |
|---|---:|
| Predictions within 10% of actual prices | 59.59% |
| Predictions within 20% of actual prices | 86.30% |
| Average prediction bias | -$4,387.05 |

Although our model performed significantly better than the baseline, it still underestimated house prices by approximately $4,387 on average.

## Kaggle Submission Results

After evaluating our final model, we retrained it using all 1,458 eligible training properties, excluding the two identified outliers. We fitted a new scaler and Linear Regression model using these properties.

We generated predictions for all 1,459 properties in Kaggle's testing dataset and created a submission file containing Id and SalePrice.

We verified that the submission contained the correct columns and property IDs, with no missing, negative, or infinite predictions.

| Evaluation Dataset | Log RMSE |
|---|---:|
| Validation | 0.1504 |
| Internal Testing | 0.1422 |
| Official Kaggle Score | 0.15233 |

Our official Kaggle score was close to our validation score, suggesting that the model generalized reasonably well to unseen properties.

## Conclusion and Future Improvements

This project demonstrated how data cleaning, feature engineering, feature selection, and model evaluation can improve house price predictions.

Our initial model using all 282 features produced unstable predictions and performed worse than our baseline in terms of RMSE. By selecting 10 meaningful features, applying a logarithmic transformation, and removing two influential outliers, we significantly improved our model.

Our final model achieved a validation R² of 0.9134, reduced MAE by approximately 72% compared to our baseline, and received an official Kaggle score of 0.15233.

### Limitations

- Linear Regression may not capture all complex relationships between housing characteristics and sale prices.
- Our final model excluded categorical features that could potentially provide useful information.
- Our model underestimated house prices by approximately $4,387 on average during internal testing.
- Our exploratory analysis used the full labeled dataset before splitting, which may have influenced feature selection.

### Future Improvements

- Compare Linear Regression with Ridge Regression, Random Forest, and Gradient Boosting.
- Use cross-validation to evaluate model performance across multiple data splits.
- Investigate additional numerical and categorical features.
- Reserve holdout data before exploratory analysis.
- Organize reusable functions into separate Python modules.

## Reproducing the Project

### Step 1: Download the Dataset

Visit the [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), join the competition, and download the competition dataset.

Extract the following files into the project directory:

- train.csv
- test.csv
- sample_submission.csv
- data_description.txt

The original datasets are not included in this repository.

### Step 2: Install Required Libraries

Open a terminal in the project directory and run:

`python -m pip install -r requirements.txt`

The project uses the following Python libraries:

- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- IPykernel

### Step 3: Run the Notebook

1. Open House_Price_Analysis.ipynb in VS Code or Jupyter.
2. Select the Python environment containing the installed libraries.
3. Run all notebook cells from top to bottom.
4. Review the generated visualizations and model evaluation results.
5. Locate the generated submission.csv file.

The submission file contains 1,459 predicted house prices and can be uploaded to the Kaggle competition for evaluation.

## Repository Contents

| File or Directory | Description |
|---|---|
| House_Price_Analysis.ipynb | Complete exploratory analysis, cleaning, preprocessing, model training, evaluation, and submission |
| README.md | Project overview, methodology, visualizations, and results |
| requirements.txt | Required Python libraries |
| figures/ | Exported project visualizations |
| .gitignore | Prevents datasets and unnecessary local files from being committed |

## References

- [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- DATA 3402 Python II course lectures and laboratory materials.
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [NumPy Documentation](https://numpy.org/doc/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)