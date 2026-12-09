# House Price Prediction Using Linear Regression

**DATA 3402 - Python II**

**Fall 2026**

## Project Overview
For our House Prices project, our goal was to build a Linear Regression model that could predict house prices in Ames, Iowa. Our approach included exploratory data analysis, data cleaning, feature engineering, and Linear Regression. During the cleaning process, we replaced certain missing values with "None" to represent the absence of housing features. We also investigated features such as garages, basements, and house age to better prepare our data for accurate predictions. Our final model used 10 selected features, a logarithmic target transformation, and outlier removal. The model achieved a validation R² of 0.9134, an MAE of $16,574.63, and an official Kaggle score of 0.15233, which was close to our validation Log RMSE of 0.1504. 

## Dataset Description
Our dataset was obtained from Kaggle's House Prices competition and contained 1,460 training properties and 1,459 testing properties. The original dataset included 79 explanatory features describing various housing characteristics, such as living area, overall quality, and neighborhood. SalePrice was used as our target variable, representing the property's actual selling price.
## Exploratory Data Analysis
For our EDA, we had lookked into the relationships between different housing features with sale prices. We had found that the overall quality had thee strongest positive correlation witha ta sale price of 0.791, followed by a living area at 0.709. The house age ad a negative coreelatin of -0.523, suggesting that newer houses generally sold for higher prices. Another finding that we had was that the sell price distribution was right skweed with a smaller amount of properitses sold at higher prices. Using histograms, scatter plots, correlation analysis, and categorical comparistions helped us identify whihc features would be useful for our model
![Sale Price Distribution](figures/sale_price_distribution.png)

![Living Area vs Sale Price](figures/living_area.png)

## Data Cleaning and Feature Engineering
We had handeld missing values using accurate replacements and median imputation. We also had created HOuseAge and GarageAge, encoded categoricl features, and standardized numerical features to prepare the data for machine learning
## Machine Learning Methodology
We divided our dataset into 80% training, 10% validation, and 10% testing data. Our initial Linear Regression model used 282 features but we had struggled with extreme and negative predictions. To address this issue, we reduced the model to 10 selected features based on our earlier analysis. We also applied a logarithmic transformation to the target variable and compared model performance with and without identified outliers. These adjustments significantly improved our validation performance.
## Challenges and Solutions

## Validation Model Performance

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| Baseline | 59,149 | 77,028 | -0.0128 |
| All Features | 30,272 | 123,773 | -1.6149 |
| Selected Features | 21,551 | 28,807 | 0.8584 |
| Selected Features Without Outliers | 21,640 | 28,962 | 0.8568 |
| Log Target Model | 17,275 | 23,370 | 0.9068 |
| Log Target Without Outliers | 16,575 | 22,529 | 0.9134 |

The final model achieved the following results:

- Validation Log RMSE: 0.1504
- Official Kaggle Score: 0.15233
- Improvement over baseline MAE: Approximately 72%
- Kaggle predictions generated: 1,459
![Actual vs Predicted Prices](figures/model_predictions.png)
### Internal Test Performance

| Metric | Final Model |
|---|---:|
| MAE | $19,689.99 |
| RMSE | $31,491.78 |
| R² | 0.8946 |
| Log RMSE | 0.1422 |

Approximately 59.59% of predictions were within 10%
of actual sale prices, while 86.30% were within 20%.

The model underestimated sale prices by an average
of $4,387.05.
## Kaggle Submission Results
Our final model generated predictions for 1,459 properties and achieved an official Kaggle score of 0.15233.
## Conclusion and Future Improvements
In the end this project showed how data cleanign , feautre selection and model evaluation can imporve prediction performance. we had found that usign less meanginful feautes gave us better results than using all features. Our final model had predicted house prices and  receieved an Kaggle score of 0.15233. Future improvements could include comparing additional machine learning models, using cross-validation, and organizing the code into reusable functions.
## Reproducing the Project
1. Download the dataset from the Kaggle competition.
2. Extract the dataset into the project directory.
3. Install the required Python libraries.
4. Open House_Price_Analysis.ipynb.
5. Run all notebook cells from top to bottom.
## Repository Contents
- House_Price_Analysis.ipynb — Project notebook
- README.md — Project documentation
- requirements.txt — Required libraries
- figures/ — Project visualizations
- .gitignore — Excluded files


- [Kaggle House Prices Competition](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- DATA 3402 Python II course lectures and laboratory materials.
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [NumPy Documentation](https://numpy.org/doc/)
