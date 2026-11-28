# Medical Insurance Cost Prediction using Machine Learning

**Name:** Nikhil Varshney | **Roll No:** 22515000089 | Data Science and AI project, B.Tech CSE, GLA University

Predicts yearly medical insurance charges from age, sex, BMI, children, smoker and region.

## Steps
1. **EDA:** distributions, count plots, feature vs charges plots, correlation heatmap
2. **Preprocessing:** duplicate removal, IQR outlier detection (BMI outliers removed), label + one-hot encoding, StandardScaler (MinMaxScaler shown), 80/20 split
3. **Models:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting
4. **Tuning:** GridSearchCV on Gradient Boosting
5. **Evaluation:** R2, MAE, RMSE, residual plot, feature importance, error analysis

## Result
Tuned Gradient Boosting: **Test R2 = 0.853**, MAE = 2532.50, RMSE = 4522.92.
Smoker, BMI and age are the most important features.

## Files
- `Insurance_Cost_Prediction.ipynb` - full code with outputs
- `insurance.csv` - dataset (1338 rows, 7 columns)
- `Project_Report.pdf` - project report with all graphs (Figures 1-9)

## Dataset source
- Kaggle: Medical Cost Personal Datasets (Miri Choi) - https://www.kaggle.com/datasets/mirichoi0218/insurance
- Original: Brett Lantz, *Machine Learning with R*, Packt (2013)

## How to run
```
pip install pandas numpy matplotlib seaborn scikit-learn
jupyter notebook Insurance_Cost_Prediction.ipynb
```
