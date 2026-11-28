# Medical Insurance Cost Prediction using Machine Learning

**Name:** Nikhil Varshney | **Roll No:** 22515000089 | Data Science and AI project, B.Tech CSE, GLA University

Predicts yearly medical insurance charges from age, sex, BMI, children, smoker and region using Machine Learning (regression).

## Steps
1. **EDA:** distributions, count plots, feature vs charges plots, correlation heatmap
2. **Preprocessing:** duplicate removal, IQR outlier detection (BMI outliers removed, charges outliers kept because they are real smoker costs), label + one-hot encoding, StandardScaler fit on training data only (MinMaxScaler shown for comparison), 80/20 train-test split
3. **Models:** Linear Regression, Decision Tree, Random Forest, Gradient Boosting (compared with 5-fold cross-validation)
4. **Tuning:** GridSearchCV on Gradient Boosting
5. **Evaluation:** R2, MAE, RMSE, actual vs predicted and residual plots, feature importance, error analysis

## Result
| Model | Test R2 | MAE | RMSE |
|---|---|---|---|
| Linear Regression | 0.745 | 4125.94 | 5955.30 |
| Decision Tree | 0.629 | 3427.87 | 7183.44 |
| Random Forest | 0.809 | 2923.83 | 5146.84 |
| **Gradient Boosting (tuned)** | **0.853** | **2532.50** | **4522.92** |

Smoker, BMI and age are the most important features.

## Files
- `Insurance_Cost_Prediction.ipynb` - full code with outputs (running it saves all graphs to the `figures/` folder)
- `insurance.csv` - dataset (1338 rows, 7 columns)
- The project report (PDF, with all graphs) is submitted separately through the course form.

## Dataset source
- Kaggle: Medical Cost Personal Datasets (Miri Choi) - https://www.kaggle.com/datasets/mirichoi0218/insurance
- Original: Brett Lantz, *Machine Learning with R*, Packt (2013)

## How to run
```
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Insurance_Cost_Prediction.ipynb
```
