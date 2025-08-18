"# adult_income_class_prediction" 
##description:
 This repository contains code for predicting whether an adult earns more than $50,000 per year based on census data.

## Files Included
- `data/`: Contains the dataset used for training and testing the model.
- `notebooks/`: Jupyter notebooks for exploratory data analysis and model training.

## Dataset
- Source: [Kaggle Adult Income Dataset](https://www.kaggle.com/uciml/adult-census-income)
- 15 features including Age, Workclass, Education, Marital Status, Occupation, Relationship, Race, Sex, Hours per week, Native Country, and Income.
- Target: Income (<=50K, >50K)

## Tools & Libraries
Python 3, Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib

## Data Exploration
- Summary statistics
- Correlation analysis
- Visualizations: histograms

## split data:
- Stratified sampling to maintain income distribution
- use income as boolean values`numeric-income`('>50K': 1, '<=50K': 0) to simplify spliting
- consider `numeric-income`as target set

## missing values:
since percentage is small and data is missing completely at random (MCAR), we can drop these rows without losing significant information.

## features engineering:
- add `capital.gain` feature by combining `capital.gain` and `capital.loss`
- add `age_group` feature: Young Adult(17-30), Adult(30-50), Senior(50-70), Old(70+)
- Drop `education` feature since it is redundant and highly correlated with `education.num`

## Preprocessing
### For Linear Models
- Scaling: StandardScaler
- Log transformation: `capital.gain`, `capital.loss` (due to skewness > 1)
- One-hot encoding for categorical variables

### For RandomForestClassifier
- No scaling/log transform
- One-hot encoding


## Model Selection & Hyperparameter Tuning
- Logistic Regression, SGDClassifier, RandomForestClassifier
- RandomizedSearchCV with 5-fold cross-validation


## Evaluation
### first evaluation
- all models has good accuracy(less considered since classes are imbalanced), auc_score
- low f1_score and recall, precision >> recall
- Random Forest slightly better in f1_score and roc auc

| Model | Accuracy | F1 | Precision | Recall | ROC AUC |
|-------|----------|----|-----------|--------|---------|
| Logistic Regression | 0.84 | 0.65 | 0.71 | 0.59 | 0.89 |
| SGDClassifier | 0.84 | 0.65 | 0.69 | 0.63 | 0.89 |
| Random Forest | 0.85 | 0.67 | 0.73 | 0.62 | 0.90 |

### second evaluation
- After threshold tuning: 
- improve in f1 score
- recall >> precision in logistic regression and sgdclassifier
- random forest has balance between precision and recall
| Model | threshold| F1 | Precision | Recall | 
|-------|----------|----|-----------|--------|
| Logistic Regression | 0.33 | 0.62 | 0.76 | 0.68 |
| SGDClassifier | -0.62 | 0.67 | 0.60 | 0.76 |
| Random Forest | 0.38 | 0.69 | 0.73 | 0.69 |

## fine tune:
- Random Forest: adjust n_estimators and max_depth
- choose only random forest for final model
| Model | Accuracy | F1 | Precision | Recall | ROC AUC |
|-------|----------|----|-----------|--------|---------|
| fine tune Random Forest | 0.85 | 0.67 | 0.77 | 0.60 | 0.91 |

- after threshold tuning:
| Model | threshold| F1 | Precision | Recall | 
|-------|----------|----|-----------|--------|
| Random Forest | 0.37 | 0.71 | 0.75 | 0.68 |


## Usage

