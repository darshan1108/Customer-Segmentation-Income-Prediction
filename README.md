# Customer Segmentation & Income Prediction

## Project Overview

An end-to-end machine learning project that applies unsupervised and supervised learning techniques to identify demographic segments and predict whether an individual's annual income exceeds $50,000.

## Project Objectives

- Perform data cleaning and exploratory data analysis.
- Identify meaningful demographic and economic segments using K-Means clustering.
- Develop and compare income classification models.
- Address class imbalance using class weighting.
- Optimise model performance through cross-validation and hyperparameter tuning.

## Dataset

- **Source:** [UCI Adult Income Dataset](https://archive.ics.uci.edu/dataset/2/adult)
- **Observations:** 48,842
- **Original features:** 14
- **Target variable:** Annual income (≤ $50K or > $50K)

The census dataset is used as a proxy for customer demographics rather than actual customer purchasing behaviour.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib
- Jupyter Notebook

## Project Workflow

1. Data Cleaning
2. Exploratory Data Analysis
3. Feature Engineering and Preprocessing
4. Customer Segmentation
5. Income Prediction
6. Model Evaluation and Hyperparameter Tuning
7. Model Persistence

## Customer Segmentation Results

K-Means clustering was applied using five clusters, selected through the Elbow Method and Silhouette Analysis.

| Segment | Population | Income > $50K |
|---|---:|---:|
| Younger Lower-Income Individuals | 36.99% | 3.74% |
| Mid-Career Long-Hours Workers | 35.69% | 46.16% |
| Capital-Loss Individuals | 4.55% | 50.82% |
| Older Lower-Income Individuals | 22.28% | 14.63% |
| Extreme Capital-Gain Individuals | 0.50% | 100% |

Training silhouette score: 0.1508

Testing silhouette score: 0.1510

PCA was used for cluster visualisation, retaining approximately 30.23% of the original variance across two principal components.

## Income Prediction Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Dummy Classifier | 76.04% | 0.00 | 0.00 | 0.00 | 0.5000 |
| Random Forest | 85.33% | 0.7383 | 0.6004 | 0.6623 | 0.9004 |
| XGBoost | 86.95% | 0.7691 | 0.6504 | 0.7048 | 0.9257 |
| Weighted XGBoost | ~83% | 0.61 | 0.85 | 0.71 | 0.9247 |

## Final Model Selection

Weighted XGBoost was selected as the final model because of its superior recall for the minority income class.

The model identified approximately 85% of individuals earning above $50K, compared with approximately 65% using standard XGBoost.

## Key Findings

- Marital status, capital gain and education were prominent predictive features in the XGBoost feature importance analysis.
- Class weighting substantially improved minority class recall.
- Hyperparameter tuning produced marginal improvements in cross-validation F1-score.
- The identified demographic segments exhibited different income distributions.

## Project Structure

```text
Customer-Segmentation-Income-Prediction/
├── 01_data_cleaning.ipynb
├── 02_eda.ipynb
├── 03_feature_preprocessing.ipynb
├── 04_customer_segmentation.ipynb
├── 05_income_prediction.ipynb
├── data/
├── artifacts/
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open Jupyter Notebook:

```bash
jupyter notebook
```

Execute the notebooks sequentially from 01 to 05.

## Limitations

- Low silhouette scores indicate overlapping clusters.
- Census demographics do not represent actual customer purchasing behaviour.
- Sensitive demographic features require further fairness evaluation.
- Capital gain and capital loss may contain information closely related to the target.
- Improved recall comes at the expense of precision and accuracy.

## Future Improvements

- Explore alternative clustering algorithms.
- Implement additional feature selection techniques.
- Conduct model fairness analysis.
- Develop an interactive prediction dashboard.

## Conclusion

This project demonstrates practical skills in data analysis, statistical interpretation, feature engineering, machine learning, model optimisation and business-oriented interpretation of analytical results.