# QMUL Machine Learning with Python Final Project

Evaluation of Machine Learning Classifier Models for Loan Approval Prediction

Final project submitted for the Machine Learning with Python module as part of the MSc Financial Mathematics programme at Queen Mary University of London.

This project investigates the application of machine learning classification algorithms to **credit scoring and loan approval prediction**, one of the most economically important applications of machine learning in finance. By accurately estimating the probability that a borrower will repay a loan, banks can reduce default risk, improve capital allocation, and increase profitability.

---

## Results Preview

![Feature correlations and scatter matrix](./screenshots/screenshot-01.png)

*Feature distributions, scatter matrix, and Pearson correlation coefficients for the loan approval dataset. Approved applications are shown in green and rejected applications in red. The analysis revealed that **CIBIL score** is by far the strongest predictor of loan approval.*

![ROC Curve Analysis](./screenshots/screenshot-02.png)

*Receiver Operating Characteristic (ROC) curves obtained using 5-fold cross-validation. The model achieved a mean **AUC of 0.968 ± 0.003**, demonstrating excellent discrimination between approved and rejected loan applications.*

---

## The Problem

Credit scoring is a fundamental component of retail banking. Financial institutions must determine whether loan applicants are likely to repay their debts while minimising exposure to default risk.

The economic significance of this problem is substantial. Consumer credit held by commercial banks in the United States exceeds **$1.8 trillion**, meaning that even small improvements in predictive performance can result in significant reductions in credit losses and more efficient capital allocation.

The objective of this project was to evaluate a range of machine learning classifiers for predicting loan approval decisions and compare their predictive accuracy, robustness, and suitability for real-world credit risk assessment.

---

## Dataset

This project uses the **Loan Approval Prediction Dataset** by **A. Sharma** from Kaggle.

### Dataset Characteristics

- **4,269 loan applications**
- Binary classification problem:
  - Approved
  - Rejected
- Features include:
  - Number of dependents
  - Education level
  - Self-employment status
  - Annual income
  - Loan amount
  - Loan term
  - CIBIL credit score
  - Residential assets
  - Commercial assets
  - Luxury assets
  - Bank assets

### Key Insights from EDA

The exploratory data analysis revealed that **CIBIL score** dominates all other predictors.

| Feature | Correlation with Loan Approval |
|----------|----------:|
| CIBIL Score | **0.771** |
| Loan Term | -0.113 |
| Number of Dependents | -0.018 |
| Loan Amount | 0.016 |
| Luxury Assets Value | -0.016 |

The dataset also contains a mild class imbalance:

| Class | Count | Percentage |
|---------|---------:|---------:|
| Approved | 2,656 | 62.2% |
| Rejected | 1,613 | 37.8% |

---

## Literature Review

This project was motivated by research in machine learning-based credit scoring.

### Lessmann et al. (2015)

Lessmann et al. benchmarked **41 state-of-the-art classification algorithms** across multiple credit scoring datasets and concluded that advanced machine learning methods consistently outperform the traditional industry benchmark of Logistic Regression.

Their study highlighted the strong performance of:

- Neural Networks
- Random Forests
- Boosted Trees
- Heterogeneous Ensemble Models

> Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). *Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research*. European Journal of Operational Research, 247(1), 124–136.

### Abellán & Castellano (2017)

Abellán and Castellano proposed the **Credal Decision Tree (CDT)** as a robust alternative to traditional decision trees.

The CDT incorporates:

- Maximum entropy principles
- Imprecise probabilities
- Improved uncertainty modelling
- Reduced overfitting

The authors argue that diversity between classifiers is often more important than the performance of any individual classifier when constructing ensemble systems.

> Abellán, J., & Castellano, J. G. (2017). *A comparative study on base classifiers in ensemble methods for credit scoring*. Expert Systems with Applications, 73, 1–10.

---

## Methodology

The project evaluates **15 machine learning classifier configurations** using both the full feature set and a reduced feature set containing only the strongest predictor (CIBIL score).

### Pipeline

1. **Exploratory Data Analysis**
   - Feature distributions
   - Correlation analysis
   - Scatter matrices
   - Class imbalance assessment

2. **Data Preparation**
   - Encoding categorical variables
   - Feature standardisation where required

3. **Validation Strategy**
   - 5-Fold Cross Validation
   - 80/20 Train-Test Split

4. **Hyperparameter Optimisation**
   - Grid Search
   - Cross-validation-based model selection

5. **Performance Evaluation**
   - Accuracy
   - Confusion Matrix
   - True Positive Rate (TPR)
   - False Positive Rate (FPR)
   - ROC Curves
   - Area Under the Curve (AUC)

6. **Feature Reduction Analysis**
   - Comparison between full feature models and CIBIL-only models

7. **Ensemble Learning**
   - Hard-voting ensemble classifier

---

## Models Evaluated

### Custom Implementations

- K-Nearest Neighbours (KNN)
- Logistic Regression
- Ridge Logistic Regression
- Two-Layer Neural Network

### Comparative Models

- Support Vector Machine (Linear Kernel)
- Support Vector Machine (RBF Kernel)
- Decision Tree (Gini)
- Decision Tree (Entropy)
- Random Forest
- AdaBoost
- Credal Decision Tree (CDT)

### Ensemble Learning

- Hard Voting Classifier

---

## Results

### Classification Accuracy (TOP 5)

| Rank | Model | Accuracy |
|--------|--------|---------:|
| 1 | Credal Decision Tree (Full Features) | **98.71%** |
| 2 | Neural Network | **97.73%** |
| 3 | Decision Tree (Full Features) | **96.91%** |
| 4 | Ensemble Voting Classifier | **96.83%** |
| 5 | Random Forest (Full Features) | **96.66%** |

### Top Performing Models

| Model | Accuracy |
|---------|---------:|
| Credal Decision Tree | **98.71%** |
| Neural Network | **97.73%** |
| Decision Tree | **96.91%** |
| Voting Ensemble | **96.83%** |

These findings broadly confirm the conclusions of Lessmann et al., demonstrating that advanced machine learning techniques outperform the traditional Logistic Regression benchmark in credit scoring applications.

---

## Accuracy vs Risk

In banking, accuracy alone is insufficient.

A **false positive** corresponds to approving a borrower who may later default, creating direct financial losses.

The project therefore evaluates both predictive performance and risk-sensitive metrics.

| Model | Accuracy | TPR | FPR |
|---------|---------:|---------:|---------:|
| Credal Decision Tree (Full) | 98.71% | 1.000 | 0.034 |
| Credal Decision Tree (Reduced) | 95.66% | 0.932 | 0.003 |
| Ensemble Voting | 96.83% | 0.953 | 0.006 |
| Neural Network | 97.73% | 0.986 | 0.038 |

While the Credal Decision Tree achieved the highest overall accuracy, the Ensemble Voting Classifier delivered one of the best trade-offs between predictive performance and credit risk management.

---

## Technology Stack

Python · NumPy · pandas · Matplotlib · scikit-learn · Jupyter Notebook

### Machine Learning Algorithms

- K-Nearest Neighbours
- Logistic Regression
- Neural Networks
- Support Vector Machines
- Decision Trees
- Random Forests
- AdaBoost
- Credal Decision Trees
- Ensemble Learning

---

## References

1. Sharma, A. *Loan Approval Prediction Dataset*, Kaggle.

2. Lessmann, S., Baesens, B., Seow, H.-V., & Thomas, L. C. (2015). *Benchmarking state-of-the-art classification algorithms for credit scoring: An update of research*. European Journal of Operational Research, 247(1), 124–136.

3. Abellán, J., & Castellano, J. G. (2017). *A comparative study on base classifiers in ensemble methods for credit scoring*. Expert Systems with Applications, 73, 1–10.
