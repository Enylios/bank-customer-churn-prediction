# Bank Customer Churn Prediction and Risk Scoring Using Supervised Machine Learning

**A comparative empirical study using a supplied 10,000-record banking churn dataset**  
**Author:** Project author  
**Document type:** Technical research paper / project preprint  
**Date:** 30 November 2026

## Abstract

Customer churn can reduce the value of customer relationships and increase the need for costly acquisition activity. This study develops and evaluates a supervised-learning pipeline for predicting customer churn from a supplied banking dataset containing 10,000 records and 11 retained fields. Four classifiers—logistic regression, decision tree, random forest, and gradient boosting—were trained using a stratified 80:20 train-test split. Numeric variables were median-imputed and standardised; categorical variables were mode-imputed and one-hot encoded within scikit-learn pipelines. Four derived features were added to represent balance relative to salary, product density, engagement multiplied by product count, and age multiplied by tenure. Gradient boosting achieved the highest ROC-AUC (0.8681) and accuracy (0.8685), while random forest achieved higher churn-class recall (0.6462 versus 0.4767). At a 0.50 threshold, the selected gradient-boosting model produced 194 true positives, 213 false negatives, 50 false positives, and 1,543 true negatives on the 2,000-record test set. Permutation importance ranked age and number of products as the strongest predictors in this experiment. The findings demonstrate a useful baseline for churn-risk ranking, but the recall trade-off, class imbalance, absence of temporal validation, and unverified dataset provenance mean the model should not be treated as a production banking decision system.

**Keywords:** customer churn, banking analytics, machine learning, classification, gradient boosting, random forest, ROC-AUC, permutation importance, risk scoring

## 1. Introduction

Customer churn prediction estimates which existing customers are more likely to discontinue a relationship with an organisation. In banking, such estimates can help retention teams prioritise outreach and investigate potential drivers of attrition. A useful churn model should not be assessed solely by the percentage of correctly classified records: missing a likely churner and incorrectly flagging a retained customer can have different operational costs.

Prior research has examined churn prediction as a customer-retention problem and highlighted the importance of class imbalance and business-oriented evaluation. Burez and Van den Poel studied sampling strategies and model approaches for imbalanced churn data, emphasising measures such as AUC and lift [1]. Verbeke et al. argued that churn models should be evaluated in relation to the profit and costs of retention campaigns rather than relying only on statistical measures [2]. Banking-specific work has also compared supervised machine-learning approaches on customer-level data [3].

This project provides a reproducible baseline comparison of four common classifiers using the supplied dataset. The objective is to estimate the binary target `Exited`, compare model performance, and inspect which input fields contribute most to predictive ranking. It is an educational analysis rather than a claim that the model is ready for live customer targeting.

### 1.1 Research questions

1. How do logistic regression, decision tree, random forest, and gradient boosting compare on a stratified held-out test set?
2. Which model achieves the strongest ROC-AUC under the implemented baseline settings?
3. How does model selection change when churn recall is considered alongside ROC-AUC?
4. Which original and engineered input features have the largest permutation importance for the selected model?

## 2. Dataset and preprocessing

### 2.1 Dataset description

The supplied file was named `European_Bank.csv`. The cleaned analysis file contains **10,000 rows and 11 columns**: `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, and the binary target `Exited` (1 = churned, 0 = retained).

| Class | Records | Share |
|---|---:|---:|
| Retained (`Exited = 0`) | 7,963 | 79.63% |
| Churned (`Exited = 1`) | 2,037 | 20.37% |
| **Total** | **10,000** | **100.00%** |

The original identifier-like fields `RowNumber`, `CustomerId`, and `Surname` were removed from the cleaned modelling copy. `Year` was also removed because it was constant in the supplied file. The inspected cleaned dataset contained no missing values and no duplicate rows. The dataset's original provenance and collection methodology were not independently verified; accordingly, this paper refers to it as the *supplied banking churn dataset* and does not assert that it represents a particular bank's live customer population.

### 2.2 Feature engineering

Four deterministic features were derived from existing predictors:

- **BalanceSalaryRatio:** `Balance / (abs(EstimatedSalary) + 1)`.
- **ProductDensity:** `NumOfProducts / (Tenure + 1)`.
- **EngagementProduct:** `IsActiveMember × NumOfProducts`.
- **AgeTenure:** `Age × Tenure`.

These features were created using predictor columns only and not the target.

### 2.3 Data split and preprocessing

The data were divided into 80% training and 20% test subsets using stratification on `Exited` and random seed 42. The test set contained 2,000 records. Preprocessing was fitted within each model pipeline using training data only: numeric columns received median imputation and standardisation; categorical columns received most-frequent-value imputation and one-hot encoding with unknown categories ignored. This structure reduces the risk of preprocessing leakage between training and test partitions.

## 3. Methodology

### 3.1 Models

Four supervised binary classifiers were evaluated:

1. **Logistic regression:** maximum 2,000 iterations, balanced class weights, random seed 42.
2. **Decision tree:** maximum depth 8, minimum 10 samples per leaf, balanced class weights, random seed 42.
3. **Random forest:** 300 trees, maximum depth 12, minimum 5 samples per leaf, balanced class weights, random seed 42. Random forests aggregate tree predictors and use feature subsampling to reduce correlation among trees [4].
4. **Gradient boosting:** 150 boosting stages, learning rate 0.05, tree depth 3, random seed 42. Gradient boosting builds an additive predictive model through stage-wise optimisation [5].

All models used a common baseline probability threshold of 0.50.

### 3.2 Evaluation metrics

The held-out test set was evaluated using accuracy, precision, recall, F1-score, and ROC-AUC. Accuracy measures overall correctness; precision measures the proportion of predicted churners who actually churned; recall measures the proportion of actual churners identified; F1 is the harmonic mean of precision and recall; and ROC-AUC measures ranking discrimination across thresholds.

ROC-AUC was used to select the top model for permutation-importance analysis. Because the target is imbalanced, accuracy is interpreted together with churn-class precision and recall, not in isolation. This follows churn research emphasising minority-class performance and the operational consequences of retention decisions [1, 2].

### 3.3 Feature importance

Permutation importance was computed for the ROC-AUC-selected model on the held-out test set, with five repeats and random seed 42. Larger positive mean reductions in ROC-AUC indicate greater reliance by the fitted model on that feature for ranking test records. This measure is model-specific and dataset-dependent; it does not establish causality.

## 4. Results

### 4.1 Model comparison

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | **0.8685** | **0.7951** | 0.4767 | 0.5960 | **0.8681** |
| Random Forest | 0.8400 | 0.5991 | **0.6462** | **0.6217** | 0.8641 |
| Decision Tree | 0.7665 | 0.4547 | 0.7396 | 0.5631 | 0.8229 |
| Logistic Regression | 0.7095 | 0.3827 | 0.6978 | 0.4943 | 0.7759 |

Gradient boosting ranked first by ROC-AUC (0.8681) and accuracy (0.8685). Random forest achieved the highest F1-score (0.6217) and churn recall (0.6462). Thus, the model with the strongest overall ranking performance was not the model that detected the largest proportion of churners at the selected threshold.

### 4.2 Selected model confusion matrix

The gradient-boosting model was selected because it had the highest held-out ROC-AUC. At the 0.50 threshold, its confusion matrix was:

| | Predicted retained | Predicted churn |
|---|---:|---:|
| **Actual retained** | 1,543 | 50 |
| **Actual churn** | 213 | 194 |

The model correctly identified 194 of 407 actual churners (recall 0.4767) and incorrectly flagged 50 of 1,593 retained customers. The 213 false negatives show that a default threshold of 0.50 may be too conservative if the business objective is to identify as many potential churners as possible.

### 4.3 Permutation importance

| Feature | Mean importance | Standard deviation |
|---|---:|---:|
| Age | 0.126706 | 0.007408 |
| NumOfProducts | 0.106047 | 0.005780 |
| Geography | 0.017043 | 0.001590 |
| Balance | 0.014467 | 0.002800 |
| EngagementProduct | 0.012952 | 0.001465 |
| BalanceSalaryRatio | 0.007601 | 0.001909 |
| IsActiveMember | 0.006525 | 0.001188 |
| Gender | 0.006040 | 0.001365 |

Age and number of products had substantially larger permutation importance than the remaining variables in this fitted model. This indicates that the selected model's test-set ranking performance was particularly sensitive to those columns. It does not mean that changing a customer's age or product count would cause churn, nor does it establish a causal explanation.

## 5. Discussion

The experiment shows that multiple baseline classifiers can discriminate between retained and churned records in the supplied dataset. Gradient boosting produced the best ROC-AUC, while random forest offered a more balanced precision-recall result at the fixed threshold. The difference matters for retention operations: a team with limited outreach capacity may prefer higher precision, whereas a team prioritising discovery of as many potential churners as possible may accept more false positives to increase recall.

The observed class distribution (20.37% churn) makes accuracy an incomplete measure of usefulness. The gradient-boosting model's accuracy was 86.85%, but its recall was 47.67%; more than half of actual churn cases in the test set were missed at the 0.50 threshold. A future deployment should choose a decision threshold using retention costs, campaign capacity, and the value of successfully retaining a customer. Profit-oriented churn research similarly cautions that statistical performance alone may not identify the economically best retention strategy [2].

The feature-importance results identify age and number of products as prominent predictive signals for this particular fitted model and split. Correlated predictors can share or redistribute permutation importance, and importance can vary across samples, model settings, and feature representations. The results should therefore be treated as exploratory evidence rather than a definitive ranking of churn causes.

## 6. Limitations and threats to validity

1. **Dataset provenance:** the source, sampling process, time period, and representativeness of the supplied file were not independently verified.
2. **Single random holdout:** results come from one stratified 80:20 split. Repeated cross-validation or bootstrap uncertainty estimates were not conducted.
3. **No temporal validation:** a random split does not test whether the model generalises to future customers or changing banking conditions.
4. **Threshold not optimised:** all models used a fixed 0.50 threshold. No cost matrix, campaign capacity constraint, or profit function was supplied.
5. **Probability calibration:** calibration was not measured. Predicted probabilities should not be interpreted as reliable real-world churn likelihoods without calibration analysis.
6. **Fairness and privacy:** subgroup performance, disparate error rates, privacy obligations, and applicable financial regulations were not assessed.
7. **Limited model search:** the four models were evaluated using baseline hyperparameters rather than a comprehensive, nested hyperparameter search.
8. **No causal inference:** predictive association and permutation importance do not show that a feature causes customer churn.

## 7. Conclusion and future work

This paper presented a baseline machine-learning comparison for predicting customer churn in a supplied 10,000-record banking dataset. Gradient boosting achieved the highest ROC-AUC (0.8681), while random forest achieved the highest churn recall (0.6462) and F1-score (0.6217) at the common 0.50 threshold. Age and number of products were the leading features in the selected gradient-boosting model's permutation-importance analysis.

The results support using the pipeline as a starting point for churn-risk ranking and further experimentation, not as an automated production decision system. The next steps are stratified cross-validation and temporal validation where dates are available; probability calibration; threshold tuning against explicit retention costs and outreach capacity; subgroup fairness evaluation; and explainability and monitoring. A Streamlit interface may then present risk scores with clear uncertainty and human review.

## References

[1] J. Burez and D. Van den Poel, “Handling class imbalance in customer churn prediction,” *Expert Systems with Applications*, vol. 36, no. 3, Part 1, pp. 4626–4636, 2009. https://doi.org/10.1016/j.eswa.2008.05.027

[2] W. Verbeke, K. Dejaeger, D. Martens, J. Hur, and B. Baesens, “New insights into churn prediction in the telecommunication sector: A profit driven data mining approach,” *European Journal of Operational Research*, vol. 218, no. 1, pp. 211–229, 2012. https://doi.org/10.1016/j.ejor.2011.09.031

[3] “Propension to customer churn in a financial institution: a machine learning approach,” *PLOS ONE*, 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC8898559/

[4] L. Breiman, “Random Forests,” *Machine Learning*, vol. 45, pp. 5–32, 2001. https://doi.org/10.1023/A:1010933404324

[5] J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” *The Annals of Statistics*, vol. 29, no. 5, pp. 1189–1232, 2001. https://doi.org/10.1214/aos/1013203451

## Reproducibility note

The reported metrics were generated using the project's `train.py` workflow, the supplied cleaned dataset, scikit-learn pipelines, random seed 42, and a 0.50 probability threshold. Run `python train.py` from the repository root after placing `European_Bank_cleaned.csv` in `data/`. The experiment outputs are written to `reports/` and the selected fitted pipeline and metadata are written to `models/`.

**Disclaimer:** This manuscript is a project report based on a supplied dataset and one experimental split. It has not undergone peer review. The cited literature provides methodological context; the numerical findings in this paper are results from this project's own experiment.
