# PredictingRepeatPurchases_with_ML

```
├── 1_EDA_ML_Project.ipynb
├── 2_Preprocessing_ML_Project.ipynb
├── 3_FeatureSelection_ML_Project.ipynb
├── 4.1_LogisticRegression_ML_Project.ipynb
├── 4.2_NaiveBayes_ML_Project.ipynb
├── 4.3_KNN_ML_Project.ipynb
├── 4.4_DecisionTree_ML_Project.ipynb
├── 4.5_RandomForest_ML_Project.ipynb
├── 4.6_GradientBoosting_ML_Project.ipynb
├── 5_ModelComparison_ML_Project.ipynb
├── 6_OpenSection_ML_Project.ipynb
├── preprocessing.py                        # cleaning and preprocessing functions
├── models.py                               # shared functions for training, validation and saving
├── tested_not_used_feature_selection.py    # feature selection methods tested but not used
├── data/
│   ├── train.csv
│   ├── test.csv
│   ├── clientes.csv
│   └── sample_submission.csv
└── artifacts/
    ├── cleaning_log.json
    ├── preprocessing_recipe.json
    ├── selected_features.json
    ├── train_clean.csv
    ├── test_clean.csv
    ├── submission.csv                      # final predictions for Kaggle
    ├── models/                             # final model of each notebook 4.1-4.6 (.joblib) and its threshold (.json)
    └── oof/                                # out-of-fold probabilities of each model
```
