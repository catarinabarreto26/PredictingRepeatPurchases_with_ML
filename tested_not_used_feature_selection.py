"""
Tested but not used - Notebook 3 (Feature Selection)

This file keeps the code of the options that were tested in notebook 3 and not kept.
Each block is written like the cell it would have been in the notebook, and starts with what was tested
and why it was not kept.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import RFE, f_classif, mutual_info_classif
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier


"""
Section 5

Attempt: use random_noise as the threshold of the filter method.
- Numerical features: ANOVA F-score, kept if above the F-score of random_noise.
- Categorical features: Mutual Information, kept if above the MI of random_noise.

Why it was not used:
- ANOVA: random_noise has an F-score close to 0, so almost every numerical feature passed (15 to 19 per fold).
- MI: the MI of random_noise jumped between 0 and 0.005 from fold to fold, so the filter kept 1 of 15 categorical
  features in one fold and all 41 in another. random_noise is numerical and its MI is estimated in a different way
  from the MI of the one-hot columns, so the two values are not comparable.
The filter method in the notebook uses p-values instead (ANOVA and Chi-squared, p < 0.05).

To run: paste in notebook 3 after Section 4.
"""

def filter_method_noise(X, y):
    """Features scoring above random_noise: ANOVA F-score for numerical columns, Mutual Information for categorical ones."""
    is_cat = X.columns.str.startswith(("cat__", "flags__"))
    num_cols = X.columns[~is_cat]                       # includes random_noise
    cat_cols = X.columns[is_cat].tolist() + [NOISE]     # random_noise added as the reference
    f_scores = pd.Series(f_classif(X[num_cols], y)[0], index=num_cols)
    mi = pd.Series(mutual_info_classif(X[cat_cols], y, discrete_features=[c != NOISE for c in cat_cols],
                                       random_state=RANDOM_STATE), index=cat_cols)
    return f_scores, mi

candidates = [X_tr.drop(columns=lv + rd) for (X_tr, _, _, _), lv, rd in zip(fold_data, low_var, redund)]

rows = []
for k, (X_c, (_, y_tr, _, _)) in enumerate(zip(candidates, fold_data), start=1):
    f_scores, mi = filter_method_noise(X_c, y_tr)
    rows.append({"Fold": k,
                 "Numerical candidates": len(f_scores),
                 "Numerical above noise": (f_scores > f_scores[NOISE]).sum(),
                 "Categorical candidates": len(mi) - 1,
                 "Categorical above noise": (mi.drop(NOISE) > mi[NOISE]).sum(),
                 "random_noise MI": mi[NOISE]})

display(pd.DataFrame(rows).set_index("Fold").round(4))


"""
Section 7.1

Attempt: choose k with the F1-Score of the Decision Tree itself.
- In each fold, the tree ranks the candidates and is then trained on the k most important features.
- Each k is measured with the F1-Score of that tree, instead of the Logistic Regression of notebook 2.

Why it was not used:
- A single small tree predicts these data poorly. Its F1-Score stayed between 0.7046 and 0.7181 for every k
  (1 to 32), very close to the floor of always predicting 1 (0.7106).
- With every value so close to the floor, the F1-Score could not tell the values of k apart.
The notebook uses the tree only to rank the features and measures each k with the Logistic Regression of notebook 2.

To run: paste in notebook 3 after Section 6.
"""

tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=30, random_state=RANDOM_STATE)
rankings = [pd.Series(RFE(tree, n_features_to_select=1).fit(X_c, y_tr).ranking_, index=X_c.columns)
            for X_c, (_, y_tr, _, _) in zip(candidates, fold_data)]
k_values = range(1, min(X_c.shape[1] for X_c in candidates) + 1)

rows = []
for k in k_values:
    f1s = []
    for ranking, X_c, (_, y_tr, X_va, y_va) in zip(rankings, candidates, fold_data):
        top_k = ranking[ranking <= k].index
        tree_k = clone(tree).fit(X_c[top_k], y_tr)
        f1s.append(f1_score(y_va, tree_k.predict(X_va[top_k])))
    rows.append({"k": k, "F1 mean": np.mean(f1s), "F1 SE": np.std(f1s, ddof=1) / np.sqrt(len(folds))})

tree_k_table = pd.DataFrame(rows).set_index("k")
print(f"F1-Score of the tree itself: between {tree_k_table['F1 mean'].min():.4f} and "
      f"{tree_k_table['F1 mean'].max():.4f} | Floor: {floor_f1:.4f}")
display(tree_k_table.loc[[1, 10, 20, 30]].round(4))


"""
Section 7

Attempt: sensitivity check with a larger Decision Tree.
- The same procedure as Section 7.1 (the tree ranks the features, the Logistic Regression of notebook 2 measures each k).
- The tree of the notebook (max_depth=4, min_samples_leaf=30) is compared with a larger one (max_depth=5, min_samples_leaf=20).

Why it was not used:
- The best F1-Score of the larger tree (0.7403) is only 0.0007 above the one of the notebook (0.7396),
  much less than one standard error (about 0.010), so it is not clearly better.
- random_noise is among the most important features in more folds with the larger tree (3 instead of 2).
The notebook keeps the smaller tree.

To run: paste in notebook 3 after Section 7.1 (it uses the rankings and k_values created there and the check_model created in Section 4.3).
"""

larger_tree = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=RANDOM_STATE)
larger_rankings = [pd.Series(RFE(larger_tree, n_features_to_select=1).fit(X_c, y_tr).ranking_, index=X_c.columns)
                   for X_c, (_, y_tr, _, _) in zip(candidates, fold_data)]

rows = []
for name, ranks in [("max_depth=4, min_samples_leaf=30 (notebook)", rankings),
                    ("max_depth=5, min_samples_leaf=20 (larger)", larger_rankings)]:
    f1_by_k, se_by_k, noise_by_k = [], [], []
    for k in k_values:
        f1s, noise_kept = [], 0
        for ranking, X_c, (_, y_tr, X_va, y_va) in zip(ranks, candidates, fold_data):
            top_k = ranking[ranking <= k].index
            noise_kept += NOISE in top_k
            model = clone(check_model).fit(X_c[top_k], y_tr)
            f1s.append(f1_score(y_va, model.predict(X_va[top_k])))
        f1_by_k.append(np.mean(f1s))
        se_by_k.append(np.std(f1s, ddof=1) / np.sqrt(len(folds)))
        noise_by_k.append(noise_kept)
    best = int(np.argmax(f1_by_k))
    rows.append({"Tree": name,
                 "Best k": k_values[best],
                 "Best F1 mean": f1_by_k[best],
                 "Best F1 SE": se_by_k[best],
                 "Most folds keeping random_noise (any k)": max(noise_by_k)})

display(pd.DataFrame(rows).set_index("Tree").round(4))