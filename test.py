#======================================================================#
#                                                                      #
# 'micro':                                                             #
#       Calculate metrics globally by counting the total true          #
#       positives, false negatives and false positives.                #
#                                                                      #
# 'macro':                                                             # 
#       Calculate metrics for each label, and find their unweighted    #
#       mean. This does not take label imbalance into account.         #
#                                                                      #
# 'weighted':                                                          # 
#       Calculate metrics for each label, and find their average       #
#       weighted by support (the number of true instances for each     #
#       label). This alters ‘macro’ to account for label imbalance;    #
#       it can result in an F-score that is not between precision      #
#       and recall.                                                    #
#                                                                      #
# 'samples':                                                           #
#       Calculate metrics for each instance, and find their average    #
#       (only meaningful for multilabel classification where this      #
#       differs from accuracy_score).                                  #
#                                                                      #
#======================================================================#

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.metrics import (roc_auc_score, 
                             precision_recall_curve,
                             roc_curve, 
                             average_precision_score,
                             auc,
                             RocCurveDisplay)





"""
CASO 1
    todas as classes das instâncias de teste são zero
    todas as classes das predições também são zero
"""

true = pd.read_csv("true_0.csv")
pred = pd.read_csv("pred_0.csv")

# número total de instâncias
n_rows_true = len(true)
n_rows_pred = len(pred)

# vetores da primeira classe
true_c = true.iloc[:, :1]
pred_c = pred.iloc[:, :1]

# contando o total de uns e zeros no true
totals = {
    'zeros': (true == 0).sum(),
    'ones': (true == 1).sum()
}
countTrue = pd.DataFrame(totals)
print(countTrue)


res = countTrue.loc['Label1']


# se true é tudo 1 e o modelo previu tudo 1 então acertou
# se true é tudo 0 e o modelo previu tudo 0 então acertou

# se true é tudo 1 e o modelo previu tudo 0 então errou
# se true é tudo 0 e o modelo previu tudo 1 então errou

# verificando se é tudo 0 no true
if (countTrue['zeros'] == n_rows_true).all():
    allZero = 1

# verificando se é tudo 1 no true
if (countTrue['ones'] == n_rows_true).all():
    allOne = 1

if(true == pred).all():
    curve = 1 


# --------------------------------------- #
#                ROC AUC                  #
# --------------------------------------- #


""" 
calculando para a primeira classe
    /home/cissagatto/miniforge3/envs/ELCC/lib/python3.10/
    site-packages/sklearn/metrics/_ranking.py:1201: 
    UndefinedMetricWarning: No positive samples 
    in y_true, true positive value should be meaningless
    warnings.warn(
    fpr = array([0., 1.])
    tpr = array([nan, nan])
    thresholds = array([inf,  0.])
"""
fpr, tpr, thresholds = metrics.roc_curve(true_c.values,
                                         pred_c.values)

""" NAN """
metrics.auc(fpr, tpr)


"""
/home/cissagatto/miniforge3/envs/ELCC/lib/python3.10
/site-packages/sklearn/metrics/_ranking.py:424: 
UndefinedMetricWarning: Only one class is present 
in y_true. ROC AUC score is not defined in that case.
  warnings.warn( nan
"""
roc_auc_score(true, pred, average='macro')


"""
/home/cissagatto/miniforge3/envs/ELCC/lib/python3.10/
site-packages/sklearn/metrics/_ranking.py:424: 
UndefinedMetricWarning: Only one class is present 
in y_true. ROC AUC score is not defined in that case.
  warnings.warn( nan
>>> 
"""
roc_auc_score(true, pred, average='micro')


"""
0
"""
roc_auc_score(true, pred, average='weighted')


"""
/home/cissagatto/miniforge3/envs/ELCC/lib/python3.10/
site-packages/sklearn/metrics/_ranking.py:424: 
UndefinedMetricWarning: Only one class is present 
in y_true. ROC AUC score is not defined in that case.
  warnings.warn(nan
"""
roc_auc_score(true, pred, average='samples')


"""
MACRO AVERAGED
"""
fpr_dict = {}
tpr_dict = {}
macro_auc = []

for col in true.columns:
    # col = 'Label1'
    y_true = true[col].values
    y_pred = pred[col].values

    if len(np.unique(y_true)) < 2:
        if np.all(y_true == 0) and np.all(y_pred == 0):
            fpr_dict[col] = np.array([0, 1])
            tpr_dict[col] = np.array([0, 1])
            auc = 1
            print(f"{col}: tudo 0 e previsto tudo 0 → curva perfeita (AUC=1)")
        elif np.all(y_true == 1) and np.all(y_pred == 1):
            fpr_dict[col] = np.array([0, 1])
            tpr_dict[col] = np.array([0, 1])
            auc = 1
            print(f"{col}: tudo 1 e previsto tudo 1 → curva perfeita (AUC=1)")
        elif np.all(y_true == 0) and np.all(y_pred == 1):
            fpr_dict[col] = np.array([0, 1])
            tpr_dict[col] = np.array([1, 1])
            auc = 0
            print(f"{col}: tudo 0 mas previsto tudo 1 → curva invertida (AUC=0)")
        elif np.all(y_true == 1) and np.all(y_pred == 0):
            fpr_dict[col] = np.array([0, 1])
            tpr_dict[col] = np.array([0, 0])
            auc = 0
            print(f"{col}: tudo 1 mas previsto tudo 0 → curva invertida (AUC=0)")
        else:
            # Caso indefinido
            fpr_dict[col] = np.array([0, 1])
            tpr_dict[col] = np.array([0, 0])
            auc = 0
            print(f"{col}: nenhum dos casos anteriores")
    else:
        fpr, tpr, _ = metrics.roc_curve(y_true, y_pred)
        fpr_dict[col] = fpr
        tpr_dict[col] = tpr
        print(f"{col}: classe normal.")
    macro_auc.append(auc)

# média direta
macro_auc = np.average(macro_auc)

print(fpr_dict)
print(tpr_dict)

# média igual ao que ta no sckit learn
all_fpr = np.linspace(0, 1, 100)
mean_tpr = np.zeros_like(all_fpr)

for col in fpr_dict:
    mean_tpr += np.interp(all_fpr, fpr_dict[col], tpr_dict[col])
    
print(mean_tpr)

mean_tpr /= len(fpr_dict)
auc_macro = metrics.auc(all_fpr, mean_tpr)
print(f"AUC macro (com tratamento de classes degeneradas): {auc_macro:.4f}")


"""
MICRO AVERAGED
"""


"""
CASO 2
    todas as classes das instâncias de teste são zero
    as predições são zero e um
"""

true = pd.read_csv("/home/cissagatto/AuprcRoc/data-fake/true_1.csv")
pred = pd.read_csv("/home/cissagatto/AuprcRoc/data-fake/pred_5.csv")

# número total de instâncias
n_rows_true = len(true)
n_rows_pred = len(pred)

# vetores da primeira classe
true_c = true.iloc[:, :1]
pred_c = pred.iloc[:, :1]

# contando o total de uns e zeros no true
totals = {
    'zeros': (true == 0).sum(),
    'ones': (true == 1).sum()
}
countTrue = pd.DataFrame(totals)
print(countTrue)


# contando o total de uns e zeros no true
totals = {
    'zeros': (pred == 0).sum(),
    'ones': (pred == 1).sum()
}
countPred = pd.DataFrame(totals)
print(countPred)


fpr, tpr, thresholds = roc_curve(true_c, pred_c)
fpr
tpr
thresholds
metrics.auc(fpr, tpr)
roc_auc_score(true, pred, average='micro')
roc_auc_score(true, pred, average='macro')
roc_auc_score(true, pred, average='samples')
roc_auc_score(true, pred, average='weighted')

np.all(true == 0) and np.any(pred == 0) and np.any(y_pred == 1)


pred == 0

true == 0

n_true_unique = len(np.unique(true))
n_pred_unique = len(np.unique(pred))

fpr_dict_macro = {}
tpr_dict_macro = {}
macro_auc_df = []

for col in true.columns:
    # col = 'Label1'
    y_true = true[col].values
    y_pred = pred[col].values
    if (n_true_unique < 2) and (n_pred_unique < 2):        
        if np.all(y_true == 0) and np.all(y_pred == 0):
            fpr_dict_macro[col] = np.array([0.0, 1.0])
            tpr_dict_macro[col] = np.array([0.0, 1.0])
            auc = 1.0
            print(f"{col}: True == 0 and PRED == 0 --> AUC = 1")
        elif np.all(y_true == 1) and np.all(y_pred == 1):
            fpr_dict_macro[col] = np.array([0.0, 1.0])
            tpr_dict_macro[col] = np.array([0.0, 1.0])
            auc = 1.0
            print(f"{col}: True == 1 and PRED == 1 --> AUC = 1")
        elif np.all(y_true == 0) and np.all(y_pred == 1):
            fpr_dict_macro[col] = np.array([0.0, 1.0])
            tpr_dict_macro[col] = np.array([1.0, 1.0])
            auc = 0.0
            print(f"{col}: True = 0 and PRED = 1 --> AUC = 0")
        elif np.all(y_true == 1) and np.all(y_pred == 0):
            fpr_dict_macro[col] = np.array([0.0, 1.0])
            tpr_dict_macro[col] = np.array([0.0, 0.0])
            auc = 0.0
            print(f"{col}: True = 1 and PRED = 0 --> AUC = 0")
        else:
            # Caso indefinido
            fpr_dict_macro[col] = np.array([0.0, 1.0])
            tpr_dict_macro[col] = np.array([0.0, 0.0])
            auc = 0.0
            print(f"{col}: Other cases")
    else:
        fpr, tpr, _ = metrics.roc_curve(y_true, y_pred).astype(float)
        fpr_dict_macro[col] = fpr
        tpr_dict_macro[col] = tpr
        print(f"{col}: Normal case")
    macro_auc_df.append(auc)


# --------------------------------------- #
#                AURPC                    #
# --------------------------------------- #


# https://scikit-learn.org/stable/modules/model_evaluation.html#precision-recall-f-measure-metrics

# https://scikit-learn.org/stable/auto_examples/model_selection/plot_precision_recall.html#sphx-glr-auto-examples-model-selection-plot-precision-recall-py

# Note that the precision_recall_curve function is 
# restricted to the binary case. The average_precision_score 
# function supports multiclass and multilabel formats 
# by computing each class score in a One-vs-the-rest (OvR) 
# fashion and averaging them or not depending of its 
# average argument value.



"""
calculando apenas para a primeira classe
    /home/cissagatto/miniforge3/envs/ELCC/lib/python3.10/
    site-packages/sklearn/metrics/_ranking.py:1046: 
    UserWarning: No positive class found in y_true, 
    recall is set to one for all thresholds.
    warnings.warn(
    precision = array([0., 1.])
    recall = array([1., 0.])
    thresholds = array([0])
"""
precision, recall, thresholds = precision_recall_curve(true_c.values, 
                                                       pred_c.values)

"""
    /home/cissagatto/miniforge3/envs/ELCC/lib/python3.10/
    site-packages/sklearn/metrics/_ranking.py:1046: 
    UserWarning: No positive class found in y_true, 
    recall is set to one for all thresholds.
    warnings.warn( 0.0
"""
average_precision_score(true, pred, average='macro')


"""
    /home/cissagatto/miniforge3/envs/ELCC/lib/python3.10/
    site-packages/sklearn/metrics/_ranking.py:1046:
    UserWarning: No positive class found in y_true, 
    recall is set to one for all thresholds.
    warnings.warn0.0
"""
average_precision_score(true, pred, average='micro')


""" 0 """
average_precision_score(true, pred, average='weighted')



"""
    /home/cissagatto/miniforge3/envs/ELCC/lib/python3.10/
    site-packages/sklearn/metrics/_ranking.py:1046: 
    UserWarning: No positive class found in y_true, 
    recall is set to one for all thresholds.
    warnings.warn(0.0
"""
average_precision_score(true, pred, average='samples')