"""Home Credit Default Risk - reproducible solution (AUC).
Usage: python solution.py <input_dir> <output_csv>
Only uses provided train.csv / test.csv. All seeds fixed.
"""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

SEED = 42
inp, out = sys.argv[1], sys.argv[2]
train = pd.read_csv(f"{inp}/train.csv"); test = pd.read_csv(f"{inp}/test.csv")
sub = pd.read_csv(f"{inp}/sample_submission.csv")
y = train.TARGET.values
df = pd.concat([train.drop(columns="TARGET"), test], keys=["tr", "te"])

def fe(d):
    d = d.copy()
    d["DAYS_EMPLOYED_ANOM"] = (d.DAYS_EMPLOYED == 365243).astype(int)
    d.loc[d.DAYS_EMPLOYED == 365243, "DAYS_EMPLOYED"] = np.nan
    d.loc[d.OWN_CAR_AGE >= 60, "OWN_CAR_AGE"] = np.nan
    d["AGE"] = -d.DAYS_BIRTH / 365
    d["CREDIT_INCOME"] = d.AMT_CREDIT / d.AMT_INCOME_TOTAL
    d["ANNUITY_INCOME"] = d.AMT_ANNUITY / d.AMT_INCOME_TOTAL
    d["CREDIT_TERM"] = d.AMT_ANNUITY / d.AMT_CREDIT
    d["CREDIT_GOODS"] = d.AMT_CREDIT / d.AMT_GOODS_PRICE
    d["GOODS_INCOME"] = d.AMT_GOODS_PRICE / d.AMT_INCOME_TOTAL
    d["EMP_AGE"] = d.DAYS_EMPLOYED / d.DAYS_BIRTH
    d["INCOME_PER_PERSON"] = d.AMT_INCOME_TOTAL / d.CNT_FAM_MEMBERS
    d["INCOME_PER_CHILD"] = d.AMT_INCOME_TOTAL / (d.CNT_CHILDREN + 1)
    d["REG_AGE"] = d.DAYS_REGISTRATION / d.DAYS_BIRTH
    d["ID_AGE"] = d.DAYS_ID_PUBLISH / d.DAYS_BIRTH
    d["PHONE_AGE"] = d.DAYS_LAST_PHONE_CHANGE / d.DAYS_BIRTH
    d["CAR_AGE_RATIO"] = d.OWN_CAR_AGE / d.AGE
    ext = d[["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]]
    d["EXT_MEAN"] = ext.mean(axis=1); d["EXT_MIN"] = ext.min(axis=1)
    d["EXT_MAX"] = ext.max(axis=1); d["EXT_STD"] = ext.std(axis=1)
    d["EXT_PROD"] = ext.prod(axis=1, min_count=3)
    d["EXT_W"] = (d.EXT_SOURCE_1 * 2 + d.EXT_SOURCE_2 * 3 + d.EXT_SOURCE_3 * 4)
    d["EXT_NA"] = ext.isna().sum(axis=1)
    d["EXT2_x_3"] = d.EXT_SOURCE_2 * d.EXT_SOURCE_3
    d["EXT_AGE"] = d.EXT_MEAN * d.AGE
    d["EXT_CREDIT_TERM"] = d.EXT_MEAN * d.CREDIT_TERM
    bur = [c for c in d.columns if c.startswith("AMT_REQ_CREDIT_BUREAU")]
    d["BUREAU_SUM"] = d[bur].sum(axis=1, min_count=1)
    d["BUREAU_NA"] = d[bur].isna().all(axis=1).astype(int)
    cats = [c for c in d.columns if d[c].dtype == object or str(d[c].dtype) in ("str", "string", "category")]
    for c in cats:
        d[c] = d[c].astype("category")
    # count encodings (computed on train+test features only, no target)
    for c in cats:
        d[c + "_CNT"] = d[c].map(d[c].value_counts()).astype(float)
    # group stats of EXT_MEAN / income per organisation & occupation
    for g in ["ORGANIZATION_TYPE", "OCCUPATION_TYPE", "NAME_EDUCATION_TYPE"]:
        d[f"INC_VS_{g}"] = d.AMT_INCOME_TOTAL / d.groupby(g, observed=True).AMT_INCOME_TOTAL.transform("median")
        d[f"EXT_VS_{g}"] = d.EXT_MEAN - d.groupby(g, observed=True).EXT_MEAN.transform("mean")
    d = d.drop(columns=["SK_ID_CURR"])
    return d.replace([np.inf, -np.inf], np.nan)

X = fe(df)
Xtr, Xte = X.loc["tr"].reset_index(drop=True), X.loc["te"].reset_index(drop=True)
cat_mask = [str(t) == "category" for t in Xtr.dtypes]

PARAMS = dict(learning_rate=0.03, max_iter=2000, max_leaf_nodes=15, min_samples_leaf=200,
              l2_regularization=10.0, max_features=0.5, categorical_features=cat_mask,
              early_stopping=True, validation_fraction=0.1, n_iter_no_change=100,
              scoring="roc_auc", random_state=SEED)

skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
oof = np.zeros(len(Xtr)); pred = np.zeros(len(Xte))
seeds = [SEED, SEED + 1]
for s in seeds:
    skf = StratifiedKFold(5, shuffle=True, random_state=s)
    for k, (tr, va) in enumerate(skf.split(Xtr, y)):
        m = HistGradientBoostingClassifier(**{**PARAMS, "random_state": s})
        m.fit(Xtr.iloc[tr], y[tr])
        oof[va] += m.predict_proba(Xtr.iloc[va])[:, 1] / len(seeds)
        pred += m.predict_proba(Xte)[:, 1] / (5 * len(seeds))
        print(f"seed {s} fold {k} auc {roc_auc_score(y[va], m.predict_proba(Xtr.iloc[va])[:,1]):.5f} iters {m.n_iter_}", flush=True)
print("OOF AUC:", roc_auc_score(y, oof))
sub["TARGET"] = pred
sub.to_csv(out, index=False)
print("saved", out, sub.shape)
