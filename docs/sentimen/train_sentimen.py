"""Train & compare TF-IDF + LogisticRegression vs TF-IDF + LinearSVC on SmSA (IndoNLU).
Model selection: grid search on the official *valid* split (macro F1), report on the untouched *test* split.
Run: python train.py   (needs data/{train,valid,test}.tsv, see README.md)
"""
import json, itertools, time
import joblib, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import f1_score, classification_report, confusion_matrix

SEED = 42
LABELS = ["negative", "neutral", "positive"]

def load(name):
    d = pd.read_csv(f"data/{name}.tsv", sep="\t", header=None, names=["text", "label"])
    d = d.dropna()
    d = d[d.text.str.strip() != ""]
    return d.reset_index(drop=True)

tr, va, te = load("train"), load("valid"), load("test")
print("N train/valid/test:", len(tr), len(va), len(te))

tfidf_grid = {"ngram_range": [(1, 1), (1, 2)], "min_df": [1, 2]}
clf_grid = {"C": [0.1, 1, 10], "class_weight": [None, "balanced"]}
models = {
    "TF-IDF + LogisticRegression": lambda **kw: LogisticRegression(max_iter=3000, random_state=SEED, **kw),
    "TF-IDF + LinearSVC": lambda **kw: LinearSVC(random_state=SEED, **kw),
}

def make(model_fn, ng, mdf, C, cw):
    return Pipeline([("tfidf", TfidfVectorizer(ngram_range=ng, min_df=mdf, sublinear_tf=True)),
                     ("clf", model_fn(C=C, class_weight=cw))])

summary, best_pipes = {}, {}
for name, fn in models.items():
    t0 = time.time(); rows = []
    for ng, mdf, C, cw in itertools.product(tfidf_grid["ngram_range"], tfidf_grid["min_df"], clf_grid["C"], clf_grid["class_weight"]):
        p = make(fn, ng, mdf, C, cw).fit(tr.text, tr.label)
        f1 = f1_score(va.label, p.predict(va.text), average="macro", labels=LABELS)
        rows.append(((ng, mdf, C, cw), f1))
    (ng, mdf, C, cw), vf1 = max(rows, key=lambda r: r[1])
    pipe = make(fn, ng, mdf, C, cw).fit(tr.text, tr.label)
    pred = pipe.predict(te.text)
    rep = classification_report(te.label, pred, labels=LABELS, digits=3, output_dict=True, zero_division=0)
    cm = confusion_matrix(te.label, pred, labels=LABELS)
    # extra view: only positive/negative test rows, neutral predictions counted as errors
    m = te.label != "neutral"
    f1_pn = f1_score(te.label[m], pred[m], labels=["negative", "positive"], average="macro")
    summary[name] = {
        "best_params": {"ngram_range": list(ng), "min_df": mdf, "C": C, "class_weight": cw},
        "valid_macro_f1": vf1,
        "test_macro_f1": f1_score(te.label, pred, average="macro", labels=LABELS),
        "test_accuracy": float((pred == te.label).mean()),
        "test_macro_f1_posneg_rows_only": f1_pn,
        "test_report": rep, "test_confusion_matrix": cm.tolist(), "labels": LABELS,
        "grid_size": len(rows), "seconds": round(time.time() - t0, 1),
    }
    best_pipes[name] = pipe
    print(f"{name}: valid macroF1={vf1:.4f}  test macroF1={summary[name]['test_macro_f1']:.4f}  best={summary[name]['best_params']}")

chosen = max(summary, key=lambda k: summary[k]["valid_macro_f1"])
summary["_chosen_by_valid_macro_f1"] = chosen
print("Chosen:", chosen)
joblib.dump({"pipeline": best_pipes[chosen], "labels": LABELS, "model_name": chosen}, "model/sentimen_nailpalace.joblib")
json.dump(summary, open("results/metrics.json", "w"), indent=2, ensure_ascii=False)
