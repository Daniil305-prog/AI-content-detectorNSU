"""
Эксперимент 2: пытаемся поднять качество потока 1.

    python experiment2.py --sample 5000      # быстрая проверка
    python experiment2.py                    # полный прогон (десятки минут)
    python experiment2.py --quick            # меньше конфигураций XGBoost
    python experiment2.py --data "..\\data\\case1\\file.csv"

Этапы (одинаковый сплит train/test, одни и те же метрики):
  A0  базовые признаки (full30+new), XGBoost с прежними параметрами     <- точка отсчёта
  A1  те же признаки, XGBoost с подбором параметров (пункт 1)
  B   + поверхностные признаки (пункт 2)
  N   только символьные и словные n-граммы (TF-IDF + логрегрессия) (пункт 3)
  C   B + предсказания n-грамм как признаки (стэкинг, out-of-fold)  (пункт 3)
Плюс: AUC в корзинах по длине (проверка «не учим ли мы длину») и важность признаков.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

import train as T
from surface_features import SURFACE_FEATURES, SURFACE_VERSION, surface_frame

SEED = T.SEED

BASE_PARAMS = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                   colsample_bytree=0.8, min_child_weight=5)
GRID = {
    "d4":  dict(n_estimators=1500, max_depth=4, learning_rate=0.08, subsample=0.8,
                colsample_bytree=0.8, min_child_weight=3),
    "d6":  dict(n_estimators=2000, max_depth=6, learning_rate=0.05, subsample=0.8,
                colsample_bytree=0.7, min_child_weight=3),
    "d8":  dict(n_estimators=3000, max_depth=8, learning_rate=0.03, subsample=0.8,
                colsample_bytree=0.6, min_child_weight=3),
    "d6r": dict(n_estimators=3000, max_depth=6, learning_rate=0.03, subsample=0.8,
                colsample_bytree=0.5, min_child_weight=5, reg_lambda=5),
    "d10": dict(n_estimators=4000, max_depth=10, learning_rate=0.02, subsample=0.7,
                colsample_bytree=0.5, min_child_weight=5, reg_lambda=10),
}
QUICK_GRID = ("d6", "d8")
LEN_BINS = [0, 8, 15, 25, 50, 10 ** 9]
LEN_LABELS = ["<8", "8-14", "15-24", "25-49", "50+"]


# ---------------------------------------------------------------- данные
def get_surface(raw: pd.DataFrame, cache_path: str, use_cache: bool) -> pd.DataFrame:
    if use_cache and os.path.exists(cache_path):
        newest = max(os.path.getmtime(T.RAW_PATH), os.path.getmtime(os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "surface_features.py")))
        if os.path.getmtime(cache_path) > newest:
            cached = pd.read_csv(cache_path)
            if len(cached) == len(raw):
                print(f"Использую кэш поверхностных признаков: {cache_path}")
                return cached
    print("Считаю поверхностные признаки...")
    t0 = time.time()
    surf = surface_frame(raw["text"].tolist())
    print(f"  готово за {time.time() - t0:.0f} c")
    if use_cache:
        surf.to_csv(cache_path, index=False)
    return surf


# ---------------------------------------------------------------- XGBoost
def run_xgb(params, Xtr, ytr, Xva, yva, Xte):
    import xgboost as xgb  # ленивый импорт
    model = xgb.XGBClassifier(**params, tree_method="hist", eval_metric="auc",
                              early_stopping_rounds=50, random_state=SEED, n_jobs=-1)
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
    return model, model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]


def evaluate(name, y_te, p_te, store, extra=None):
    m = T.metrics(y_te, p_te)
    store.append({"stage": name, **m, **(extra or {})})
    print(f"  [{name}] AUC={m['auc']:.4f}  TPR@5%FPR={m['tpr@5%fpr']:.3f}  "
          f"acc={m['acc']:.4f}  F1={m['f1_macro']:.4f}")
    return m


# ---------------------------------------------------------------- n-граммы
def ngram_oof(texts_tr, y_tr, texts_te, kind: str, n_splits: int = 5, max_features: int = 300_000):
    """Out-of-fold предсказания для train + предсказания для test. Словарь/IDF — только по train."""
    if kind == "char":
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5,
                              max_features=max_features, sublinear_tf=True,
                              lowercase=False, dtype=np.float32)
        C = 2.0
    else:
        vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3,
                              max_features=max_features, sublinear_tf=True, lowercase=True,
                              token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
        C = 4.0
    t0 = time.time()
    Xtr = vec.fit_transform(texts_tr)
    Xte = vec.transform(texts_te)
    print(f"  [{kind}] матрица {Xtr.shape}, векторизация {time.time() - t0:.0f} c")
    oof = np.zeros(Xtr.shape[0])
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=SEED)
    for k, (a, b) in enumerate(skf.split(Xtr, y_tr), 1):
        clf = LogisticRegression(solver="liblinear", C=C).fit(Xtr[a], y_tr[a])
        oof[b] = clf.predict_proba(Xtr[b])[:, 1]
        print(f"  [{kind}] фолд {k}/{n_splits}", end="\r")
    clf = LogisticRegression(solver="liblinear", C=C).fit(Xtr, y_tr)
    print(f"  [{kind}] готово за {time.time() - t0:.0f} c           ")
    return oof, clf.predict_proba(Xte)[:, 1]


# ---------------------------------------------------------------- длина
def auc_by_length(te: pd.DataFrame, preds: dict) -> pd.DataFrame:
    bucket = pd.cut(te["n_words"], bins=LEN_BINS,
                    labels=LEN_LABELS, right=False)
    rows = []
    for lab in LEN_LABELS:
        mask = (bucket == lab).values
        y = te["label"].values[mask]
        row = {"words": lab, "n_test": int(mask.sum()),
               "share_ai": round(float(y.mean()), 3) if mask.sum() else np.nan}
        for name, p in preds.items():
            row[name] = T.metrics(y, p[mask])[
                "auc"] if mask.sum() > 50 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- основной сценарий
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--encoding", default="utf-8-sig")
    ap.add_argument("--delimiter", default=",")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--quick", action="store_true",
                    help="подбор XGBoost только по 2 конфигурациям")
    ap.add_argument("--no-ngrams", action="store_true",
                    help="пропустить этапы N и C (экономия памяти)")
    args = ap.parse_args()

    if args.data:
        stem = os.path.splitext(os.path.basename(args.data))[0]
        T.RAW_PATH = args.data
        T.CACHE_PATH = str(T.ROOT / "data" /
                           f"features_{T.FEATURE_VERSION}_{stem}.csv")
    else:
        stem = "train"
    surf_cache = str(T.ROOT / "data" / f"surface_{SURFACE_VERSION}_{stem}.csv")
    out_path = str(T.ROOT / "data" / f"experiment2_results_{stem}.csv")

    raw = T.load_raw(T.RAW_PATH, args.encoding, args.delimiter)
    sampled = bool(args.sample and args.sample < len(raw))
    if sampled:
        raw = raw.sample(args.sample, random_state=SEED).reset_index(drop=True)
    feat = T.get_features(raw, force=sampled,
                          save=not sampled).reset_index(drop=True)
    assert (feat["id"].astype(str).values == raw["id"].astype(
        str).values).all(), "порядок строк не совпал"
    surf = get_surface(raw, surf_cache, use_cache=not sampled)
    df = pd.concat([feat, surf.reset_index(drop=True)], axis=1)
    df["text"] = raw["text"].values

    # --- единый сплит
    i_tr, i_te = train_test_split(
        np.arange(len(df)), test_size=0.2, random_state=SEED, stratify=df["label"])
    tr, te = df.iloc[i_tr].reset_index(
        drop=True), df.iloc[i_te].reset_index(drop=True)
    # rare_ratio: корпус только по train
    tr, te, _ = T.prepare_pair(tr, te)
    j_tr, j_va = train_test_split(
        np.arange(len(tr)), test_size=0.12, random_state=SEED, stratify=tr["label"])
    y_tr_all, y_te = tr["label"].values, te["label"].values
    print(
        f"\nTrain: {len(j_tr)} | Val (ранняя остановка): {len(j_va)} | Test: {len(te)}")

    results, test_preds = [], {}
    base_feats = T.FEATURE_SETS["full30+new"]
    plus_feats = base_feats + SURFACE_FEATURES

    def fit_stage(name, feats, params, tr_df=tr, te_df=te):
        Xall, Xte = T.build_X(tr_df, feats), T.build_X(te_df, feats)
        t0 = time.time()
        model, p_va, p_te = run_xgb(
            params, Xall[j_tr], y_tr_all[j_tr], Xall[j_va], y_tr_all[j_va], Xte)
        n_it = getattr(model, "best_iteration", None)
        m = evaluate(name, y_te, p_te, results, {"n_feats": len(feats), "best_iter": n_it,
                                                 "sec": round(time.time() - t0)})
        test_preds[name] = p_te
        return model, p_va, p_te, m

    # --- A0
    print("\n=== A0: базовые признаки, прежние параметры XGBoost ===")
    fit_stage("A0 base/old-params", base_feats, BASE_PARAMS)

    # --- A1: подбор параметров (по AUC на val, не на test)
    print("\n=== A1: подбор параметров XGBoost (выбор по val) ===")
    grid_names = QUICK_GRID if args.quick else tuple(GRID)
    best_name, best_val = None, -1
    Xall_base = T.build_X(tr, base_feats)
    grid_rows = []
    for g in grid_names:
        t0 = time.time()
        model, p_va, _ = run_xgb(GRID[g], Xall_base[j_tr], y_tr_all[j_tr], Xall_base[j_va],
                                 y_tr_all[j_va], T.build_X(te, base_feats)[:5])
        auc_va = T.metrics(y_tr_all[j_va], p_va)["auc"]
        grid_rows.append({"config": g, "val_auc": round(auc_va, 4),
                          "best_iter": getattr(model, "best_iteration", None), "sec": round(time.time() - t0)})
        print(
            f"  {g:5s} val AUC={auc_va:.4f}  iters={grid_rows[-1]['best_iter']}  {grid_rows[-1]['sec']} c")
        if auc_va > best_val:
            best_name, best_val = g, auc_va
    best_params = GRID[best_name]
    print(f"  выбрано: {best_name}")
    fit_stage(f"A1 base/{best_name}", base_feats, best_params)

    # --- B
    print("\n=== B: + поверхностные признаки ===")
    model_b, _, p_b, _ = fit_stage(
        f"B base+surface/{best_name}", plus_feats, best_params)
    final_model, final_feats, final_name = model_b, plus_feats, f"B base+surface/{best_name}"

    # --- N и C
    if not args.no_ngrams:
        print("\n=== N: n-граммы (только текст) ===")
        ng_cols = []
        for kind in ("char", "word"):
            oof, pte = ngram_oof(tr["text"].tolist(),
                                 y_tr_all, te["text"].tolist(), kind)
            tr[f"ng_{kind}"], te[f"ng_{kind}"] = oof, pte
            ng_cols.append(f"ng_{kind}")
            evaluate(f"N {kind}-ngrams", y_te, pte, results)
            test_preds[f"N {kind}-ngrams"] = pte
        both = te[ng_cols].mean(axis=1).values
        evaluate("N char+word avg", y_te, both, results)
        test_preds["N char+word avg"] = both

        print("\n=== C: стэкинг (B + n-граммы как признаки) ===")
        model_c, _, p_c, _ = fit_stage(
            f"C stack/{best_name}", plus_feats + ng_cols, best_params)
        final_model, final_feats, final_name = model_c, plus_feats + \
            ng_cols, f"C stack/{best_name}"

    # --- сводка
    res = pd.DataFrame(results)
    res.to_csv(out_path, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("\n=== СВОДКА (test) ===")
        print(res.round(4).to_string(index=False))
        print("\n=== AUC по длине текста (слов) ===")
        show = {k: v for k, v in test_preds.items()
                if k.startswith(("A1", "B", "C", "N char+word"))}
        print(auc_by_length(te, show).round(3).to_string(index=False))
        imp = pd.Series(final_model.feature_importances_,
                        index=final_feats).sort_values(ascending=False)
        print(f"\n=== Топ-20 признаков финальной модели ({final_name}) ===")
        print(imp.head(20).round(4).to_string())
    print(f"\nСохранено: {out_path}")
    print("\nКак читать:")
    print(" * A1 > A0 -> настройка параметров помогла;  B > A1 -> поверхностные признаки помогли;")
    print(" * C > B  -> n-граммы дают то, чего нет в признаках;  N > всех -> статистику можно оставить вспомогательной;")
    print(" * AUC в корзинах заметно ниже общего -> часть успеха это длина (внутри корзины длина почти одинакова).")


if __name__ == "__main__":
    main()
