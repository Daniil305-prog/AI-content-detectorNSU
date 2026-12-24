"""
Оценка сохранённой модели потока 1 (models\\stream1.joblib).

    python evaluate.py                      # отложенная часть CoAT + сквозная проверка на 2000 примерах
    python evaluate.py --e2e 0              # без сквозной проверки (только быстрая оценка по кэшу признаков)
    python evaluate.py --e2e 5000           # сквозная проверка на 5000 примерах
    python evaluate.py --data "..\\data\\emails_labeled.csv"     # любой свой размеченный файл (text + label)

Режимы:
  1) «отложенная часть CoAT»: воспроизводится тот же разбиение 80/20, что в `train.py fit`
     (random_state=42, stratify), и оценка идёт ТОЛЬКО на 20%, которых модель при обучении не видела;
  2) «сквозная проверка»: сырой текст -> spaCy -> predict.py (ровно тот путь, по которому модель будет
     работать в продукте). Результат должен совпасть с режимом 1; если нет — рассогласование обучения и
     инференса (баг);
  3) `--data`: свой файл с метками (например, размеченные письма) — оценка целиком, через predict.py.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

import train as T
from calibration import load_joblib
from feature_extractor import FEATURE_VERSION, rare_ratio

LEN_BINS = [0, 8, 15, 25, 50, 10 ** 9]
LEN_LABELS = ["<8", "8-14", "15-24", "25-49", "50+"]


# ------------------------------------------------------------------ загрузка и предсказания
def load_bundle(path: str) -> dict:
    if not os.path.exists(path):
        raise SystemExit(f"Не найдена модель: {path}\nСначала: python train.py fit --features full30+new --model xgb")
    b = load_joblib(path)
    if b.get("feature_version") != FEATURE_VERSION:
        raise SystemExit(f"Версия признаков модели ({b.get('feature_version')}) != {FEATURE_VERSION}. Переобучите модель.")
    print(f"Модель: {path}  (набор признаков: {b.get('feature_set')}, {len(b['features'])} признаков)")
    return b


def heldout_part(df: pd.DataFrame) -> pd.DataFrame:
    """Тот же внешний сплит, что в train.fit_final (20% тест)."""
    _, te = train_test_split(df, test_size=0.2, random_state=T.SEED, stratify=df["label"])
    return te


def predict_from_features(bundle: dict, part: pd.DataFrame) -> np.ndarray:
    """Калиброванные вероятности по уже посчитанным признакам (быстро, без spaCy)."""
    part = part.copy()
    part["rare_ratio"] = rare_ratio(part["lemmas"].tolist(), bundle["doc_freq"], in_corpus=False)
    X = T.build_X(part, bundle["features"])
    return bundle["calibrator"].transform(bundle["model"].predict_proba(X)[:, 1])


def predict_e2e(model_path: str, texts, batch: int = 256) -> np.ndarray:
    """Сквозной путь продукта: сырой текст -> predict.py."""
    from predict import AITextDetectorStream1
    det = AITextDetectorStream1(model_path)
    out = []
    for i in range(0, len(texts), batch):
        res = det.predict_batch(list(texts[i:i + batch]))
        out += [r["ai_probability"] / 100 for r in res]
        print(f"  сквозной прогон: {min(i + batch, len(texts))}/{len(texts)}", end="\r")
    print()
    return np.array(out)


# ------------------------------------------------------------------ метрики
def tpr_at_fpr(y, p, target):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(target, fpr, tpr))


def bootstrap_ci(y, p, fn, B=200, seed=0):
    rng = np.random.RandomState(seed)
    vals = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            vals.append(fn(y[i], p[i]))
    return np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)


def acc_fn(y, p, thr=0.5):
    return float(((p >= thr).astype(int) == y).mean())


def report(y, p, n_words=None, title=""):
    y, p = np.asarray(y).astype(int), np.asarray(p, dtype=float)
    pred = (p >= 0.5).astype(int)
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    print(f"Примеров: {len(y)}   доля ИИ в выборке: {y.mean():.3f}   (угадывание = 0.500)")
    if len(np.unique(y)) < 2:
        print("В выборке один класс — AUC и часть метрик не определены.")
    acc = acc_fn(y, p)
    lo, hi = bootstrap_ci(y, p, acc_fn)
    print(f"\nAccuracy (порог 0.5):   {acc:.4f}   95% ДИ [{lo:.4f}; {hi:.4f}]")
    tpr_ = (pred[y == 1] == 1).mean() if (y == 1).any() else np.nan
    tnr_ = (pred[y == 0] == 0).mean() if (y == 0).any() else np.nan
    print(f"Balanced accuracy:      {(tpr_ + tnr_) / 2:.4f}")
    if len(np.unique(y)) > 1:
        auc = roc_auc_score(y, p)
        alo, ahi = bootstrap_ci(y, p, roc_auc_score)
        print(f"ROC-AUC:                {auc:.4f}   95% ДИ [{alo:.4f}; {ahi:.4f}]")
        print(f"PR-AUC (AP):            {average_precision_score(y, p):.4f}")
        print(f"Ловит ИИ при 1% ложных срабатываний на людях: {tpr_at_fpr(y, p, 0.01):.3f}")
        print(f"Ловит ИИ при 5% ложных срабатываний на людях: {tpr_at_fpr(y, p, 0.05):.3f}")

    cm = confusion_matrix(y, pred, labels=[0, 1])
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    print("\nМатрица ошибок (строки — истина, столбцы — предсказание):")
    print(pd.DataFrame(cm, index=["человек", "ИИ"], columns=["pred человек", "pred ИИ"]).to_string())
    print(f"\n          precision  recall   f1")
    print(f"человек     {pr[0]:.3f}    {rc[0]:.3f}   {f1[0]:.3f}")
    print(f"ИИ          {pr[1]:.3f}    {rc[1]:.3f}   {f1[1]:.3f}")
    print(f"Человека приняли за ИИ (ложные срабатывания): {cm[0, 1] / max(cm[0].sum(), 1):.1%}")
    print(f"ИИ приняли за человека (пропуски):            {cm[1, 0] / max(cm[1].sum(), 1):.1%}")

    print("\nПорог решения:")
    rows = []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        pr_ = (p >= thr).astype(int)
        rows.append({"порог": thr, "accuracy": round(acc_fn(y, p, thr), 4),
                     "ловит ИИ (TPR)": round(float((pr_[y == 1] == 1).mean()), 3) if (y == 1).any() else np.nan,
                     "ложные (FPR)": round(float((pr_[y == 0] == 1).mean()), 3) if (y == 0).any() else np.nan})
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nПо уверенности модели (калибровка: средний p должен быть близок к реальной доле ИИ):")
    band = pd.cut(p, [0, .2, .4, .6, .8, 1.0001], right=False,
                  labels=["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"])
    rows = []
    for b in band.categories:
        m = (band == b)
        if m.sum():
            rows.append({"оценка p": b, "n": int(m.sum()), "доля выборки": round(m.mean(), 3),
                         "средний p": round(float(p[m].mean()), 3), "реальная доля ИИ": round(float(y[m].mean()), 3),
                         "accuracy": round(acc_fn(y[m], p[m]), 3)})
    print(pd.DataFrame(rows).to_string(index=False))
    for lo_, hi_ in ((0.2, 0.8), (0.3, 0.7)):
        m = (p < lo_) | (p >= hi_)
        if m.sum():
            print(f"Если отвечать только при p<{lo_:.0%} или p≥{hi_:.0%}: охват {m.mean():.1%}, accuracy {acc_fn(y[m], p[m]):.3f}")

    if n_words is not None:
        print("\nПо длине текста:")
        nb = pd.cut(pd.Series(np.asarray(n_words, dtype=float)), LEN_BINS, labels=LEN_LABELS, right=False)
        rows = []
        for lab in LEN_LABELS:
            m = (nb == lab).values
            if m.sum() > 30:
                rows.append({"слов": lab, "n": int(m.sum()), "доля ИИ": round(float(y[m].mean()), 3),
                             "accuracy": round(acc_fn(y[m], p[m]), 3),
                             "AUC": round(roc_auc_score(y[m], p[m]), 3) if len(np.unique(y[m])) > 1 else np.nan})
        print(pd.DataFrame(rows).to_string(index=False))
        print("(Если AUC внутри корзин заметно ниже общего — часть успеха даёт длина текста.)")


# ------------------------------------------------------------------ основной сценарий
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=T.BUNDLE_PATH)
    ap.add_argument("--data", help="свой размеченный файл (text + label); тогда оценивается весь файл")
    ap.add_argument("--encoding", default="utf-8-sig")
    ap.add_argument("--delimiter", default=",")
    ap.add_argument("--limit", type=int, default=0, help="для --data: оценить только N случайных строк")
    ap.add_argument("--e2e", type=int, default=2000,
                    help="сколько примеров прогнать сквозным путём (0 — пропустить; -1 — все)")
    args = ap.parse_args()

    bundle = load_bundle(args.model)
    os.makedirs(str(T.ROOT / "data"), exist_ok=True)
    pred_path = str(T.ROOT / "data" / "eval_predictions.csv")

    if args.data:
        raw = T.load_raw(args.data, args.encoding, args.delimiter)
        if args.limit and args.limit < len(raw):
            raw = raw.sample(args.limit, random_state=T.SEED).reset_index(drop=True)
        p = predict_e2e(args.model, raw["text"].tolist())
        report(raw["label"].values, p, raw["text"].str.split().str.len().values,
               f"СВОЙ ФАЙЛ: {os.path.basename(args.data)}")
        pd.DataFrame({"id": raw["id"], "label": raw["label"], "p_ai": p}).to_csv(pred_path, index=False)
        print(f"\nПредсказания сохранены: {pred_path}")
        return

    raw = T.load_raw(T.RAW_PATH)
    T.TRUST_CACHE = True   # оценка не должна молча пересчитывать признаки (~20 минут)
    df = T.get_features(raw).reset_index(drop=True)
    assert (df["id"].astype(str).values == raw["id"].astype(str).values).all(), "порядок строк не совпал"
    df["text"] = raw["text"].values
    te = heldout_part(df)
    p = predict_from_features(bundle, te)
    report(te["label"].values, p, te["n_words"].values,
           "ОТЛОЖЕННАЯ ЧАСТЬ CoAT (20% данных, модель их при обучении не видела)")
    pd.DataFrame({"id": te["id"].values, "label": te["label"].values, "p_ai": p,
                  "n_words": te["n_words"].values}).to_csv(pred_path, index=False)

    if args.e2e != 0:
        sub = te if args.e2e < 0 or args.e2e >= len(te) else te.sample(args.e2e, random_state=T.SEED)
        print(f"\n--- Сквозная проверка (сырой текст -> predict.py), {len(sub)} примеров ---")
        p_cache = predict_from_features(bundle, sub)
        p_e2e = predict_e2e(args.model, sub["text"].tolist())
        d = np.abs(p_cache - p_e2e)
        print(f"Расхождение с быстрым режимом: макс |Δp| = {d.max():.6f}, строк с |Δp|>0.01: {(d > 0.01).mean():.2%}")
        if d.max() < 1e-3:
            print("OK: путь инференса совпадает с обучением.")
        else:
            print("ВНИМАНИЕ: сквозной путь даёт другие числа — рассогласование обучения и инференса. "
                  "Пришлите этот вывод, это баг.")
        report(sub["label"].values, p_e2e, sub["n_words"].values, "СКВОЗНОЙ ПУТЬ (как в продукте), та же отложенная часть")
    print(f"\nПредсказания сохранены: {pred_path}")


if __name__ == "__main__":
    main()
