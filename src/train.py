"""
Поток 1: эксперимент и обучение.

Эксперимент (сравнить наборы признаков и модели):
    python train.py experiment
    python train.py experiment --meta data/meta.csv --group-col generator

Финальное обучение выбранной конфигурации (с калибровкой вероятностей):
    python train.py fit --features lex_core --model logreg

meta.csv — необязательный файл со столбцами: id, <group-col>. Группа — это то, по чему
нужно проверять обобщение: генератор (GPT/LLaMA/...) или домен/тема. Без неё честную
оценку «на новых моделях» сделать нельзя, будет только случайный сплит.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from calibration import PlattCalibrator
from feature_extractor import (BASE_FEATURES, FEATURE_VERSION, build_doc_freq,
                               detect_language, extract_many, rare_ratio)

# ---------------------- НАСТРОЙКИ ----------------------
# Пути считаются от расположения этого файла, поэтому запускать можно из любой папки.
# Ожидаемая структура:  AI-detector\src\train.py  и  AI-detector\data\train.txt
SRC_DIR = Path(__file__).resolve().parent
ROOT = SRC_DIR.parent
RAW_PATH = str(ROOT / "data" / "train.txt")
CACHE_PATH = str(ROOT / "data" / f"features_{FEATURE_VERSION}.csv")
BUNDLE_PATH = str(ROOT / "models" / "stream1.joblib")
RESULTS_PATH = str(ROOT / "data" / "experiment_results.csv")
GROUPS_PATH = str(ROOT / "data" / "experiment_groups.csv")
SEED = 42
TRUST_CACHE = False   # True — не сверять даты файлов, брать кэш признаков как есть
# ------------------------------------------------------

FEATURE_SETS = {
    # диагностика: если AUC заметно > 0.5 — в данных есть утечка через длину
    "length_only": ["n_chars", "n_words", "n_sents"],
    # «ядро» по статье: лексическое богатство + информационно-теоретические признаки
    "lex_core": ["ttr", "mattr", "lexical_density", "rare_ratio", "compress_ratio", "text_entropy"],
    # ваш исходный набор из 30 признаков
    "full30": BASE_FEATURES,
    # исходные 30 + новые признаки
    "full30+new": BASE_FEATURES + ["mattr", "rare_ratio", "compress_ratio"],
}


# ===================== ЗАГРУЗКА ДАННЫХ =====================
TEXT_COLS = ("text", "sentence", "content", "message", "body", "essay", "review")
LABEL_COLS = ("label", "is_ai", "ai", "generated", "target", "class", "y")
ID_COLS = ("id", "index", "idx")
LABEL_MAP = {"0": 0, "1": 1, "human": 0, "ai": 1, "machine": 1, "generated": 1,
             "false": 0, "true": 1, "0.0": 0, "1.0": 1}


def load_raw(path: str, encoding: str = "utf-8-sig", delimiter: str = ",") -> pd.DataFrame:
    """
    Читает таблицу text + label (+ id). Колонки определяются по заголовку
    (text/sentence/content..., label/is_ai/generated...). Если заголовок не опознан —
    используется формат прошлого датасета: первый столбец id, последний label, между ними текст
    (запятые в тексте без кавычек склеиваются обратно).
    Многострочные тексты в кавычках читаются корректно.
    """
    csv.field_size_limit(sys.maxsize)
    rows, bad = [], 0
    with open(path, encoding=encoding, newline="") as f:
        reader = csv.reader(f, delimiter=delimiter)
        header = [h.strip().lower() for h in next(reader)]
        print(f"Заголовок: {header}")
        pick = lambda names: next((i for i, h in enumerate(header) if h in names), None)
        t_i, l_i, id_i = pick(TEXT_COLS), pick(LABEL_COLS), pick(ID_COLS)
        by_header = t_i is not None and l_i is not None
        print("Режим чтения:", "по названиям колонок" if by_header else "позиционный (id, text, label)")
        for n, row in enumerate(reader):
            if by_header:
                if len(row) > len(header):  # запятые внутри текста без кавычек: склеиваем обратно
                    extra = len(row) - len(header)
                    row = row[:t_i] + [",".join(row[t_i:t_i + extra + 1])] + row[t_i + extra + 1:]
                if len(row) != len(header):
                    bad += 1
                    continue
                text, label = row[t_i].strip(), row[l_i].strip().lower()
                id_ = row[id_i].strip() if id_i is not None else str(n)
            else:
                if len(row) < 3:
                    bad += 1
                    continue
                id_, label = row[0].strip(), row[-1].strip().lower()
                text = ",".join(row[1:-1]).strip()
            if label not in LABEL_MAP or not text:
                bad += 1
                continue
            rows.append({"id": id_, "text": text, "label": LABEL_MAP[label]})
    df = pd.DataFrame(rows)
    print(f"Прочитано: {len(df)}, пропущено строк: {bad}")
    if df.empty:
        raise RuntimeError("Не прочитано ни одной строки: проверьте разделитель (--delimiter), "
                           "кодировку (--encoding) и названия колонок.")
    if bad > 0.01 * len(df):
        print("ВНИМАНИЕ: пропущено >1% строк — проверьте формат файла.")
    return df


def get_features(raw: pd.DataFrame, force: bool = False, save: bool = True) -> pd.DataFrame:
    """Признаки с кэшем. Кэш пересчитывается, если изменился train.txt или feature_extractor.py."""
    if not force and os.path.exists(CACHE_PATH):
        src_time = max(os.path.getmtime(RAW_PATH), os.path.getmtime(str(SRC_DIR / "feature_extractor.py")))
        if TRUST_CACHE or os.path.getmtime(CACHE_PATH) > src_time:
            cached = pd.read_csv(CACHE_PATH, dtype={"id": str})
            if len(cached) == len(raw):
                cached["lemmas"] = cached["lemmas"].fillna("")
                print(f"Использую кэш: {CACHE_PATH}" + (" (без проверки даты)" if TRUST_CACHE else ""))
                return cached
            print(f"Кэш {CACHE_PATH} не подходит: {len(cached)} строк против {len(raw)} в данных.")
    print("Извлечение признаков (spaCy)...")
    langs = [detect_language(t) for t in raw["text"]]
    feats = pd.DataFrame(extract_many(list(raw["text"]), langs))
    feats.insert(0, "id", raw["id"].values)
    feats["label"] = raw["label"].values
    feats["lang"] = langs
    if save:
        os.makedirs(os.path.dirname(CACHE_PATH), exist_ok=True)
        feats.to_csv(CACHE_PATH, index=False)
        print(f"Кэш сохранён: {CACHE_PATH}")
    return feats


def print_diagnostics(df: pd.DataFrame):
    print("\n=== ДИАГНОСТИКА ДАННЫХ ===")
    print("Баланс классов:", df["label"].value_counts().to_dict())
    print("Языки:", df["lang"].value_counts().to_dict())
    print("Языки по классам:\n", pd.crosstab(df["lang"], df["label"]))
    print("Слов в тексте по классам (медиана / среднее):")
    print(df.groupby("label")["n_words"].agg(["median", "mean"]).round(1))
    short = (df["n_words"] < 50).groupby(df["label"]).mean().round(3)
    print("Доля текстов короче 50 слов по классам:", short.to_dict())


# ===================== МОДЕЛИ И МЕТРИКИ =====================
def make_model(kind: str, y_train):
    if kind == "logreg":
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
            LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000),
        )
    if kind == "xgb":
        import xgboost as xgb  # ленивый импорт
        pos = max(int((y_train == 1).sum()), 1)
        return xgb.XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, eval_metric="logloss",
            scale_pos_weight=(y_train == 0).sum() / pos, random_state=SEED, n_jobs=-1,
        )
    raise ValueError(f"Неизвестная модель: {kind}")


def tpr_at_fpr(y, p, target=0.05) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.interp(target, fpr, tpr))


def metrics(y, p) -> dict:
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return {"auc": np.nan, "tpr@5%fpr": np.nan, "acc": np.nan, "f1_macro": np.nan}
    pred = (np.asarray(p) >= 0.5).astype(int)
    return {"auc": roc_auc_score(y, p), "tpr@5%fpr": tpr_at_fpr(y, p),
            "acc": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro")}


def build_X(df: pd.DataFrame, feats) -> np.ndarray:
    return df[feats].astype(float).replace([np.inf, -np.inf], np.nan).values


def prepare_pair(train_df, test_df):
    """Добавляет rare_ratio. Статистика корпуса — ТОЛЬКО по train (без утечки)."""
    train_df, test_df = train_df.copy(), test_df.copy()
    doc_freq = build_doc_freq(train_df["lemmas"])
    train_df["rare_ratio"] = rare_ratio(train_df["lemmas"].tolist(), doc_freq, in_corpus=True)
    test_df["rare_ratio"] = rare_ratio(test_df["lemmas"].tolist(), doc_freq, in_corpus=False)
    return train_df, test_df, doc_freq


def fit_predict(train_df, test_df, feats, kind):
    train_df, test_df, _ = prepare_pair(train_df, test_df)
    model = make_model(kind, train_df["label"].values)
    model.fit(build_X(train_df, feats), train_df["label"].values)
    return model.predict_proba(build_X(test_df, feats))[:, 1]


# ===================== ГРУППОВАЯ ВАЛИДАЦИЯ =====================
def group_folds(df: pd.DataFrame, group_col: str, seed: int = SEED):
    """
    Возвращает [(имя_группы, train_idx, test_idx)].
    * группа со смешанными классами (например, домен) — тестируем на ней целиком;
    * группа только из ИИ-текстов (генератор) — тест = её тексты + порция человеческих
      текстов (human делятся между такими группами поровну), train = всё остальное.
    """
    labels = df["label"].values
    groups = df[group_col].fillna("unknown").astype(str).values
    stats = pd.DataFrame({"g": groups, "y": labels}).groupby("g")["y"].mean()
    mixed = [g for g, m in stats.items() if 0 < m < 1]
    ai_only = [g for g, m in stats.items() if m == 1]
    folds = []
    all_idx = np.arange(len(df))
    for g in mixed:
        te = all_idx[groups == g]
        folds.append((g, all_idx[groups != g], te))
    if ai_only:
        rng = np.random.RandomState(seed)
        pool = all_idx[(labels == 0) & ~np.isin(groups, mixed)]
        pool = rng.permutation(pool)
        chunks = np.array_split(pool, len(ai_only))
        for g, chunk in zip(ai_only, chunks):
            te = np.concatenate([all_idx[groups == g], chunk])
            folds.append((g, np.setdiff1d(all_idx, te), te))
    return folds


# ===================== ЭКСПЕРИМЕНТ =====================
def run_experiment(df, models=("logreg", "xgb"), group_col=None):
    rows, group_rows = [], []
    tr_i, te_i = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED,
                                  stratify=df["label"])
    folds = group_folds(df, group_col) if group_col and group_col in df.columns else []
    if group_col and not folds:
        print(f"Колонка {group_col} не найдена — групповая проверка пропущена.")
    if folds:
        print(f"Групповая проверка по '{group_col}': {len(folds)} фолдов")

    for fs_name, feats in FEATURE_SETS.items():
        for kind in models:
            try:
                p = fit_predict(df.iloc[tr_i], df.iloc[te_i], feats, kind)
            except ImportError as e:
                print(f"[{fs_name}/{kind}] пропущено: {e}")
                continue
            test = df.iloc[te_i]
            m = metrics(test["label"].values, p)
            row = {"features": fs_name, "model": kind, "n_feats": len(feats),
                   **{f"{k}_random": v for k, v in m.items()}}
            for lang in sorted(test["lang"].unique()):
                mask = (test["lang"] == lang).values
                if mask.sum() >= 30:
                    row[f"auc_random_{lang}"] = metrics(test["label"].values[mask], p[mask])["auc"]
            if folds:
                aucs = []
                for g, tr, te in folds:
                    pg = fit_predict(df.iloc[tr], df.iloc[te], feats, kind)
                    mg = metrics(df.iloc[te]["label"].values, pg)
                    aucs.append(mg["auc"])
                    group_rows.append({"features": fs_name, "model": kind, "group": g,
                                       "n_test": len(te), **mg})
                row["auc_group_mean"] = float(np.nanmean(aucs))
                row["auc_group_min"] = float(np.nanmin(aucs))
            rows.append(row)
            print(f"  готово: {fs_name:12s} {kind:7s} AUC(random)={row['auc_random']:.3f}"
                  + (f"  AUC(group mean/min)={row['auc_group_mean']:.3f}/{row['auc_group_min']:.3f}"
                     if folds else ""))

    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)
    res.to_csv(RESULTS_PATH, index=False)
    if group_rows:
        pd.DataFrame(group_rows).to_csv(GROUPS_PATH, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print("\n=== СВОДКА ===")
        print(res.round(3).to_string(index=False))
    print(f"\nСохранено: {RESULTS_PATH}" + (f", {GROUPS_PATH}" if group_rows else ""))
    print("\nКак читать:")
    print(" * length_only с AUC заметно > 0.5 -> данные содержат утечку через длину текста;")
    print(" * lex_core ≈ full30 -> лишние признаки не нужны, берите lex_core;")
    print(" * logreg ≈ xgb -> усложнять модель незачем;")
    print(" * AUC(random) >> AUC(group) -> модель учит особенности генератора/домена, а не «ИИ вообще».")
    return res


# ===================== ФИНАЛЬНОЕ ОБУЧЕНИЕ =====================
def fit_final(df, feat_name, kind):
    feats = FEATURE_SETS[feat_name]
    tr_full, te = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["label"])
    tr, cal = train_test_split(tr_full, test_size=0.15, random_state=SEED, stratify=tr_full["label"])

    tr_p, cal_p, doc_freq = prepare_pair(tr, cal)   # корпус для rare_ratio = только tr
    _, te_p, _ = prepare_pair(tr, te)
    model = make_model(kind, tr_p["label"].values)
    model.fit(build_X(tr_p, feats), tr_p["label"].values)

    cal_raw = model.predict_proba(build_X(cal_p, feats))[:, 1]
    calibrator = PlattCalibrator().fit(cal_raw, cal_p["label"].values)

    te_raw = model.predict_proba(build_X(te_p, feats))[:, 1]
    te_cal = calibrator.transform(te_raw)
    m = metrics(te_p["label"].values, te_cal)
    print(f"\nТест (случайный сплит, калиброванные вероятности): {m}")
    print("Помните: это in-domain оценка, на новых генераторах/доменах будет хуже.")

    if kind == "logreg":
        coefs = pd.Series(model[-1].coef_[0], index=feats).sort_values(key=abs, ascending=False)
        print("\nКоэффициенты (по модулю, признаки стандартизованы):")
        print(coefs.round(3).to_string())

    os.makedirs(os.path.dirname(BUNDLE_PATH), exist_ok=True)
    joblib.dump({"model": model, "calibrator": calibrator, "features": feats,
                 "feature_set": feat_name, "doc_freq": doc_freq,
                 "feature_version": FEATURE_VERSION}, BUNDLE_PATH)
    print(f"\nМодель сохранена: {BUNDLE_PATH}")


# ===================== CLI =====================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["experiment", "fit"])
    ap.add_argument("--data", help="путь к CSV/TXT с данными (по умолчанию data\\train.txt)")
    ap.add_argument("--encoding", default="utf-8-sig", help="кодировка файла (для Excel-CSV иногда cp1251)")
    ap.add_argument("--delimiter", default=",", help="разделитель колонок (для Excel часто ';')")
    ap.add_argument("--meta", help="CSV со столбцами id и <group-col>")
    ap.add_argument("--group-col", default="group")
    ap.add_argument("--features", default="lex_core", choices=list(FEATURE_SETS))
    ap.add_argument("--model", default="logreg", choices=["logreg", "xgb"])
    ap.add_argument("--models", default="logreg,xgb", help="для experiment, через запятую")
    ap.add_argument("--recompute", action="store_true", help="игнорировать кэш признаков")
    ap.add_argument("--trust-cache", action="store_true",
                    help="брать кэш признаков, не сверяя даты файлов (если формулы признаков не менялись)")
    ap.add_argument("--sample", type=int, help="взять случайные N строк (для быстрой проверки)")
    args = ap.parse_args()

    global RAW_PATH, CACHE_PATH, BUNDLE_PATH, RESULTS_PATH, GROUPS_PATH, TRUST_CACHE
    TRUST_CACHE = args.trust_cache
    if args.data:  # свой датасет: отдельные кэш, результаты и модель, чтобы не затирать прошлые
        RAW_PATH = args.data
        stem = Path(args.data).stem
        CACHE_PATH = str(ROOT / "data" / f"features_{FEATURE_VERSION}_{stem}.csv")
        RESULTS_PATH = str(ROOT / "data" / f"experiment_results_{stem}.csv")
        GROUPS_PATH = str(ROOT / "data" / f"experiment_groups_{stem}.csv")
        BUNDLE_PATH = str(ROOT / "models" / f"stream1_{stem}.joblib")
    raw = load_raw(RAW_PATH, args.encoding, args.delimiter)
    sampled = bool(args.sample and args.sample < len(raw))
    if sampled:  # быстрая проверка: кэш не читаем и не перезаписываем
        raw = raw.sample(args.sample, random_state=SEED).reset_index(drop=True)
    df = get_features(raw, force=args.recompute or sampled, save=not sampled)

    if args.meta:
        meta = pd.read_csv(args.meta, dtype=str)
        df = df.merge(meta[["id", args.group_col]], on="id", how="left")
        print(f"Группы ({args.group_col}):", df[args.group_col].value_counts(dropna=False).to_dict())

    print_diagnostics(df)
    if args.mode == "experiment":
        run_experiment(df, models=tuple(args.models.split(",")),
                       group_col=args.group_col if args.meta else None)
    else:
        fit_final(df, args.features, args.model)


if __name__ == "__main__":
    main()
