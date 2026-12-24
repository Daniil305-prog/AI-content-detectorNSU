import os
from pathlib import Path

import numpy as np

from calibration import load_joblib
from feature_extractor import FEATURE_VERSION, detect_language, extract_many, rare_ratio

DEFAULT_MODEL_PATH = str(Path(__file__).resolve().parent.parent / "models" / "stream1.joblib")
MIN_WORDS_RELIABLE = 50  # короче — лексические признаки сильно шумят


class AITextDetectorStream1:
    def __init__(self, model_path: str = DEFAULT_MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Не найден {model_path}. Сначала: python train.py fit ...")
        b = load_joblib(model_path)
        if b.get("feature_version") != FEATURE_VERSION:
            raise RuntimeError(
                f"Версия признаков модели ({b.get('feature_version')}) не совпадает с "
                f"feature_extractor.py ({FEATURE_VERSION}). Переобучите модель.")
        self.model = b["model"]
        self.calibrator = b["calibrator"]
        self.features = b["features"]
        self.doc_freq = b["doc_freq"]

    def predict_batch(self, texts) -> list:
        """Оценка списка текстов за один проход spaCy. Возвращает список словарей."""
        langs = [detect_language(t) for t in texts]
        feats = extract_many(list(texts), langs, progress=False)
        rr = rare_ratio([f["lemmas"] for f in feats], self.doc_freq, in_corpus=False)
        X = np.array([[rr[i] if name == "rare_ratio" else f[name] for name in self.features]
                      for i, f in enumerate(feats)], dtype=float)
        X[~np.isfinite(X)] = np.nan
        p = self.calibrator.transform(self.model.predict_proba(X)[:, 1])
        return [{"ai_probability": round(float(pi) * 100, 2), "n_words": int(f["n_words"]), "lang": l}
                for pi, f, l in zip(p, feats, langs)]

    def predict_detailed(self, text: str) -> dict:
        if not text or not text.strip():
            return {"ai_probability": None, "n_words": 0, "reliable": False}
        r = self.predict_batch([text])[0]
        r["reliable"] = r["n_words"] >= MIN_WORDS_RELIABLE
        return r

    def predict_probability(self, text: str) -> float:
        """Вероятность ИИ в процентах (0–100). Для коротких текстов см. predict_detailed()."""
        r = self.predict_detailed(text)
        return 0.0 if r["ai_probability"] is None else r["ai_probability"]


if __name__ == "__main__":
    det = AITextDetectorStream1()
    sample = ("Уважаемый клиент, информируем вас о том, что транзакция прошла успешно. "
              "Таким образом, баланс обновлен.")
    print(det.predict_detailed(sample))
