"""
Калибровка вероятностей и загрузка сохранённых моделей.

Класс вынесен в отдельный модуль, чтобы joblib/pickle сохранял его как `calibration.PlattCalibrator`,
а не как `__main__.PlattCalibrator` (из-за этого модель нельзя было загрузить из другого скрипта).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Логистическая регрессия поверх логита сырого скора."""

    def fit(self, p, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(self._logit(p), y)
        return self

    def transform(self, p):
        return self.lr.predict_proba(self._logit(p))[:, 1]

    @staticmethod
    def _logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)


def load_joblib(path: str):
    """joblib.load с поддержкой старых моделей, сохранённых, когда класс жил в train.py (__main__)."""
    import joblib
    try:
        return joblib.load(path)
    except AttributeError as e:
        if "PlattCalibrator" not in str(e):
            raise
        import __main__
        __main__.PlattCalibrator = PlattCalibrator
        return joblib.load(path)
