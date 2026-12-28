"""Ortak öznitelik prosedürü: türetme, temizleme, kodlama, ölçekleme — hepsi Pipeline içinde.

Ekip bu prosedürde anlaşmıştır (Değerlendirme Ölçütleri §3, ortak adım). Ayrıntılar:
README.md, "Ortak prosedür". Öznitelik seçimi (bireysel adım) src/ismail_secim_l1.py
(A yolu) ve src/berat_secim_mi.py (B yolu) içindedir ve
`make_pipeline(..., selector=...)` ile ön işlemeden sonra eklenir.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    TargetEncoder,
)

from . import config as C

ENGINEERED_MONEY = ["net_capital"]
ENGINEERED_FLAGS = [
    "has_capital_gain",
    "has_dividends",
    "full_year_worker",
    "is_us_born",
    "parent_foreign_born",
]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Satır bazlı, veriden öğrenmeyen türetilmiş öznitelikler (sızıntı riski yok).

    - net_capital: sermaye kazancı − kaybı
    - has_capital_gain / has_dividends: sıfır yığılmalı parasal sütunlarda "var mı" bilgisi
    - full_year_worker: yılın 52 haftası çalışmış mı
    - is_us_born: ABD doğumlu mu (eksik doğum ülkesi = 0)
    - parent_foreign_born: anne ya da babadan en az biri yurt dışı doğumlu mu (eksik = 0)
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["net_capital"] = X["capital_gains"] - X["capital_losses"]
        X["has_capital_gain"] = (X["capital_gains"] > 0).astype(int)
        X["has_dividends"] = (X["dividends_from_stocks"] > 0).astype(int)
        X["full_year_worker"] = (X["weeks_worked_in_year"] == 52).astype(int)
        us = "United-States"
        X["is_us_born"] = (X["country_of_birth_self"] == us).astype(int)
        father, mother = X["country_of_birth_father"], X["country_of_birth_mother"]
        X["parent_foreign_born"] = ((father.notna() & (father != us)) | (mother.notna() & (mother != us))).astype(int)
        return X


def _signed_log1p(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_preprocessor(high_card: str = "target") -> ColumnTransformer:
    """Ön işleyici (yoğun/dense çıktı). high_card: 'target' (TargetEncoder) veya 'onehot'.

    Yoğun çıktı seçildi: GaussianNB, HistGradientBoosting ve karşılıklı bilgi seçimi seyrek
    matris kabul etmez; one-hot sonrası ≈150 sütunla bellek sorunu yoktur.
    """
    other_num = [c for c in C.NUMERIC_COLS if c not in C.MONEY_COLS]
    money = C.MONEY_COLS + ENGINEERED_MONEY

    def cat_imputer():
        return SimpleImputer(strategy="constant", fill_value="Missing")

    def onehot():
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50, sparse_output=False)

    if high_card == "target":
        high = Pipeline([("imp", cat_imputer()), ("enc", TargetEncoder(random_state=C.SEED))])
    else:
        high = Pipeline([("imp", cat_imputer()), ("enc", onehot())])

    return ColumnTransformer(
        [
            ("money", Pipeline([
                ("log", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one")),
                ("sc", StandardScaler()),
            ]), money),
            ("num", StandardScaler(), other_num),
            ("flags", "passthrough", ENGINEERED_FLAGS),
            ("edu", Pipeline([
                ("ord", OrdinalEncoder(categories=[C.EDUCATION_ORDER])),
                ("sc", StandardScaler()),
            ]), ["education"]),
            ("low", Pipeline([("imp", cat_imputer()), ("enc", onehot())]), C.low_card_columns()),
            ("high", high, C.HIGH_CARD_COLS),
        ],
        verbose_feature_names_out=False,
        sparse_threshold=0.0,
    )


def make_pipeline(model, selector=None, reducer=None, sampler=None, high_card: str = "target",
                  memory=None) -> ImbPipeline:
    """FeatureEngineer → ön işleme → [yeniden örnekleme] → [seçim] → [boyut indirgeme] → model.

    Adım adları (hiperparametre aramasında önek olarak): fe, pre, sample, sel, red, clf.
    Tüm adımlar her ÇD katmanında yalnızca o katmanın eğitim kısmından öğrenilir.
    sampler (ör. RandomUnderSampler) yalnızca fit sırasında uygulanır; doğrulama ve test
    verisine dokunmaz (imblearn Pipeline).
    memory: joblib.Memory — aynı katmanda yeniden eğitilen dönüştürücüleri (ön işleme, seçim)
    diske önbellekler; hiperparametre aramasını hızlandırır, sonuçları değiştirmez.
    """
    steps = [("fe", FeatureEngineer()), ("pre", make_preprocessor(high_card))]
    if sampler is not None:
        steps.append(("sample", sampler))
    if selector is not None:
        steps.append(("sel", selector))
    if reducer is not None:
        steps.append(("red", reducer))
    steps.append(("clf", model))
    return ImbPipeline(steps, memory=memory)


def feature_names(fitted_pipe) -> list[str]:
    """Eğitilmiş pipeline'da modele giren öznitelik adları (seçim varsa seçilenler)."""
    names = np.asarray(fitted_pipe.named_steps["pre"].get_feature_names_out())
    # SelectKBest / SelectFromModel: seçilen adlar; TruncatedSVD: bileşen adları
    for step in ("sel", "red"):
        est = fitted_pipe.named_steps.get(step)
        if est is not None:
            names = est.get_feature_names_out(names)
    return list(names)
