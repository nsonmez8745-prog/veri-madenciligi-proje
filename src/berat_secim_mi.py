"""B yolu — filtre tabanlı seçim (karşılıklı bilgi) ve boyut indirgeme (TruncatedSVD).
Bireysel adım, Değerlendirme Ölçütleri §3.

Sorumlu: Berat Efe Namlı (24040301001) · kullanıldığı yer: not defteri 3 (ve karşılaştırma için 4)

Seçici ve indirgeyici, `make_pipeline(model, selector=..., reducer=...)` ile ön işlemeden SONRA,
Pipeline içinde kullanılır; böylece her ÇD katmanında yalnızca o katmanın eğitim kısmından öğrenilir.
"""
from __future__ import annotations

from functools import partial

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_selection import SelectKBest, mutual_info_classif

from . import config as C


def _mi_score(X, y, sample_size: int, random_state: int):
    """Karşılıklı bilgi skoru; hız için katmanın eğitim kısmından tabakalı bir alt örnekle."""
    X, y = np.asarray(X), np.asarray(y)
    if sample_size and len(y) > sample_size:
        rng = np.random.default_rng(random_state)
        idx = np.concatenate([
            rng.choice(np.where(y == k)[0], size=int(round(sample_size * (y == k).mean())), replace=False)
            for k in np.unique(y)
        ])
        X, y = X[idx], y[idx]
    return mutual_info_classif(X, y, discrete_features=False, random_state=random_state)


def mi_selector(k: int | str = 30, sample_size: int = 20_000) -> SelectKBest:
    """Karşılıklı bilgisi en yüksek k özniteliği seçer; k ÇD ile `sel__k` olarak ayarlanır."""
    return SelectKBest(partial(_mi_score, sample_size=sample_size, random_state=C.SEED), k=k)


def svd_reducer(n_components: int = 30) -> TruncatedSVD:
    """Boyut indirgeme; bileşen sayısı ÇD ile `sel__n_components` olarak ayarlanır."""
    return TruncatedSVD(n_components=n_components, random_state=C.SEED)
