"""A yolu — gömülü öznitelik seçimi (L1 / Lasso). Bireysel adım, Değerlendirme Ölçütleri §3.

Sorumlu: İsmail Hakkı Oruç (23040301184) · kullanıldığı yer: not defteri 2 (ve karşılaştırma için 4)

Seçici, `make_pipeline(model, selector=...)` ile ön işlemeden SONRA, Pipeline içinde kullanılır;
böylece her ÇD katmanında yalnızca o katmanın eğitim kısmından öğrenilir.
"""
from __future__ import annotations

from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression

from . import config as C


def l1_selector(C_reg: float = 0.05) -> SelectFromModel:
    """L1 cezalı lojistik regresyonun sıfırdan farklı katsayılı özniteliklerini seçer.

    C_reg küçüldükçe daha az öznitelik kalır; ÇD ile `sel__estimator__C` olarak ayarlanır.
    """
    return SelectFromModel(
        LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C_reg, class_weight="balanced",
                           max_iter=2000, random_state=C.SEED),
        threshold=1e-5,
    )
