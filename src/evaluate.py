"""Ortak değerlendirme protokolü — tüm modeller için aynı.

- Aynı ÇD katmanları: `CV` (5 katlı, tabakalı, SEED = 42).
- Aynı 4 ölçüt: PR-AUC (birincil), ROC-AUC, F1, dengeli doğruluk.
- Sonuçlar katmanlar boyunca ortalama ± standart sapma.
- Test kümesi her seçim yolu için yalnızca bir kez (tek model, tek eşik): `final_test` bunu `results/preds/_test_log.csv`
  dosyasına kaydeder ve aynı yolda farklı bir modelle ikinci çağrıyı reddeder.
"""
from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from . import config as C

# Tüm modeller BU nesneyi kullanmalı (aynı katmanlar)
CV = StratifiedKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.SEED)

# Ortak 4 ölçüt; ilki birincil ölçüttür
SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "f1": "f1",
    "bal_acc": "balanced_accuracy",
}
PRIMARY = "pr_auc"
LABELS = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "f1": "F1", "bal_acc": "Dengeli doğr."}

PRED_DIR = C.ROOT / "results" / "preds"
TEST_LOG = PRED_DIR / "_test_log.csv"


# --------------------------------------------------------------------------- çapraz doğrulama
def n_features_out(fitted_pipe, X_sample) -> int:
    """Modele giren öznitelik sayısı (seçim / SVD sonrası). Yeniden örnekleyiciler
    (yalnızca eğitimde çalışan, transform'u olmayan adımlar) atlanır."""
    Z = X_sample.iloc[:5]
    for _, step in fitted_pipe.steps[:-1]:
        if step is None or step == "passthrough" or hasattr(step, "fit_resample"):
            continue
        Z = step.transform(Z)
    return int(Z.shape[1])


def cv_scores(pipe, X, y, name: str, subset: str = "tümü", train_score: bool = True,
              n_jobs: int = -1) -> pd.DataFrame:
    """Modeli ortak katmanlarda değerlendirir; her katmanın skorunu, eğitim skorunu,
    eğitim süresini ve modele giren öznitelik sayısını döndürür.

    train_score=False: eğitim skoru hesaplanmaz (k-NN gibi tahmini yavaş modellerde).
    """
    res = cross_validate(pipe, X, y, cv=CV, scoring=SCORING, n_jobs=n_jobs, error_score="raise",
                         return_train_score=train_score, return_estimator=True)
    df = pd.DataFrame({k.replace("test_", ""): v for k, v in res.items() if k.startswith("test_")})
    if train_score:
        for k in SCORING:
            df[f"train_{k}"] = res[f"train_{k}"]
    df["fit_time"] = res["fit_time"]
    df["n_features"] = [n_features_out(est, X) for est in res["estimator"]]
    df.insert(0, "fold", range(1, len(df) + 1))
    df.insert(0, "subset", subset)
    df.insert(0, "model", name)
    return df


def summarize(fold_df: pd.DataFrame) -> pd.DataFrame:
    """Katman skorlarını 'ortalama ± std' tablosuna çevirir."""
    keys = ["model", "subset"] if "subset" in fold_df.columns else ["model"]
    metrics = [m for m in SCORING if m in fold_df.columns]
    g = fold_df.groupby(keys, sort=False)[metrics]
    mean, std = g.mean(), g.std(ddof=1)
    return mean.round(3).astype(str) + " ± " + std.round(3).astype(str)


def comparison_table(fold_df: pd.DataFrame, test_scores: dict | None = None, save_as: str | None = None):
    """Değerlendirme ölçütleri §6'daki zorunlu tablo.

    Satır: model × öznitelik alt kümesi. Sütunlar: öznitelik sayısı, her ölçüt için ÇD ort ± ss,
    eğitim–ÇD farkı (birincil ölçüt, aşırı öğrenme göstergesi), test skoru (yalnızca son model),
    ortalama eğitim süresi. Her ölçütte en iyi ortalama kalın gösterilir.

    test_scores: {("model adı", "alt küme"): final_test çıktısı} — yalnızca model adı da anahtar olabilir.
    Dönen değer pandas Styler'dır; ham tablo `.data` ile alınır.
    """
    keys = ["model", "subset"]
    g = fold_df.groupby(keys, sort=False)
    mean, std = g[list(SCORING)].mean(), g[list(SCORING)].std(ddof=1)

    out = pd.DataFrame(index=mean.index)
    out["Öznitelik sayısı"] = g["n_features"].median().astype(int)
    for m in SCORING:
        out[f"{LABELS[m]} (ÇD)"] = mean[m].map("{:.3f}".format) + " ± " + std[m].map("{:.3f}".format)
    if f"train_{PRIMARY}" in fold_df.columns:
        gap = g[f"train_{PRIMARY}"].mean() - mean[PRIMARY]
        out[f"Eğitim–ÇD farkı ({LABELS[PRIMARY]})"] = gap.map(lambda v: "—" if pd.isna(v) else f"{v:+.3f}")
    test_scores = test_scores or {}
    col = []
    for m, s in out.index:
        hit = test_scores.get((m, s), test_scores.get(m))
        col.append(f"{hit[PRIMARY]:.3f}" if hit else "—")
    out[f"Test {LABELS[PRIMARY]}"] = col
    out["Eğitim süresi (s)"] = g["fit_time"].mean().map("{:.1f}".format)
    out = out.reset_index().rename(columns={"model": "Model", "subset": "Öznitelik alt kümesi"})

    if save_as:
        C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
        out.to_csv(C.TABLE_DIR / save_as, index=False)

    best = {f"{LABELS[m]} (ÇD)": mean[m].to_numpy().argmax() for m in SCORING}

    def _bold(col):
        if col.name not in best:
            return [""] * len(col)
        return ["font-weight: bold" if i == best[col.name] else "" for i in range(len(col))]

    return out.style.apply(_bold, axis=0).hide(axis="index")


# --------------------------------------------------------------------------- eşik ve test
def oof_proba(pipe, X, y, n_jobs: int = -1) -> np.ndarray:
    """Ortak katmanlarda katman dışı (out-of-fold) pozitif sınıf olasılıkları."""
    return cross_val_predict(pipe, X, y, cv=CV, method="predict_proba", n_jobs=n_jobs)[:, 1]


def choose_threshold(y, proba, min_precision: float | None = None) -> float:
    """Karar eşiğini YALNIZCA eğitim (katman dışı) tahminlerinden seçer.

    min_precision verilirse: kesinlik ≥ min_precision koşulunda duyarlılığı en büyük eşik;
    verilmezse F1'i en büyük eşik.
    """
    prec, rec, thr = precision_recall_curve(y, proba)
    prec, rec = prec[:-1], rec[:-1]
    if min_precision is not None and (prec >= min_precision).any():
        ok = np.where(prec >= min_precision)[0]
        return float(thr[ok[np.argmax(rec[ok])]])
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    return float(thr[np.nanargmax(f1)])


def threshold_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Verilen eşikte metrikler (test kümesi ve alt grup analizi için)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    pred = (proba >= threshold).astype(int)
    both = len(np.unique(y_true)) > 1
    return {
        "pr_auc": average_precision_score(y_true, proba) if both else np.nan,
        "roc_auc": roc_auc_score(y_true, proba) if both else np.nan,
        "f1": f1_score(y_true, pred, zero_division=0),
        "bal_acc": balanced_accuracy_score(y_true, pred) if both else np.nan,
        "recall": recall_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "pos_pred_rate": pred.mean(),
    }


def final_test(pipe, X_train, y_train, X_test, y_test, name: str, path: str, threshold: float = 0.5,
               overlap_mask=None) -> dict:
    """Bir seçim yolunun SON modelini tüm eğitim verisiyle eğitir ve test kümesinde değerlendirir.

    - Her yol (`path`, ör. "A" ya da "B") test kümesine yalnızca BİR model ve BİR eşikle girebilir.
      Aynı yolda farklı bir model ya da eşikle ikinci çağrı hata verir. Not defterini baştan
      yeniden çalıştırmak (aynı model, aynı eşik) serbesttir ve aynı sonucu yeniden üretir.
    - Test tahminleri `results/preds/<name>.csv` dosyasına yazılır; sonraki analizler test
      kümesini yeniden kullanmadan bu dosyayı okur. Kayıt: `results/preds/_test_log.csv`.
    - overlap_mask verilirse eğitimle çakışmayan test satırlarının skoru da raporlanır.
    """
    from joblib import hash as jhash

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    config = jhash((pipe, round(float(threshold), 6)))  # eğitilmemiş model + eşik
    log = pd.read_csv(TEST_LOG) if TEST_LOG.exists() else pd.DataFrame(columns=["path", "config"])
    prev = log[log["path"] == path]
    if len(prev) and (prev["config"].iloc[0] != config or prev["model"].iloc[0] != name):
        raise RuntimeError(
            f"Yol {path} test kümesinde zaten '{prev['model'].iloc[0]}' ile değerlendirildi. "
            "Test her yol için yalnızca bir kez, son modelle kullanılır; başka bir modeli test etmek "
            "ölçütlere aykırıdır.")
    log = log[log["path"] != path]

    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    proba = pipe.predict_proba(X_test)[:, 1]

    res = threshold_metrics(y_test, proba, threshold)
    res.update({"path": path, "model": name, "config": config, "threshold": threshold, "fit_time": fit_s,
                "n_test": len(y_test), "time": datetime.now().isoformat(timespec="seconds")})
    if overlap_mask is not None:
        keep = ~np.asarray(overlap_mask)
        res[f"{PRIMARY}_no_overlap"] = average_precision_score(np.asarray(y_test)[keep], proba[keep])

    pd.DataFrame({"y": np.asarray(y_test), "proba": proba}).to_csv(PRED_DIR / f"{name}.csv", index=False)
    pd.concat([log, pd.DataFrame([res])], ignore_index=True).to_csv(TEST_LOG, index=False)
    return res


def subgroup_report(y_true, proba, groups: pd.Series, threshold: float = 0.5, min_n: int = 100) -> pd.DataFrame:
    """Hassas öznitelik alt gruplarına göre performans (adalet analizi)."""
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    g_arr = np.asarray(groups)
    rows = []
    for g in pd.unique(g_arr):
        mask = g_arr == g
        if mask.sum() < min_n:
            continue
        m = threshold_metrics(y_true[mask], proba[mask], threshold)
        rows.append({"group": g, "n": int(mask.sum()), "pos_rate": y_true[mask].mean(), **m})
    return pd.DataFrame(rows).sort_values("n", ascending=False)
