"""Ham veriyi okuma ve analiz popülasyonunu oluşturma."""
from __future__ import annotations

import io
import tarfile
import zipfile
from pathlib import Path

import pandas as pd

from . import config as C


def ensure_raw() -> None:
    """Ham dosyalar yoksa data/census-income-kdd.zip arşivini data/raw/ altına açar."""
    names = {C.TRAIN_FILE.name, C.TEST_FILE.name, "census-income.names"}
    if all((C.RAW_DIR / n).exists() for n in names):
        return
    if not C.ZIP_FILE.exists():
        raise FileNotFoundError(
            f"{C.ZIP_FILE} bulunamadı. https://archive.ics.uci.edu/dataset/117/census+income+kdd "
            "adresinden indirip bu yola koyun."
        )
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(C.ZIP_FILE) as zf:  # ZIP içinde census.tar.gz bulunur
        tar_bytes = zf.read(next(n for n in zf.namelist() if n.endswith(".tar.gz")))
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        for member in tf.getmembers():
            name = Path(member.name).name
            if name in names and member.isfile():
                (C.RAW_DIR / name).write_bytes(tf.extractfile(member).read())


def read_raw(path) -> pd.DataFrame:
    """Başlıksız UCI dosyasını okur; '?' -> NaN, hedefi 0/1 'y' sütununa çevirir.

    Not: pandas varsayılan olarak "NA" metnini eksik sayar; hispanic_origin'de
    "NA" gerçek bir kategoridir, bu yüzden keep_default_na=False kullanılır.
    """
    ensure_raw()
    df = pd.read_csv(
        path,
        header=None,
        names=C.COLUMNS,
        skipinitialspace=True,
        na_values=["?"],
        keep_default_na=False,
    )
    df[C.TARGET] = (df[C.TARGET_RAW].str.strip() == C.POSITIVE_LABEL).astype(int)
    for col in C.CODED_CATEGORICAL_COLS:
        df[col] = df[col].astype(str)
    return df


def load_train() -> pd.DataFrame:
    return read_raw(C.TRAIN_FILE)


def load_test() -> pd.DataFrame:
    """Nihai test kümesi. YALNIZCA en sonda, seçilen modeller için bir kez çağırın."""
    return read_raw(C.TEST_FILE)


def make_population(df: pd.DataFrame, min_age: int = C.MIN_AGE, dedup: bool = True) -> pd.DataFrame:
    """Analiz popülasyonu: yaş >= min_age; isteğe bağlı olarak birebir tekrarları atar.

    Tekrar tanımı instance_weight hariç tüm öznitelikler + hedef üzerinden yapılır.
    Bu adım veriden bir şey ÖĞRENMEZ (satır filtreleme), bu yüzden ÇD öncesinde yapılabilir.
    """
    out = df[df["age"] >= min_age]
    if dedup:
        key = [c for c in C.COLUMNS if c not in (C.WEIGHT, C.TARGET_RAW)] + [C.TARGET]
        out = out.drop_duplicates(subset=key)
    return out.reset_index(drop=True)


def load_test_population() -> pd.DataFrame:
    """Nihai test popülasyonu: yaş >= MIN_AGE; tekrarlar ATILMAZ (test olduğu gibi değerlendirilir).

    YALNIZCA en sonda, seçilen son model için çağırın (evaluate.final_test).
    """
    return make_population(load_test(), dedup=False)


def _row_hash(df: pd.DataFrame) -> pd.Series:
    key = [c for c in C.COLUMNS if c not in (C.WEIGHT, C.TARGET_RAW)] + [C.TARGET]
    return pd.util.hash_pandas_object(df[key], index=False)


def train_overlap_mask(test_df: pd.DataFrame, train_df: pd.DataFrame):
    """Test satırı, eğitimdeki bir satırla (ağırlık hariç tüm sütunlar + hedef) birebir aynı mı?

    Çakışan satırlar ezberlenebileceği için skor ayrıca çakışmasız test satırlarında raporlanır.
    """
    return _row_hash(test_df).isin(set(_row_hash(train_df))).to_numpy()


def split_xy(df: pd.DataFrame):
    X = df[C.feature_columns()].copy()
    y = df[C.TARGET].to_numpy()
    return X, y
