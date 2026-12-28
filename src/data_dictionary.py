"""Veri sözlüğü tablosu (Değerlendirme Ölçütleri §1): her sütun için ad, açıklama, tür,
birim/kategoriler, eksik değer yüzdesi ve rol.

    python -m src.data_dictionary
Çıktı: results/tables/data_dictionary.csv (yalnızca eğitim dosyasından hesaplanır)
"""
from __future__ import annotations

import pandas as pd

from . import config as C
from .load import load_train

DESCRIPTIONS = {
    "age": "Yaş",
    "class_of_worker": "Çalışan sınıfı (özel sektör, kamu, serbest çalışan vb.)",
    "detailed_industry_recode": "Ayrıntılı sektör kodu",
    "detailed_occupation_recode": "Ayrıntılı meslek kodu",
    "education": "En yüksek eğitim düzeyi",
    "wage_per_hour": "Saatlik ücret",
    "enroll_in_edu_inst_last_wk": "Geçen hafta bir eğitim kurumuna kayıtlı mı",
    "marital_stat": "Medeni durum",
    "major_industry_code": "Ana sektör grubu",
    "major_occupation_code": "Ana meslek grubu",
    "race": "Irk",
    "hispanic_origin": "Hispanik köken",
    "sex": "Cinsiyet",
    "member_of_a_labor_union": "Sendika üyeliği",
    "reason_for_unemployment": "İşsizlik nedeni",
    "full_or_part_time_employment_stat": "Tam / yarı zamanlı çalışma durumu",
    "capital_gains": "Sermaye kazancı",
    "capital_losses": "Sermaye kaybı",
    "dividends_from_stocks": "Hisse senedi temettü geliri",
    "tax_filer_stat": "Vergi beyannamesi durumu",
    "region_of_previous_residence": "Önceki ikamet bölgesi",
    "state_of_previous_residence": "Önceki ikamet eyaleti",
    "detailed_household_and_family_stat": "Hane ve ailedeki ayrıntılı konum",
    "detailed_household_summary_in_household": "Hanedeki konumun özeti",
    "instance_weight": "Örnekleme ağırlığı (kişinin temsil ettiği nüfus)",
    "migration_code_change_in_msa": "Göç: metropol alanı değişikliği",
    "migration_code_change_in_reg": "Göç: bölge değişikliği",
    "migration_code_move_within_reg": "Göç: bölge içi taşınma",
    "live_in_this_house_1_year_ago": "Bir yıl önce aynı evde mi yaşıyordu",
    "migration_prev_res_in_sunbelt": "Göç: önceki ikamet Sun Belt bölgesinde mi",
    "num_persons_worked_for_employer": "İşverende çalışan kişi sayısı (kodlu)",
    "family_members_under_18": "18 yaş altı kişiler için ebeveyn durumu",
    "country_of_birth_father": "Babanın doğum ülkesi",
    "country_of_birth_mother": "Annenin doğum ülkesi",
    "country_of_birth_self": "Kişinin doğum ülkesi",
    "citizenship": "Vatandaşlık durumu",
    "own_business_or_self_employed": "Kendi işi var mı / serbest çalışan mı (kodlu)",
    "fill_inc_questionnaire_for_veterans_admin": "Gaziler İdaresi anketini doldurdu mu",
    "veterans_benefits": "Gazi yardımı durumu (kodlu)",
    "weeks_worked_in_year": "Yıl içinde çalışılan hafta sayısı",
    "year": "Anket yılı",
    "income": "Yıllık gelir sınıfı",
}

UNITS = {
    "age": "yıl",
    "wage_per_hour": "$ / saat",
    "capital_gains": "$",
    "capital_losses": "$",
    "dividends_from_stocks": "$",
    "weeks_worked_in_year": "hafta",
    "num_persons_worked_for_employer": "kişi (0–6 kodlu)",
    "instance_weight": "kişi",
}

DROP_REASONS = {
    C.WEIGHT: "UCI: sınıflandırıcıda kullanılmamalı (örnekleme ağırlığı)",
    "migration_code_change_in_msa": "1995 kayıtlarında %100 eksik",
    "migration_code_change_in_reg": "1995 kayıtlarında %100 eksik",
    "migration_code_move_within_reg": "1995 kayıtlarında %100 eksik",
    "migration_prev_res_in_sunbelt": "1995 kayıtlarında %100 eksik",
}

COUNT_COLS = {"weeks_worked_in_year", "num_persons_worked_for_employer"}
BINARY_COLS = {"sex", "year"}


def _type(col: str) -> str:
    if col == C.TARGET_RAW:
        return "ikili"
    if col in BINARY_COLS:
        return "ikili"
    if col == "education":
        return "sıralı"
    if col in C.CODED_CATEGORICAL_COLS:
        return "kategorik (sayı kodlu)"
    if col in COUNT_COLS:
        return "sayısal (sayım)"
    if col in C.NUMERIC_COLS or col == C.WEIGHT:
        return "sayısal (sürekli)"
    return "kategorik (nominal)"


def _role(col: str) -> str:
    if col == C.TARGET_RAW:
        return f"hedef (y = 1: {C.POSITIVE_LABEL})"
    if col in DROP_REASONS:
        return f"dışarıda bırakılan: {DROP_REASONS[col]}"
    role = "öznitelik"
    if col in C.SENSITIVE_COLS:
        role += " (hassas, adalet analizi)"
    return role


def build(df: pd.DataFrame | None = None) -> pd.DataFrame:
    df = load_train() if df is None else df
    rows = []
    for col in C.COLUMNS:
        s = df[col]
        t = _type(col)
        if t.startswith("sayısal"):
            rng = f"{s.min():g}–{s.max():g}"
            unit = f"{UNITS.get(col, '')}; {rng}".strip("; ")
        else:
            levels = s.dropna().astype(str).value_counts()
            head = ", ".join(levels.index[:3])
            unit = f"{len(levels)} düzey: {head}" + ("…" if len(levels) > 3 else "")
        niu = (s.astype(str) == "Not in universe").mean() * 100 if s.dtype == object else 0.0
        rows.append({
            "Sütun": col,
            "Açıklama": DESCRIPTIONS[col],
            "Tür": t,
            "Birim / kategoriler": unit,
            "Eksik (%)": round(s.isna().mean() * 100, 2),
            "'Not in universe' (%)": round(niu, 2),
            "Rol": _role(col),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = build()
    C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    path = C.TABLE_DIR / "data_dictionary.csv"
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"{len(out)} sütun -> {path}")
    print(out["Rol"].str.split(":").str[0].str.split(" \\(").str[0].value_counts().to_string())
