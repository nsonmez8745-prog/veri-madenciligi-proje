"""Proje genelinde ortak sabitler: yollar, tohum, sütun adları ve türleri."""
from pathlib import Path

SEED = 42
N_SPLITS = 5
MIN_AGE = 16  # analiz popülasyonu: çalışma çağı

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ZIP_FILE = ROOT / "data" / "census-income-kdd.zip"  # UCI'nin özgün arşivi
TRAIN_FILE = RAW_DIR / "census-income.data"
TEST_FILE = RAW_DIR / "census-income.test"
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"

# census-income.names dosyasındaki sırayla (42 sütun)
COLUMNS = [
    "age",
    "class_of_worker",
    "detailed_industry_recode",
    "detailed_occupation_recode",
    "education",
    "wage_per_hour",
    "enroll_in_edu_inst_last_wk",
    "marital_stat",
    "major_industry_code",
    "major_occupation_code",
    "race",
    "hispanic_origin",
    "sex",
    "member_of_a_labor_union",
    "reason_for_unemployment",
    "full_or_part_time_employment_stat",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks",
    "tax_filer_stat",
    "region_of_previous_residence",
    "state_of_previous_residence",
    "detailed_household_and_family_stat",
    "detailed_household_summary_in_household",
    "instance_weight",
    "migration_code_change_in_msa",
    "migration_code_change_in_reg",
    "migration_code_move_within_reg",
    "live_in_this_house_1_year_ago",
    "migration_prev_res_in_sunbelt",
    "num_persons_worked_for_employer",
    "family_members_under_18",
    "country_of_birth_father",
    "country_of_birth_mother",
    "country_of_birth_self",
    "citizenship",
    "own_business_or_self_employed",
    "fill_inc_questionnaire_for_veterans_admin",
    "veterans_benefits",
    "weeks_worked_in_year",
    "year",
    "income",
]

TARGET_RAW = "income"
TARGET = "y"
POSITIVE_LABEL = "50000+."
WEIGHT = "instance_weight"

# Modelden çıkarılacak sütunlar ve gerekçeleri
DROP_COLS = [
    WEIGHT,  # UCI: sınıflandırıcıda kullanılmamalı
    "migration_code_change_in_msa",  # 1995 kayıtlarında %100 eksik
    "migration_code_change_in_reg",
    "migration_code_move_within_reg",
    "migration_prev_res_in_sunbelt",
]

NUMERIC_COLS = [
    "age",
    "wage_per_hour",
    "capital_gains",
    "capital_losses",
    "dividends_from_stocks",
    "num_persons_worked_for_employer",
    "weeks_worked_in_year",
]
# Sıfır yığılmalı, sağa çarpık parasal sütunlar -> log1p
MONEY_COLS = ["wage_per_hour", "capital_gains", "capital_losses", "dividends_from_stocks"]

# Sayı gibi görünen ama kategorik olan kodlar
CODED_CATEGORICAL_COLS = [
    "detailed_industry_recode",
    "detailed_occupation_recode",
    "own_business_or_self_employed",
    "veterans_benefits",
    "year",
]

EDUCATION_ORDER = [
    "Children",
    "Less than 1st grade",
    "1st 2nd 3rd or 4th grade",
    "5th or 6th grade",
    "7th and 8th grade",
    "9th grade",
    "10th grade",
    "11th grade",
    "12th grade no diploma",
    "High school graduate",
    "Some college but no degree",
    "Associates degree-occup /vocational",
    "Associates degree-academic program",
    "Bachelors degree(BA AB BS)",
    "Masters degree(MA MS MEng MEd MSW MBA)",
    "Prof school degree (MD DDS DVM LLB JD)",
    "Doctorate degree(PhD EdD)",
]

# Adalet analizi için hassas öznitelikler
SENSITIVE_COLS = [
    "sex",
    "race",
    "hispanic_origin",
    "citizenship",
    "country_of_birth_self",
]

# Yüksek kardinaliteli kategorikler -> TargetEncoder; geri kalanlar -> OneHotEncoder
HIGH_CARD_COLS = [
    "detailed_industry_recode",
    "detailed_occupation_recode",
    "state_of_previous_residence",
    "detailed_household_and_family_stat",
    "country_of_birth_father",
    "country_of_birth_mother",
    "country_of_birth_self",
]


def feature_columns() -> list[str]:
    """Modelde kullanılan ham öznitelikler (hedef ve DROP_COLS hariç)."""
    return [c for c in COLUMNS if c not in DROP_COLS + [TARGET_RAW]]


def categorical_columns() -> list[str]:
    return [c for c in feature_columns() if c not in NUMERIC_COLS]


def low_card_columns() -> list[str]:
    return [c for c in categorical_columns() if c not in HIGH_CARD_COLS and c != "education"]
