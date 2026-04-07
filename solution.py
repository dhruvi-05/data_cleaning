import pandas as pd
import numpy as np
from io import StringIO
from data import MESSY_CSV
from grader import grade_task1, normalize_date, DEPT_MAP


def clean_dataset(messy_csv_str: str) -> str:
    """
    Cleans the messy dataset according to Task 1 objective:
    - remove duplicates
    - fix formatting (casing, trailing spaces)
    - handle missing/invalid values
    """

    df = pd.read_csv(StringIO(messy_csv_str))

    # 🔹 Logging dictionary (for tracking changes)
    changes = {
        "duplicates_removed": 0,
        "names_fixed": 0,
        "departments_fixed": 0,
        "invalid_ages_fixed": 0,
        "invalid_salaries_fixed": 0,
        "ratings_fixed": 0
    }

    # 1. Strip spaces from employee_id
    if "employee_id" in df.columns:
        df["employee_id"] = df["employee_id"].astype(str).str.strip()

    # 2. Remove duplicates (FIXED)
    if "employee_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["employee_id"])
        after = len(df)
        changes["duplicates_removed"] = before - after

    # 3. Fix name casing
    if "name" in df.columns:
        original = df["name"].copy()
        df["name"] = df["name"].astype(str).str.strip().str.title()
        changes["names_fixed"] = (original != df["name"]).sum()

    # 4. Standardize department names
    if "department" in df.columns:
        original = df["department"].copy()
        df["department"] = df["department"].astype(str).str.strip().map(
            lambda x: DEPT_MAP.get(x, DEPT_MAP.get(str(x).lower(), x)) if pd.notna(x) else x
        )
        changes["departments_fixed"] = (original != df["department"]).sum()

    # 5. Clean age values
    if "age" in df.columns:
        def clean_age(val):
            try:
                v = int(str(val).strip())
                if v < 0 or v > 100:
                    return np.nan
                return v
            except:
                return np.nan

        original = df["age"].copy()
        df["age"] = df["age"].apply(clean_age)
        changes["invalid_ages_fixed"] = ((original != df["age"]) & df["age"].isna()).sum()

    # 6. Clean salary values
    if "salary" in df.columns:
        def clean_salary(val):
            try:
                cleaned = str(val).replace("Rs.", "").replace(",", "").strip()
                v = float(cleaned)
                if v < 0:
                    return np.nan
                return int(v)
            except:
                return np.nan

        original = df["salary"].copy()
        df["salary"] = df["salary"].apply(clean_salary)
        changes["invalid_salaries_fixed"] = ((original != df["salary"]) & df["salary"].isna()).sum()

    # 7. Normalize join dates
    if "join_date" in df.columns:
        df["join_date"] = df["join_date"].apply(normalize_date)

    # 8. Clean ratings
    if "rating" in df.columns:
        def clean_rating(val):
            try:
                v = float(val)
                if v < 2.0 or v > 5.0:
                    return np.nan
                return v
            except:
                return np.nan

        original = df["rating"].copy()
        df["rating"] = df["rating"].apply(clean_rating)
        changes["ratings_fixed"] = ((original != df["rating"]) & df["rating"].isna()).sum()

    # 🔹 Print summary (does NOT affect grading)
    print("\n📊 Cleaning Summary:")
    for key, value in changes.items():
        print(f"{key}: {value}")

    return df.to_csv(index=False)


if __name__ == "__main__":
    print("🧹 Cleaning the dataset...")
    cleaned_csv = clean_dataset(MESSY_CSV)

    print("\n✅ Grading the cleaned dataset...\n")
    result = grade_task1(cleaned_csv)

    print("=" * 40)
    print(f"🏆 FINAL SCORE: {result['score']:.3f}")
    print("=" * 40)

    print("\n📋 Detailed Grader Breakdown:")
    for key, info in result["breakdown"].items():
        print(f"  • {key}: {info}")