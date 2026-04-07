import re
import pandas as pd
import numpy as np
from io import StringIO

DEPT_MAP = {
    "engg": "Engineering", "engg.": "Engineering", "engineering": "Engineering",
    "ENGINEERING": "Engineering", "Engg": "Engineering",
    "finance": "Finance", "FINANCE": "Finance", "fin": "Finance", "Fin": "Finance",
    "fiance": "Finance",
    "sales": "Sales", "SALES": "Sales", "sls": "Sales",
    "hr": "HR", "h.r.": "HR", "h.r": "HR", "H.R.": "HR", "H.R": "HR",
    "human resources": "HR",
    "marketing": "Marketing", "MARKETING": "Marketing",
    "mktg": "Marketing", "Mktg": "Marketing", "mktng": "Marketing",
    "operations": "Operations", "OPERATIONS": "Operations",
    "ops": "Operations", "operatons": "Operations", "Operatons": "Operations"
}


def normalize_date(date_str):
    if pd.isna(date_str):
        return None
    date_str = str(date_str).strip()
    formats = [
        "%Y-%m-%d",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y/%m/%d",
        "%m/%d/%Y",
        "%d-%m-%y",
    ]
    for fmt in formats:
        try:
            return pd.to_datetime(date_str, format=fmt).strftime("%Y-%m-%d")
        except Exception:
            pass
    try:
        return pd.to_datetime(date_str, dayfirst=True).strftime("%Y-%m-%d")
    except Exception:
        return None


def grade_task1(agent_output_csv: str) -> dict:
    try:
        agent_df = pd.read_csv(StringIO(agent_output_csv))
    except Exception as e:
        return {"score": 0.0, "error": f"Could not parse agent output: {e}", "breakdown": {}}

    score = 0.0
    breakdown = {}
    total_issues = 0
    fixed_issues = 0
    wrong_changes = 0

    # --- COMPONENT 1: Duplicate Removal (0.3) ---
    expected_rows = 70
    actual_rows = len(agent_df)

    if "employee_id" in agent_df.columns:
        agent_df["employee_id"] = agent_df["employee_id"].astype(str).str.strip()

    dup_count = agent_df.duplicated().sum()

    if dup_count == 0 and actual_rows == expected_rows:
        dup_score = 0.3
        breakdown["duplicates"] = "PERFECT — all duplicates removed (0.3/0.3)"
        fixed_issues += 4
    elif dup_count == 0 and actual_rows != expected_rows:
        dup_score = 0.15
        breakdown["duplicates"] = f"Duplicates removed but row count is {actual_rows}, expected {expected_rows} (0.15/0.3)"
        fixed_issues += 2
    else:
        dup_score = 0.0
        breakdown["duplicates"] = f"Still has {dup_count} duplicate rows (0.0/0.3)"

    total_issues += 4
    score += dup_score

    # --- COMPONENT 2: Missing Value Handling (0.3) ---
    null_score = 0.0
    null_issues = 0
    null_fixed = 0

    if "age" in agent_df.columns:
        for val in ["999", "unknown", "-1", 999, -1]:
            bad_age_count = (agent_df["age"].astype(str).str.strip() == str(val)).sum()
            if bad_age_count == 0:
                null_fixed += 1
            null_issues += 1

    if "salary" in agent_df.columns:
        def is_bad_salary(v):
            try:
                f = float(str(v).replace("Rs.", "").replace(",", "").strip())
                return f < 0
            except Exception:
                return str(v).strip() not in ["", "nan", "None", "NaN"]
        bad_salaries = agent_df["salary"].apply(is_bad_salary).sum()
        if bad_salaries == 0:
            null_fixed += 1
        null_issues += 1

    null_score = round((null_fixed / null_issues) * 0.3, 3) if null_issues > 0 else 0.0
    breakdown["missing_values"] = f"{null_fixed}/{null_issues} invalid values handled ({null_score:.2f}/0.3)"
    fixed_issues += null_fixed
    total_issues += null_issues
    score += null_score

    # --- COMPONENT 3: Formatting Normalization (0.2) ---
    fmt_score = 0.0
    fmt_checks = 0
    fmt_passed = 0

    if "department" in agent_df.columns:
        valid_depts = {"Engineering", "Finance", "Sales", "HR", "Marketing", "Operations"}
        bad_depts = (~agent_df["department"].isin(valid_depts)).sum()
        fmt_checks += 1
        if bad_depts == 0:
            fmt_passed += 1
            breakdown["dept_format"] = "PERFECT — all departments standardized"
        else:
            breakdown["dept_format"] = f"{bad_depts} rows still have non-standard department names"

    if "name" in agent_df.columns:
        def is_title_case(n):
            if pd.isna(n):
                return True
            parts = str(n).strip().split()
            return all(p[0].isupper() and p[1:].islower() for p in parts if p)
        bad_names = (~agent_df["name"].apply(is_title_case)).sum()
        fmt_checks += 1
        if bad_names == 0:
            fmt_passed += 1
            breakdown["name_format"] = "PERFECT — all names in Title Case"
        else:
            breakdown["name_format"] = f"{bad_names} names not in Title Case"

    if "join_date" in agent_df.columns:
        date_pattern = re.compile(r"^\d{4}-\d{2}-\d{2}$")
        def is_valid_date(d):
            if pd.isna(d):
                return True
            return bool(date_pattern.match(str(d).strip()))
        bad_dates = (~agent_df["join_date"].apply(is_valid_date)).sum()
        fmt_checks += 1
        if bad_dates == 0:
            fmt_passed += 1
            breakdown["date_format"] = "PERFECT — all dates in YYYY-MM-DD format"
        else:
            breakdown["date_format"] = f"{bad_dates} dates not in YYYY-MM-DD format"

    if "employee_id" in agent_df.columns:
        has_whitespace = agent_df["employee_id"].astype(str).str.contains(r"^\s|\s$").sum()
        fmt_checks += 1
        if has_whitespace == 0:
            fmt_passed += 1
            breakdown["emp_id_format"] = "PERFECT — all employee IDs stripped"
        else:
            breakdown["emp_id_format"] = f"{has_whitespace} employee IDs still have leading/trailing spaces"

    fmt_score = round((fmt_passed / fmt_checks) * 0.2, 3) if fmt_checks > 0 else 0.0
    breakdown["formatting"] = f"{fmt_passed}/{fmt_checks} formatting checks passed ({fmt_score:.2f}/0.2)"
    score += fmt_score

    # --- COMPONENT 4: No Unintended Changes (0.2) ---
    unintended_score = 0.2

    if "rating" in agent_df.columns:
        valid_ratings = agent_df["rating"].apply(
            lambda x: pd.isna(x) or (isinstance(x, (int, float)) and 2.0 <= float(x) <= 5.0)
        )
        bad_ratings = (~valid_ratings).sum()
        if bad_ratings > 0:
            unintended_score -= 0.1
            wrong_changes += bad_ratings
            breakdown["unintended"] = f"{bad_ratings} rating values corrupted"

    if "city" in agent_df.columns:
        valid_cities = {"Mumbai", "Delhi", "Bangalore", "Hyderabad", "Chennai", "Pune"}
        bad_cities = agent_df["city"].dropna()
        bad_cities = (~bad_cities.isin(valid_cities)).sum()
        if bad_cities > 0:
            unintended_score -= 0.05
            wrong_changes += bad_cities

    unintended_score = max(0.0, unintended_score)
    breakdown["no_unintended_changes"] = f"Unintended change score: ({unintended_score:.2f}/0.2)"
    score += unintended_score

    # --- BONUS: +0.2 if fully correct ---
    bonus = 0.0
    if score >= 0.95:
        bonus = 0.2
        breakdown["bonus"] = "+0.2 BONUS — dataset fully correct!"

    final_score = min(1.0, round(score + bonus, 3))

    return {
        "score": final_score,
        "base_score": round(score, 3),
        "bonus": bonus,
        "breakdown": breakdown,
        "stats": {
            "total_issues_possible": total_issues,
            "issues_fixed_by_agent": fixed_issues,
            "wrong_changes_made": wrong_changes
        }
    }