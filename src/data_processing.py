import pandas as pd
import numpy as np


def train_test_split(df: pd.DataFrame, train_pct: float = 0.8, exclude_died: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """split data into train and test set based on patinet_id

    Args:
        train_pct (float, optional): percentage of training set. Defaults to 0.8.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: training_set, test_set
    """
    if exclude_died:
        df = df.loc[~df["died"]].reset_index(drop=True).copy()
    readmit_patinet = df.loc[df["will_readmit"] == True].patient_id.unique()

    ra = (
        df.loc[df["patient_id"].isin(readmit_patinet)]
        .sort_values(["patient_id", "ed_arrival"])
        .drop_duplicates(subset="patient_id")   # keep the very first arrival of each patient
        .sort_values("ed_arrival")  # sort patinets by arrival date
        .copy()
    )
    nra = (
        df.loc[~df["patient_id"].isin(readmit_patinet)]
        .sort_values(["patient_id", "ed_arrival"])
        .drop_duplicates(subset="patient_id")
        .sort_values("ed_arrival")
        .copy()
    )

    # arrival date based patient selection for train and test
    train_df = pd.concat(
        [
            ra.head(n_train_ra := int(len(ra) * train_pct)),
            nra.head(n_train_nra := int(len(nra) * train_pct)),
        ],
        ignore_index=True,
    )
    test_df = pd.concat(
        [
            ra.tail(len(ra) - n_train_ra),
            nra.tail(len(nra) - n_train_nra),
        ],
        ignore_index=True,
    )
    assert (
        train_df["patient_id"].nunique() + test_df["patient_id"].nunique()
        == df["patient_id"].nunique()
    ), "number of patients mismatched!"

    return (
        df.loc[df["patient_id"].isin(train_df["patient_id"])],
        df.loc[df["patient_id"].isin(test_df["patient_id"])],
    )


def add_features(visit_df: pd.DataFrame) -> pd.DataFrame:
    # process visits
    TODAY = pd.Timestamp("2025-10-08")
    for col in ["birth_date", "ed_arrival", "admission", "discharge"]:
        visit_df[col] = pd.to_datetime(visit_df[col])
    visit_df["age"] = ((TODAY - visit_df["birth_date"]).dt.days // 365).astype(int)
    visit_df["cutoff"] = visit_df["discharge"].apply(lambda x: x.normalize() - pd.Timedelta(hours=18))  # discharge date @ 6am


    # add vital sign features
    vital_df = pd.read_csv("data/vitals.csv")
    vital_df = pd.merge(vital_df,
                        visit_df[["patient_id", "visit_id", "cutoff"]],
                        on=["patient_id", "visit_id"],
                        how="left"
                        ).dropna(subset=["cutoff"]).copy()
    
    vital_features = vital_df.groupby(['patient_id', 'visit_id']).apply(generat_vital_features, include_groups=False).reset_index(drop=False)
    return pd.merge(visit_df, vital_features, on=["patient_id", "visit_id"], how="left")

def generat_vital_features(vital_df: pd.DataFrame) -> pd.Series:
    """generate features to patient-visit level

    Args:
        vital_df (pd.DataFrame): _description_

    Returns:
        pd.Series: _description_
    """
    _vital_df = vital_df.copy()
    vital_df = _vital_df.loc[_vital_df['timestamp'] <= _vital_df['cutoff']].copy()

    return pd.Series(
        {
            "avg_hr": vital_df["heart_rate"].mean(),
            "avg_sbp": vital_df["systolic_bp"].mean(),
            "avg_dbp": vital_df["diastolic_bp"].mean(),
            "avg_temp": vital_df["temperature"].mean(),
            "std_hr": vital_df["heart_rate"].std(),
            "std_sbp": vital_df["systolic_bp"].std(),
            "std_dbp": vital_df["diastolic_bp"].std(),
            "std_temp": vital_df["temperature"].std(),
            "high_bp": any(is_high_bp := ((vital_df["systolic_bp"] > 120) & (vital_df["diastolic_bp"] > 80))) * 1,
            "recent_high_bp": (is_high_bp[-6:].mean() > .5) * 1,  # > 50% of recent measurements have high bp
            "high_MAP": any((MAP := (vital_df["systolic_bp"] + 2 * vital_df["diastolic_bp"]) / 3) > 110) * 1,
            "low_MAP": any(MAP < 60) * 1,
        }
    )