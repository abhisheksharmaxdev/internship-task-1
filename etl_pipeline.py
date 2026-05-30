from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automate data loading, preprocessing, transformation, and export."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/customer_data.csv"),
        help="Path to the input CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where processed artifacts will be stored.",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="purchased",
        help="Target column to exclude from preprocessing and split into train/test sets.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of rows to reserve for the test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducible train/test splitting.",
    )
    return parser.parse_args()


def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input file not found: {csv_path}")
    return pd.read_csv(csv_path)


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [
        column.strip().lower().replace(" ", "_").replace("-", "_")
        for column in cleaned.columns
    ]
    return cleaned


def clean_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    object_columns = cleaned.select_dtypes(include=["object", "string"]).columns
    for column in object_columns:
        cleaned[column] = cleaned[column].astype("string").str.strip()
        cleaned[column] = cleaned[column].replace(
            {"": np.nan, "nan": np.nan, "none": np.nan, "null": np.nan}
        )
    return cleaned


def parse_datetime_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cleaned = df.copy()
    parsed_columns: list[str] = []
    for column in cleaned.columns:
        if "date" not in column and "time" not in column:
            continue
        parsed = pd.to_datetime(cleaned[column], errors="coerce")
        if parsed.notna().sum() > 0:
            cleaned[column] = parsed
            parsed_columns.append(column)
    return cleaned, parsed_columns


def engineer_datetime_features(
    df: pd.DataFrame, datetime_columns: list[str]
) -> pd.DataFrame:
    engineered = df.copy()
    for column in datetime_columns:
        series = engineered[column]
        engineered[f"{column}_year"] = series.dt.year
        engineered[f"{column}_month"] = series.dt.month
        engineered[f"{column}_day"] = series.dt.day
        engineered[f"{column}_dayofweek"] = series.dt.dayofweek
    return engineered.drop(columns=datetime_columns, errors="ignore")


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    working = standardize_column_names(df)
    initial_rows = len(working)
    working = clean_string_columns(working)
    working, datetime_columns = parse_datetime_columns(working)
    duplicate_rows = int(working.duplicated().sum())
    working = working.drop_duplicates().reset_index(drop=True)
    working = engineer_datetime_features(working, datetime_columns)
    working = working.replace({pd.NA: np.nan})

    stats = {
        "initial_rows": initial_rows,
        "rows_after_cleaning": len(working),
        "duplicate_rows_removed": duplicate_rows,
        "datetime_columns_engineered": len(datetime_columns),
    }
    return working, stats


def prepare_features_for_sklearn(df: pd.DataFrame) -> pd.DataFrame:
    prepared = df.copy()
    categorical_columns = prepared.select_dtypes(
        exclude=["number", "bool"]
    ).columns
    for column in categorical_columns:
        prepared[column] = prepared[column].astype(object)
    return prepared.where(pd.notna(prepared), np.nan)


def build_preprocessor(X: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    numeric_features = X.select_dtypes(include=["number", "boolean"]).columns.tolist()
    categorical_features = [
        column for column in X.columns if column not in numeric_features
    ]

    if not numeric_features and not categorical_features:
        raise ValueError("No usable feature columns were found after cleaning.")

    transformers = []
    if numeric_features:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))

    if categorical_features:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers)
    return preprocessor, numeric_features, categorical_features


def to_dataframe(matrix, columns: list[str], index: pd.Index) -> pd.DataFrame:
    return pd.DataFrame(matrix, columns=columns, index=index)


def save_outputs(
    output_dir: Path,
    cleaned_df: pd.DataFrame,
    metadata: dict,
    preprocessor: ColumnTransformer,
    transformed_train: pd.DataFrame,
    transformed_test: pd.DataFrame | None,
    y_train: pd.Series | None,
    y_test: pd.Series | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    cleaned_df.to_csv(output_dir / "cleaned_data.csv", index=False)
    transformed_train.to_csv(output_dir / "X_train_transformed.csv", index=False)

    if transformed_test is not None:
        transformed_test.to_csv(output_dir / "X_test_transformed.csv", index=False)

    if y_train is not None:
        y_train.to_frame(name=y_train.name).to_csv(output_dir / "y_train.csv", index=False)

    if y_test is not None:
        y_test.to_frame(name=y_test.name).to_csv(output_dir / "y_test.csv", index=False)

    joblib.dump(preprocessor, output_dir / "preprocessor.joblib")
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)


def main() -> None:
    args = parse_args()
    raw_df = load_data(args.input)
    cleaned_df, cleaning_stats = clean_data(raw_df)

    target_column = args.target.strip().lower().replace(" ", "_").replace("-", "_")
    metadata: dict[str, object] = {
        "input_file": str(args.input),
        "output_directory": str(args.output_dir),
        "target_column": target_column,
        "test_size": args.test_size,
        "random_state": args.random_state,
        "cleaning_summary": cleaning_stats,
    }

    if target_column not in cleaned_df.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found after standardizing columns."
        )

    X = prepare_features_for_sklearn(cleaned_df.drop(columns=[target_column]))
    y = cleaned_df[target_column]

    preprocessor, numeric_features, categorical_features = build_preprocessor(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y if y.nunique(dropna=False) > 1 else None,
    )

    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    transformed_train_df = to_dataframe(X_train_transformed, feature_names, X_train.index)
    transformed_test_df = to_dataframe(X_test_transformed, feature_names, X_test.index)

    metadata["numeric_features"] = numeric_features
    metadata["categorical_features"] = categorical_features
    metadata["output_feature_count"] = len(feature_names)
    metadata["output_feature_names"] = feature_names
    metadata["train_rows"] = len(X_train)
    metadata["test_rows"] = len(X_test)

    save_outputs(
        output_dir=args.output_dir,
        cleaned_df=cleaned_df,
        metadata=metadata,
        preprocessor=preprocessor,
        transformed_train=transformed_train_df,
        transformed_test=transformed_test_df,
        y_train=y_train,
        y_test=y_test,
    )

    print("ETL pipeline completed successfully.")
    print(f"Cleaned data saved to: {args.output_dir / 'cleaned_data.csv'}")
    print(f"Transformed training features saved to: {args.output_dir / 'X_train_transformed.csv'}")
    print(f"Preprocessor saved to: {args.output_dir / 'preprocessor.joblib'}")


if __name__ == "__main__":
    main()
