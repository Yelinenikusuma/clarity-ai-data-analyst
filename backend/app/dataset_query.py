import math
import re
from numbers import Integral, Real
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field


class DatasetColumnProfile(BaseModel):
    name: str
    data_type: str
    non_null_count: int
    missing_count: int
    unique_count: int
    sample_values: list[str]
    minimum: int | float | None = None
    maximum: int | float | None = None
    average: float | None = None


class DatasetProfile(BaseModel):
    row_count: int
    column_count: int
    columns: list[DatasetColumnProfile]


class DatasetFilter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    column: str
    operator: Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains", "in"]
    value: str | int | float | bool | list[str | int | float | bool]


class DatasetQueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "count_records",
        "aggregate",
        "filter_rows",
        "sort_rows",
        "group_aggregate",
        "value_counts",
        "unique_count",
        "unique_values",
        "summarize",
        "explain",
    ]
    column: str | None = None
    aggregation: Literal["count", "sum", "mean", "min", "max"] | None = None
    group_by: str | None = None
    filters: list[DatasetFilter] = Field(default_factory=list, max_length=8)
    sort_by: str | None = None
    ascending: bool = True
    limit: int = Field(default=10, ge=1, le=20)
    needs_explanation: bool = False


class DatasetQueryError(ValueError):
    pass


def _column_data_type(series: pd.Series) -> str:
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return "datetime"
    if pd.api.types.is_bool_dtype(series.dtype):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series.dtype):
        return str(series.dtype)
    if pd.api.types.is_string_dtype(series.dtype) or series.dtype == object:
        values = series.dropna().astype(str)
        date_pattern = re.compile(
            r"^(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T].*)?"
            r"|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?:[ T].*)?)$"
        )
        date_like = values.str.match(date_pattern)
        if not values.empty and float(date_like.mean()) >= 0.8:
            parsed = pd.to_datetime(
                values.loc[date_like],
                errors="coerce",
                format="mixed",
            )
            if len(parsed) and parsed.notna().mean() >= 0.8:
                return "datetime"
    return str(series.dtype)


def build_dataset_profile(frame: pd.DataFrame) -> DatasetProfile:
    columns: list[DatasetColumnProfile] = []
    for name in frame.columns:
        series = frame[name]
        non_null = series.dropna()
        numeric_summary: dict[str, int | float] = {}
        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(non_null, errors="coerce")
            numeric = numeric.replace([float("inf"), float("-inf")], float("nan")).dropna()
            if not numeric.empty:
                values = {
                    "minimum": _native_number(numeric.min()),
                    "maximum": _native_number(numeric.max()),
                    "average": float(numeric.mean()),
                }
                if all(math.isfinite(value) for value in values.values()):
                    numeric_summary = values

        columns.append(
            DatasetColumnProfile(
                name=str(name),
                data_type=_column_data_type(series),
                non_null_count=int(series.notna().sum()),
                missing_count=int(series.isna().sum()),
                unique_count=int(series.nunique(dropna=True)),
                sample_values=[
                    _display_value(value)
                    for value in non_null.drop_duplicates().head(3).tolist()
                ],
                **numeric_summary,
            )
        )

    return DatasetProfile(
        row_count=len(frame.index),
        column_count=len(frame.columns),
        columns=columns,
    )


def _display_value(value: Any) -> str:
    if pd.isna(value):
        return "(empty)"
    return re.sub(r"\s+", " ", str(value)).strip()[:100]


def _native_number(value: Any) -> int | float:
    if isinstance(value, Integral):
        return int(value)
    if hasattr(value, "item"):
        value = value.item()
    return float(value)


def _resolve_column(frame: pd.DataFrame, requested: str | None) -> str:
    if not requested:
        raise DatasetQueryError("The question did not identify a dataset column.")
    if requested in frame.columns:
        return requested

    normalized = re.sub(r"[^a-z0-9]", "", requested.casefold())
    matches = [
        str(column)
        for column in frame.columns
        if re.sub(r"[^a-z0-9]", "", str(column).casefold()) == normalized
    ]
    if len(matches) == 1:
        return matches[0]
    raise DatasetQueryError("The requested column could not be matched to this dataset.")


def _numeric_values(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.replace([float("inf"), float("-inf")], float("nan")).dropna()


def _filter_mask(series: pd.Series, operator: str, value: Any) -> pd.Series:
    if operator == "contains":
        if not isinstance(value, str):
            raise DatasetQueryError("Text filtering requires a text value.")
        return series.astype("string").str.contains(
            value[:200],
            case=False,
            regex=False,
            na=False,
        )

    if operator == "in":
        if not isinstance(value, list) or len(value) > 100:
            raise DatasetQueryError("A value-list filter must contain at most 100 values.")
        if pd.api.types.is_string_dtype(series.dtype):
            choices = {str(item).casefold() for item in value}
            return series.astype("string").str.casefold().isin(choices).fillna(False)
        return series.isin(value).fillna(False)

    if operator in {"gt", "gte", "lt", "lte"}:
        if pd.api.types.is_numeric_dtype(series.dtype):
            try:
                comparison_value = float(value)
            except (TypeError, ValueError) as exc:
                raise DatasetQueryError(
                    "Numeric filters require a numeric comparison value."
                ) from exc
            if not math.isfinite(comparison_value):
                raise DatasetQueryError(
                    "Numeric filters require a finite comparison value."
                )
            values = pd.to_numeric(series, errors="coerce")
        elif pd.api.types.is_datetime64_any_dtype(series.dtype):
            comparison_value = pd.to_datetime(value, errors="coerce")
            if pd.isna(comparison_value):
                raise DatasetQueryError(
                    "Date filters require a valid date comparison value."
                )
            values = pd.to_datetime(series, errors="coerce")
        else:
            parsed_value = pd.to_datetime(value, errors="coerce")
            parsed_series = pd.to_datetime(series, errors="coerce", format="mixed")
            valid_source_rows = int(series.notna().sum())
            valid_dates = int(parsed_series.notna().sum())
            if (
                pd.isna(parsed_value)
                or not valid_source_rows
                or valid_dates / valid_source_rows < 0.8
            ):
                raise DatasetQueryError(
                    "Range filters require a numeric or date column."
                )
            comparison_value = parsed_value
            values = parsed_series

        comparisons = {
            "gt": values > comparison_value,
            "gte": values >= comparison_value,
            "lt": values < comparison_value,
            "lte": values <= comparison_value,
        }
        return comparisons[operator].fillna(False)

    if isinstance(value, str):
        matches = series.astype("string").str.casefold() == value[:200].casefold()
        matches = matches.fillna(False)
    else:
        matches = series == value
        matches = matches.fillna(False)
    return ~matches & series.notna() if operator == "ne" else matches


def _apply_filters(
    frame: pd.DataFrame,
    filters: list[DatasetFilter],
) -> pd.DataFrame:
    filtered = frame
    for condition in filters:
        column = _resolve_column(frame, condition.column)
        mask = _filter_mask(
            filtered[column],
            condition.operator,
            condition.value,
        )
        filtered = filtered.loc[mask]
    return filtered


def _aggregate(
    series: pd.Series,
    operation: str,
) -> int | float | pd.Timestamp:
    if operation == "count":
        return int(series.count())

    if operation in {"sum", "mean"}:
        values = _numeric_values(series)
        if values.empty:
            raise DatasetQueryError(
                "This operation requires numeric values in the selected column."
            )
        raw_result = values.sum() if operation == "sum" else values.mean()
        result = (
            _native_number(raw_result)
            if operation == "sum"
            else float(raw_result)
        )
    elif operation in {"min", "max"}:
        if pd.api.types.is_numeric_dtype(series.dtype):
            values = _numeric_values(series)
            if values.empty:
                raise DatasetQueryError(
                    "No numeric values were found in the selected column."
                )
            result = _native_number(
                values.min() if operation == "min" else values.max()
            )
        elif pd.api.types.is_datetime64_any_dtype(series.dtype):
            values = pd.to_datetime(series, errors="coerce").dropna()
            if values.empty:
                raise DatasetQueryError(
                    "No valid dates were found in the selected column."
                )
            result = values.min() if operation == "min" else values.max()
        else:
            raise DatasetQueryError(
                "Minimum and maximum operations require a numeric or date column."
            )
    else:
        raise DatasetQueryError("The requested aggregation is not supported.")

    if isinstance(result, Real) and not math.isfinite(float(result)):
        raise DatasetQueryError("The calculated result is not finite.")
    return result


def _format_result(value: Any) -> str:
    if isinstance(value, Integral) and not isinstance(value, bool):
        return f"{int(value):,}"
    if isinstance(value, Real):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    return _display_value(value)


def _row_preview(frame: pd.DataFrame, limit: int) -> str:
    rows = []
    shown_columns = list(frame.columns[:15])
    for row in frame.loc[:, shown_columns].head(limit).itertuples(
        index=False,
        name=None,
    ):
        rows.append(
            "{" + ", ".join(
                f"{column}: {_display_value(value)}"
                for column, value in zip(shown_columns, row)
            ) + "}"
        )
    omitted = len(frame.columns) - len(shown_columns)
    suffix = f"; {omitted} additional columns omitted" if omitted else ""
    return "; ".join(rows) + suffix


def _group_aggregation(
    frame: pd.DataFrame,
    group_column: str,
    column: str | None,
    aggregation: str,
    limit: int,
    ascending: bool,
) -> str:
    grouped = frame.groupby(group_column, dropna=False, sort=False)
    if aggregation == "count" and column is None:
        values = grouped.size()
    else:
        if column is None:
            raise DatasetQueryError("This grouped operation requires a value column.")
        if aggregation == "count":
            values = grouped[column].count()
        else:
            values = grouped[column].agg(
                lambda series: _aggregate(series, aggregation)
            )

    values = values.sort_values(ascending=ascending, kind="stable").head(limit)
    groups = "; ".join(
        f"{_display_value(group)}: {_format_result(value)}"
        for group, value in values.items()
    )
    return f"{aggregation.title()} of {column or 'records'} by {group_column}: {groups}."


def execute_dataset_query(
    frame: pd.DataFrame,
    plan: DatasetQueryPlan,
) -> str:
    filtered = _apply_filters(frame, plan.filters)
    if plan.action == "count_records":
        label = "Matching records" if plan.filters else "Records"
        return f"{label}: {len(filtered)}."

    if plan.filters and filtered.empty:
        return "No matching records were found for the specified filters."

    if plan.action == "aggregate":
        column = _resolve_column(frame, plan.column)
        if plan.aggregation is None:
            raise DatasetQueryError("An aggregation operation is required.")
        result = _aggregate(filtered[column], plan.aggregation)
        return (
            f"{plan.aggregation.title()} of {column}: "
            f"{_format_result(result)}."
        )

    if plan.action == "group_aggregate":
        group_column = _resolve_column(frame, plan.group_by)
        if plan.aggregation is None:
            raise DatasetQueryError("A grouped aggregation operation is required.")
        column = (
            _resolve_column(frame, plan.column)
            if plan.column is not None
            else None
        )
        return _group_aggregation(
            filtered,
            group_column,
            column,
            plan.aggregation,
            plan.limit,
            plan.ascending,
        )

    if plan.action == "value_counts":
        column = _resolve_column(frame, plan.column)
        counts = filtered[column].value_counts(dropna=False).head(plan.limit)
        values = "; ".join(
            f"{_display_value(value)}: {int(count)}"
            for value, count in counts.items()
        )
        return f"Counts for {column}: {values}."

    if plan.action == "unique_count":
        column = _resolve_column(frame, plan.column)
        return f"Unique values in {column}: {filtered[column].nunique(dropna=True)}."

    if plan.action == "unique_values":
        column = _resolve_column(frame, plan.column)
        values = [
            _display_value(value)
            for value in filtered[column].dropna().drop_duplicates().head(plan.limit)
        ]
        return f"Unique values in {column}: {', '.join(values)}."

    if plan.action in {"filter_rows", "sort_rows"}:
        result = filtered
        sort_description = ""
        if plan.sort_by is not None:
            sort_column = _resolve_column(frame, plan.sort_by)
            result = result.sort_values(
                sort_column,
                ascending=plan.ascending,
                kind="stable",
                na_position="last",
            )
            direction = "ascending" if plan.ascending else "descending"
            sort_description = f" by {sort_column} ({direction})"
        elif plan.action == "sort_rows":
            raise DatasetQueryError("Sorting requires a valid sort column.")

        action_label = "Matched" if plan.action == "filter_rows" else "Sorted"
        row_label = "records" if len(result) != 1 else "record"
        return (
            f"{action_label} {len(result)} {row_label}{sort_description}. "
            f"Preview: {_row_preview(result, plan.limit)}"
        )

    if plan.action in {"summarize", "explain"}:
        profile = build_dataset_profile(filtered)
        column_summary = "; ".join(
            f"{column.name} ({column.data_type}, "
            f"{column.unique_count} unique, {column.missing_count} missing)"
            for column in profile.columns[:30]
        )
        return (
            f"Dataset profile: {profile.row_count} records, "
            f"{profile.column_count} columns. {column_summary}"
        )

    raise DatasetQueryError("The requested dataset operation is not supported.")
