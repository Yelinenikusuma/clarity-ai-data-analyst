import hashlib
import logging
import math
import os
import re
import tempfile
import zipfile
from datetime import date
from io import BytesIO
from pathlib import Path, PurePosixPath

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from openpyxl.utils.exceptions import InvalidFileException
from pydantic import BaseModel
from sqlalchemy import delete, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from xlrd.biffh import XLRDError

from .database import get_db
from .dataset_query import (
    DatasetProfile,
    DatasetQueryError,
    build_dataset_profile,
    execute_dataset_query,
)
from .models import ChatHistory, UploadedDataset, User
from .rag import (
    RAGIndexNotFoundError,
    RAGServiceError,
    answer_with_rag,
    delete_dataset_index,
    plan_dataset_question,
    replace_dataset_index,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/datasets", tags=["datasets"])

BACKEND_DIR = Path(__file__).resolve().parents[1]
configured_upload_path = Path(
    os.getenv("UPLOAD_STORAGE_DIRECTORY", "uploads").strip() or "uploads"
)
UPLOAD_STORAGE_DIRECTORY = (
    configured_upload_path
    if configured_upload_path.is_absolute()
    else BACKEND_DIR / configured_upload_path
)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_EXCEL_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
MAX_EXCEL_ARCHIVE_FILES = 1000
MAX_DATASET_ROWS = 1_000_000
MAX_DATASET_COLUMNS = 500
MAX_DATASET_CELLS = 1_000_000
MAX_FILENAME_LENGTH = 255
MAX_DAILY_CHART_POINTS = 500
MAX_RAG_CONTEXT_CHUNKS = 512
MAX_RAG_CONTEXT_CHARS = 4000

DEMO_USER_EMAIL = "alex@acme.studio"
DEMO_USER_NAME = "Alex Morgan"
INVALID_DATASET_DETAIL = "The file is empty or is not a valid CSV or Excel dataset."


class CategoryRevenueResponse(BaseModel):
    category: str
    revenue: float


class RankedRevenueResponse(BaseModel):
    name: str
    revenue: float


class RevenueOverTimePoint(BaseModel):
    date: str
    revenue: float


class StudentAnalysisResponse(BaseModel):
    total_students: int | None
    average_marks: float | None
    highest_marks: float | None
    average_attendance: float | None


class DepartmentEmployeeCount(BaseModel):
    department: str
    employee_count: int


class EmployeeAnalysisResponse(BaseModel):
    total_employees: int | None
    average_salary: float | None
    highest_salary: float | None
    department_employee_counts: list[DepartmentEmployeeCount] | None


class DatasetAnalysisResponse(BaseModel):
    total_revenue: float | None
    total_revenue_numeric_rows: int
    total_units_sold: float | None
    units_sold_numeric_rows: int
    category_revenue: list[CategoryRevenueResponse] | None
    revenue_over_time: list[RevenueOverTimePoint] | None
    highest_revenue_product: RankedRevenueResponse | None
    highest_revenue_city: RankedRevenueResponse | None
    student_metrics: StudentAnalysisResponse | None
    employee_metrics: EmployeeAnalysisResponse | None
    unavailable_metrics: dict[str, str]
    profile: DatasetProfile


class DatasetUploadResponse(BaseModel):
    id: int
    original_filename: str
    file_type: str
    row_count: int
    column_count: int
    column_names: list[str]
    preview_rows: list[list[str | None]]
    analysis: DatasetAnalysisResponse
    rag_status: str
    rag_message: str | None


class DatasetQuestionResponse(BaseModel):
    answer: str


class DatasetIndexResponse(BaseModel):
    dataset_id: int
    indexed_chunks: int
    rag_status: str
    rag_message: str | None


def _safe_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="A filename is required.")

    leaf_name = PurePosixPath(filename.replace("\\", "/")).name
    safe_name = "".join(character for character in leaf_name if character.isprintable()).strip()
    if not safe_name or len(safe_name) > MAX_FILENAME_LENGTH:
        raise HTTPException(status_code=400, detail="The filename is invalid or too long.")

    return safe_name


def _validate_excel_archive(content: bytes) -> None:
    try:
        with zipfile.ZipFile(BytesIO(content)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_EXCEL_ARCHIVE_FILES:
                raise HTTPException(
                    status_code=413,
                    detail="The Excel workbook contains too many internal files.",
                )
            if sum(entry.file_size for entry in entries) > MAX_EXCEL_UNCOMPRESSED_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="The uncompressed Excel workbook exceeds the 100 MB limit.",
                )
    except zipfile.BadZipFile as exc:
        raise HTTPException(status_code=400, detail=INVALID_DATASET_DETAIL) from exc


def _read_dataset(content: bytes, extension: str, filename: str) -> pd.DataFrame:
    if extension == "csv":
        def read_rows(nrows: int | None) -> pd.DataFrame:
            return pd.read_csv(
                BytesIO(content),
                encoding="utf-8-sig",
                nrows=nrows,
            )

    else:
        engine = "openpyxl" if extension == "xlsx" else "xlrd"
        if extension == "xlsx":
            _validate_excel_archive(content)

        def read_rows(nrows: int | None) -> pd.DataFrame:
            return pd.read_excel(
                BytesIO(content),
                engine=engine,
                nrows=nrows,
            )

    try:
        column_count = len(read_rows(0).columns)
        if column_count == 0:
            raise HTTPException(status_code=400, detail=INVALID_DATASET_DETAIL)
        if column_count > MAX_DATASET_COLUMNS:
            raise HTTPException(
                status_code=413,
                detail=f"Datasets may contain at most {MAX_DATASET_COLUMNS} columns.",
            )

        row_limit = min(MAX_DATASET_ROWS, MAX_DATASET_CELLS // column_count)
        frame = read_rows(row_limit + 1).dropna(how="all")
    except HTTPException:
        raise
    except (
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        UnicodeDecodeError,
        ValueError,
        OSError,
        KeyError,
        IndexError,
        RuntimeError,
        XLRDError,
        InvalidFileException,
        zipfile.BadZipFile,
    ) as exc:
        logger.info("Rejected invalid dataset upload %s (%s)", filename, type(exc).__name__)
        raise HTTPException(status_code=400, detail=INVALID_DATASET_DETAIL) from exc

    if len(frame.index) > row_limit:
        raise HTTPException(
            status_code=413,
            detail="The dataset exceeds the supported row or cell limit.",
        )
    if frame.empty:
        raise HTTPException(status_code=400, detail=INVALID_DATASET_DETAIL)

    return frame


def _preview_rows(frame: pd.DataFrame) -> list[list[str | None]]:
    return [
        [None if pd.isna(value) else str(value) for value in row]
        for row in frame.head(5).itertuples(index=False, name=None)
    ]


def _unique_column_names(columns: pd.Index) -> list[str]:
    used_names: set[str] = set()
    names: list[str] = []
    for index, column in enumerate(columns):
        base_name = str(column).strip() or f"column_{index + 1}"
        name = base_name
        suffix = 2
        while name in used_names:
            name = f"{base_name}_{suffix}"
            suffix += 1
        names.append(name)
        used_names.add(name)
    return names


def _numeric_column(frame: pd.DataFrame, column: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    return values.replace([float("inf"), float("-inf")], float("nan"))


def _column_by_alias(frame: pd.DataFrame, aliases: tuple[str, ...]) -> str | None:
    normalized_columns = {
        re.sub(r"[^a-z0-9]", "", str(column).casefold()): str(column)
        for column in frame.columns
    }
    return next(
        (
            normalized_columns[alias]
            for alias in aliases
            if alias in normalized_columns
        ),
        None,
    )


def _numeric_summary(
    frame: pd.DataFrame,
    column: str | None,
) -> tuple[float | None, float | None, pd.Series]:
    if column is None:
        return None, None, pd.Series(dtype="float64")
    values = _numeric_column(frame, column).dropna()
    if values.empty:
        return None, None, values
    average = float(values.mean())
    highest = float(values.max())
    if not math.isfinite(average) or not math.isfinite(highest):
        return None, None, pd.Series(dtype="float64")
    return average, highest, values


def _people_count(
    frame: pd.DataFrame,
    identity_column: str | None,
    data_columns: tuple[str | None, ...],
) -> int | None:
    if identity_column is not None:
        identities = frame[identity_column].dropna().astype("string").str.strip()
        identities = identities.loc[identities.ne("")]
        return int(identities.nunique())

    available_columns = [column for column in data_columns if column is not None]
    if not available_columns:
        return None
    has_data = frame[available_columns].notna().any(axis=1)
    return int(has_data.sum())


def _student_analysis(frame: pd.DataFrame) -> StudentAnalysisResponse | None:
    student_id = _column_by_alias(
        frame,
        ("studentid", "studentnumber", "rollnumber", "rollno", "studentname"),
    )
    marks_column = _column_by_alias(
        frame,
        ("marks", "mark", "score", "examscore", "totalmarks", "finalscore"),
    )
    attendance_column = _column_by_alias(
        frame,
        ("attendance", "attendancepercentage", "attendancepercent", "attendancerate"),
    )
    has_student_marks_column = _column_by_alias(
        frame,
        ("marks", "mark", "examscore", "totalmarks"),
    )
    if (
        student_id is None
        and has_student_marks_column is None
        and attendance_column is None
    ):
        return None

    average_marks, highest_marks, _ = _numeric_summary(frame, marks_column)
    average_attendance, _, _ = _numeric_summary(frame, attendance_column)
    return StudentAnalysisResponse(
        total_students=_people_count(
            frame,
            student_id,
            (marks_column, attendance_column),
        ),
        average_marks=average_marks,
        highest_marks=highest_marks,
        average_attendance=average_attendance,
    )


def _employee_analysis(frame: pd.DataFrame) -> EmployeeAnalysisResponse | None:
    employee_id = _column_by_alias(
        frame,
        ("employeeid", "employeenumber", "staffid", "employee"),
    )
    employee_name = _column_by_alias(
        frame,
        ("employeename", "staffname", "fullname"),
    )
    identity_column = employee_id or employee_name
    salary_column = _column_by_alias(
        frame,
        ("salary", "annualsalary", "monthlysalary", "basesalary", "compensation"),
    )
    department_column = _column_by_alias(
        frame,
        ("department", "dept", "departmentname"),
    )
    if identity_column is None and salary_column is None and department_column is None:
        return None

    average_salary, highest_salary, _ = _numeric_summary(frame, salary_column)
    department_counts = None
    if department_column is not None:
        departments = (
            frame[department_column]
            .astype("string")
            .fillna("Unspecified")
            .str.strip()
            .replace("", "Unspecified")
        )
        if identity_column is not None:
            employee_ids = (
                frame[identity_column].astype("string").str.strip()
            )
            valid_rows = employee_ids.notna() & employee_ids.ne("")
            grouped = pd.DataFrame(
                {"department": departments, "employee": employee_ids}
            ).loc[valid_rows]
            counts = grouped.groupby("department", sort=False)["employee"].nunique()
        else:
            counts = departments.value_counts(sort=False)
        department_counts = [
            DepartmentEmployeeCount(
                department=str(department),
                employee_count=int(count),
            )
            for department, count in counts.sort_values(
                ascending=False,
                kind="stable",
            ).items()
        ]

    return EmployeeAnalysisResponse(
        total_employees=_people_count(
            frame,
            identity_column,
            (salary_column, department_column),
        ),
        average_salary=average_salary,
        highest_salary=highest_salary,
        department_employee_counts=department_counts,
    )


def _analyze_dataset(frame: pd.DataFrame) -> DatasetAnalysisResponse:
    unavailable_metrics: dict[str, str] = {}

    def sum_column(column: str, metric: str) -> tuple[float | None, int]:
        if column not in frame.columns:
            unavailable_metrics[metric] = f"Required column '{column}' is missing."
            return None, 0

        values = _numeric_column(frame, column).dropna()
        if values.empty:
            unavailable_metrics[metric] = f"No numeric values found in '{column}'."
            return None, 0

        total = float(values.sum())
        if not math.isfinite(total):
            unavailable_metrics[metric] = f"The total for '{column}' is not finite."
            return None, len(values)
        return total, len(values)

    total_revenue, revenue_numeric_rows = sum_column("Total_Sales", "total_revenue")
    total_units_sold, units_numeric_rows = sum_column("Units_Sold", "total_units_sold")

    category_totals = _grouped_revenue(
        frame, "Category", "category_revenue", unavailable_metrics
    )
    category_revenue = (
        [
            CategoryRevenueResponse(category=name, revenue=float(revenue))
            for name, revenue in category_totals.sort_values(
                ascending=False, kind="stable"
            ).items()
        ]
        if category_totals is not None
        else None
    )

    product_totals = _grouped_revenue(
        frame, "Product", "highest_revenue_product", unavailable_metrics
    )
    highest_revenue_product = _highest_group(product_totals)
    city_totals = _grouped_revenue(
        frame, "City", "highest_revenue_city", unavailable_metrics
    )
    highest_revenue_city = _highest_group(city_totals)
    revenue_over_time = _revenue_over_time(frame, unavailable_metrics)

    return DatasetAnalysisResponse(
        total_revenue=total_revenue,
        total_revenue_numeric_rows=revenue_numeric_rows,
        total_units_sold=total_units_sold,
        units_sold_numeric_rows=units_numeric_rows,
        category_revenue=category_revenue,
        revenue_over_time=revenue_over_time,
        highest_revenue_product=highest_revenue_product,
        highest_revenue_city=highest_revenue_city,
        student_metrics=_student_analysis(frame),
        employee_metrics=_employee_analysis(frame),
        unavailable_metrics=unavailable_metrics,
        profile=build_dataset_profile(frame),
    )


def _grouped_revenue(
    frame: pd.DataFrame,
    group_column: str,
    metric: str,
    unavailable_metrics: dict[str, str],
) -> pd.Series | None:
    if group_column not in frame.columns:
        unavailable_metrics[metric] = f"Required column '{group_column}' is missing."
        return None
    if "Total_Sales" not in frame.columns:
        unavailable_metrics[metric] = "Required column 'Total_Sales' is missing."
        return None

    labels = (
        frame[group_column]
        .astype("string")
        .fillna("Unspecified")
        .str.strip()
        .replace("", "Unspecified")
    )
    grouped_data = pd.DataFrame(
        {"label": labels, "revenue": _numeric_column(frame, "Total_Sales")}
    ).dropna(subset=["revenue"])
    if grouped_data.empty:
        unavailable_metrics[metric] = "No numeric values found in 'Total_Sales'."
        return None

    grouped = grouped_data.groupby("label", sort=False)["revenue"].sum()
    if not all(math.isfinite(float(value)) for value in grouped):
        unavailable_metrics[metric] = (
            f"Some {group_column} revenue totals are not finite numbers."
        )
        return None
    return grouped


def _highest_group(grouped: pd.Series | None) -> RankedRevenueResponse | None:
    if grouped is None or grouped.empty:
        return None
    name, revenue = grouped.sort_values(ascending=False, kind="stable").items().__next__()
    return RankedRevenueResponse(name=str(name), revenue=float(revenue))


def _revenue_over_time(
    frame: pd.DataFrame,
    unavailable_metrics: dict[str, str],
) -> list[RevenueOverTimePoint] | None:
    metric = "revenue_over_time"
    if "Date" not in frame.columns:
        unavailable_metrics[metric] = "Required column 'Date' is missing."
        return None
    if "Total_Sales" not in frame.columns:
        unavailable_metrics[metric] = "Required column 'Total_Sales' is missing."
        return None

    dates = pd.to_datetime(frame["Date"], errors="coerce")
    revenue = _numeric_column(frame, "Total_Sales")
    valid_rows = pd.DataFrame({"date": dates, "revenue": revenue}).dropna()
    if valid_rows.empty:
        unavailable_metrics[metric] = (
            "No rows contain both a valid Date and numeric Total_Sales value."
        )
        return None

    valid_rows["date"] = valid_rows["date"].dt.strftime("%Y-%m-%d")
    grouped = valid_rows.groupby("date", sort=True)["revenue"].sum()
    if len(grouped) > MAX_DAILY_CHART_POINTS:
        valid_rows["date"] = pd.to_datetime(valid_rows["date"]).dt.strftime("%Y-%m")
        grouped = valid_rows.groupby("date", sort=True)["revenue"].sum()
    if not all(math.isfinite(float(value)) for value in grouped):
        unavailable_metrics[metric] = "Some date-based revenue totals are not finite numbers."
        return None

    return [
        RevenueOverTimePoint(date=str(date), revenue=float(value))
        for date, value in grouped.items()
    ]


def _read_uploaded_dataset(
    file: UploadFile,
) -> tuple[str, str, pd.DataFrame, str, bytes]:
    filename = _safe_filename(file.filename)
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in {"csv", "xlsx", "xls"}:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload a CSV, XLSX, or XLS file.",
        )

    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File size exceeds the 10 MB upload limit.",
        )
    if not content:
        raise HTTPException(status_code=400, detail=INVALID_DATASET_DETAIL)

    frame = _read_dataset(content, extension, filename)
    frame.columns = _unique_column_names(frame.columns)
    return filename, extension, frame, hashlib.sha256(content).hexdigest(), content


def _dataset_storage_path(dataset_id: int) -> Path:
    return UPLOAD_STORAGE_DIRECTORY / f"dataset_{dataset_id}.upload"


def _persist_dataset_content(dataset_id: int, content: bytes) -> Path:
    storage_path = _dataset_storage_path(dataset_id)
    temporary_path: Path | None = None
    try:
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".dataset_{dataset_id}_",
            suffix=".tmp",
            dir=storage_path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
            temporary_file.flush()
            os.fsync(temporary_file.fileno())
        os.replace(temporary_path, storage_path)
    except OSError as exc:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception("Could not remove temporary dataset upload")
        logger.exception("Could not persist uploaded dataset %s", dataset_id)
        raise HTTPException(
            status_code=503,
            detail="The uploaded dataset could not be saved to persistent storage.",
        ) from exc
    return storage_path


def _remove_dataset_content(dataset_id: int) -> bool:
    try:
        _dataset_storage_path(dataset_id).unlink()
        return True
    except FileNotFoundError:
        return True
    except OSError:
        logger.exception("Could not remove dataset upload %s", dataset_id)
        return False


def _read_persisted_dataset_content(dataset_id: int) -> bytes | None:
    try:
        return _dataset_storage_path(dataset_id).read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.exception("Could not read persisted dataset %s", dataset_id)
        raise HTTPException(
            status_code=503,
            detail="The existing dataset file could not be read from persistent storage.",
        ) from exc


def _context_cell(value: object) -> str:
    if pd.isna(value):
        return "(empty)"
    return re.sub(r"\s+", " ", str(value)).strip()[:500]


def _dataset_context_chunks(
    frame: pd.DataFrame,
    filename: str,
    analysis: DatasetAnalysisResponse,
) -> tuple[list[str], bool]:
    columns = ", ".join(str(column) for column in frame.columns[:100])
    if len(frame.columns) > 100:
        columns += f", ... ({len(frame.columns) - 100} more columns)"

    summary_lines = [
        f"Dataset: {filename}",
        f"Rows: {len(frame.index)}; columns: {len(frame.columns)}",
        f"Column names: {columns}",
        "Detected columns: "
        + "; ".join(
            f"{column.name} ({column.data_type}, {column.unique_count} unique, "
            f"{column.missing_count} missing"
            + (
                f", min={column.minimum}, max={column.maximum}, "
                f"average={column.average}"
                if column.average is not None
                else ""
            )
            + ")"
            for column in analysis.profile.columns[:100]
        ),
    ]
    if analysis.total_revenue is not None:
        summary_lines.append(f"Exact Pandas total Total_Sales: {analysis.total_revenue}")
    if analysis.total_units_sold is not None:
        summary_lines.append(f"Exact Pandas total Units_Sold: {analysis.total_units_sold}")
    if analysis.category_revenue is not None:
        category_lines = [
            f"{item.category}={item.revenue}"
            for item in analysis.category_revenue[:30]
        ]
        summary_lines.append(
            "Exact Pandas category revenue: " + "; ".join(category_lines)
        )
        if len(analysis.category_revenue) > 30:
            summary_lines.append(
                f"Only the first 30 of {len(analysis.category_revenue)} categories are listed."
            )
    if analysis.highest_revenue_product is not None:
        summary_lines.append(
            "Highest-revenue product: "
            f"{analysis.highest_revenue_product.name}="
            f"{analysis.highest_revenue_product.revenue}"
        )
    if analysis.highest_revenue_city is not None:
        summary_lines.append(
            "Highest-revenue city: "
            f"{analysis.highest_revenue_city.name}="
            f"{analysis.highest_revenue_city.revenue}"
        )
    if analysis.student_metrics is not None:
        student_metrics = analysis.student_metrics
        summary_lines.append(
            "Student dataset metrics: "
            + "; ".join(
                f"{label}={value}"
                for label, value in (
                    ("total students", student_metrics.total_students),
                    ("average marks", student_metrics.average_marks),
                    ("highest marks", student_metrics.highest_marks),
                    ("average attendance", student_metrics.average_attendance),
                )
                if value is not None
            )
        )
    if analysis.employee_metrics is not None:
        employee_metrics = analysis.employee_metrics
        employee_summary = [
            f"{label}={value}"
            for label, value in (
                ("total employees", employee_metrics.total_employees),
                ("average salary", employee_metrics.average_salary),
                ("highest salary", employee_metrics.highest_salary),
            )
            if value is not None
        ]
        if employee_metrics.department_employee_counts is not None:
            employee_summary.extend(
                f"employees in {item.department}={item.employee_count}"
                for item in employee_metrics.department_employee_counts[:30]
            )
        if employee_summary:
            summary_lines.append(
                "Employee dataset metrics: " + "; ".join(employee_summary)
            )
    documents = ["\n".join(summary_lines)[:MAX_RAG_CONTEXT_CHARS]]

    current_chunk = ""
    truncated = False
    for row_index, row in enumerate(frame.itertuples(index=False, name=None)):
        row_text = f"Row {row_index + 1}: " + " | ".join(
            f"{column}={_context_cell(value)}"
            for column, value in zip(frame.columns, row)
        )
        for offset in range(0, len(row_text), MAX_RAG_CONTEXT_CHARS):
            part = row_text[offset:offset + MAX_RAG_CONTEXT_CHARS]
            if current_chunk and len(current_chunk) + len(part) + 1 > MAX_RAG_CONTEXT_CHARS:
                if len(documents) >= MAX_RAG_CONTEXT_CHUNKS:
                    truncated = True
                    break
                documents.append(current_chunk)
                current_chunk = ""
            if len(documents) >= MAX_RAG_CONTEXT_CHUNKS:
                truncated = True
                break
            current_chunk = f"{current_chunk}\n{part}" if current_chunk else part
        if truncated:
            break

    if current_chunk:
        if len(documents) < MAX_RAG_CONTEXT_CHUNKS:
            documents.append(current_chunk)
        else:
            truncated = True
    return documents, truncated


def _format_number(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def _normalized_phrase(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _question_mentions(question: str, phrases: tuple[str, ...]) -> bool:
    normalized_question = _normalized_phrase(question)
    return any(
        re.search(
            rf"(?<![a-z0-9]){re.escape(_normalized_phrase(phrase))}(?![a-z0-9])",
            normalized_question,
        )
        for phrase in phrases
    )


def _numeric_column_answer(
    frame: pd.DataFrame,
    column: str,
    label: str,
    question: str,
) -> str | None:
    values = _numeric_column(frame, column).dropna()
    if values.empty:
        return f"{label} is unavailable; no numeric values were found in '{column}'."

    if _question_mentions(question, ("average", "avg", "mean")):
        result = float(values.mean())
        answer_label = f"Average {label.lower()}"
    elif _question_mentions(question, ("highest", "maximum", "max", "largest", "top")):
        result = float(values.max())
        answer_label = f"Highest {label.lower()}"
    elif _question_mentions(question, ("lowest", "minimum", "min", "smallest")):
        result = float(values.min())
        answer_label = f"Lowest {label.lower()}"
    elif _question_mentions(question, ("total", "sum", "overall")):
        result = float(values.sum())
        answer_label = f"Total {label.lower()}"
    else:
        return None

    if not math.isfinite(result):
        return f"{answer_label} is unavailable; the result is not finite."
    return f"{answer_label}: {_format_number(result)}."


def _student_question_answer(frame: pd.DataFrame, question: str) -> str | None:
    metrics = _student_analysis(frame)
    if metrics is None:
        return None

    if (
        metrics.total_students is not None
        and _question_mentions(question, ("student", "students", "learner", "learners", "pupil", "pupils"))
        and _question_mentions(question, ("how many", "count", "number", "total"))
    ):
        return f"Total students: {metrics.total_students}."

    marks_column = _column_by_alias(
        frame,
        ("marks", "mark", "score", "examscore", "totalmarks", "finalscore"),
    )
    if marks_column and _question_mentions(
        question,
        ("marks", "mark", "score", "exam score", "total marks", "final score"),
    ):
        answer = _numeric_column_answer(frame, marks_column, "marks", question)
        if answer is not None:
            return answer

    attendance_column = _column_by_alias(
        frame,
        ("attendance", "attendancepercentage", "attendancepercent", "attendancerate"),
    )
    if attendance_column and _question_mentions(
        question,
        ("attendance", "attendance percentage", "attendance percent", "attendance rate"),
    ):
        answer = _numeric_column_answer(
            frame,
            attendance_column,
            "attendance",
            question,
        )
        if answer is not None:
            return answer

    return None


def _employee_question_answer(frame: pd.DataFrame, question: str) -> str | None:
    metrics = _employee_analysis(frame)
    if metrics is None:
        return None

    department_column = _column_by_alias(
        frame,
        ("department", "dept", "departmentname"),
    )
    if (
        department_column
        and metrics.department_employee_counts is not None
        and _question_mentions(question, ("department", "departments", "dept"))
        and _question_mentions(
            question,
            ("count", "how many", "breakdown", "by", "each", "per"),
        )
    ):
        breakdown = "; ".join(
            f"{item.department}: {item.employee_count}"
            for item in metrics.department_employee_counts
        )
        return f"Employees by department: {breakdown}."

    if (
        metrics.total_employees is not None
        and _question_mentions(
            question,
            ("employee", "employees", "staff member", "staff members"),
        )
        and _question_mentions(question, ("how many", "count", "number", "total"))
    ):
        return f"Total employees: {metrics.total_employees}."

    salary_column = _column_by_alias(
        frame,
        ("salary", "annualsalary", "monthlysalary", "basesalary", "compensation"),
    )
    if salary_column and _question_mentions(
        question,
        ("salary", "salaries", "annual salary", "monthly salary", "compensation"),
    ):
        return _numeric_column_answer(frame, salary_column, "salary", question)

    return None


def _generic_numeric_question_answer(
    frame: pd.DataFrame,
    question: str,
) -> str | None:
    if _question_requires_query_plan(question):
        return None

    operation_requested = _question_mentions(
        question,
        (
            "average", "avg", "mean", "highest", "maximum", "max", "largest",
            "top", "lowest", "minimum", "min", "smallest", "total", "sum",
            "overall",
        ),
    )
    if not operation_requested:
        return None

    normalized_question = _normalized_phrase(question)
    matching_columns = [
        str(column)
        for column in frame.columns
        if _normalized_phrase(str(column))
        and re.search(
            rf"(?<![a-z0-9]){re.escape(_normalized_phrase(str(column)))}(?![a-z0-9])",
            normalized_question,
        )
    ]
    if len(matching_columns) != 1:
        return None

    column = matching_columns[0]
    return _numeric_column_answer(
        frame,
        column,
        column.replace("_", " "),
        question,
    )


def _question_requires_query_plan(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:where|filter|filtered|sort|sorted|group|grouped|by|unique|"
            r"distinct|above|below|over|under|greater|less|between|compare|with|"
            r"in|only|have|has|that|whose)\b|"
            r"\bper\b(?!\s+(?:record|row)\b)|"
            r"\bfor\s+(?!record\b|row\b)|"
            r"\b(?:which|find|show)\s+(?:me\s+)?(?:all\s+)?rows?\b|"
            r"\btop\s+\d+\b|\bbottom\s+\d+\b",
            question,
            flags=re.IGNORECASE,
        )
    )


_PRODUCT_QUERY_STOP_WORDS = {
    "a", "all", "an", "and", "any", "are", "at", "amount", "average", "avg",
    "best", "by", "calculate", "category", "city", "cities", "date", "dataset",
    "day", "did", "do", "does", "entire", "for", "from", "generate", "generated",
    "generates", "give", "had", "has", "have", "highest", "how", "i", "in", "is",
    "it", "list", "made", "make", "many", "mean", "me", "month", "most", "much", "my",
    "of", "on", "or", "order", "orders", "our", "overall", "particular", "per",
    "please", "product",
    "products", "record", "revenue", "sale", "sales", "show", "sold", "specific",
    "sum", "tell", "the", "this", "today", "top", "total", "to", "unit", "units",
    "value", "was", "were", "what", "which", "whole", "who", "with", "you", "your",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}


def _canonical_product_words(value: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", value.casefold())
    canonical_words = []
    for word in words:
        if word.endswith("ies") and len(word) > 4:
            word = f"{word[:-3]}y"
        elif word.endswith(("ches", "shes", "xes", "zes")) and len(word) > 4:
            word = word[:-2]
        elif word.endswith("s") and len(word) > 3 and not word.endswith(
            ("ss", "us", "is")
        ):
            word = word[:-1]
        canonical_words.append(word)
    return canonical_words


def _contains_word_sequence(words: list[str], sequence: list[str]) -> bool:
    return bool(sequence) and any(
        words[index:index + len(sequence)] == sequence
        for index in range(len(words) - len(sequence) + 1)
    )


def _product_query_words(question: str) -> list[str]:
    return [
        word
        for word in _canonical_product_words(question)
        if word not in _PRODUCT_QUERY_STOP_WORDS
        and not re.fullmatch(r"\d+(?:st|nd|rd|th)?", word)
    ]


def _requested_date(question: str) -> tuple[bool, date | None, str | None]:
    if re.search(r"\btoday\b", question, flags=re.IGNORECASE):
        return True, date.today(), "today"

    date_patterns = (
        r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
        r"\b\d{1,2}/\d{1,2}/\d{4}\b",
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
        r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
        r"Dec(?:ember)?)\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b",
        r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
        r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
        r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)(?:,?\s+\d{4})?\b",
    )
    for pattern in date_patterns:
        match = re.search(pattern, question, flags=re.IGNORECASE)
        if match:
            date_text = re.sub(
                r"(\d)(st|nd|rd|th)\b", r"\1", match.group(0), flags=re.IGNORECASE
            )
            parsed_date = pd.to_datetime(date_text, errors="coerce")
            return (
                True,
                None if pd.isna(parsed_date) else parsed_date.date(),
                match.group(0),
            )

    if re.search(r"\bdate\b", question, flags=re.IGNORECASE):
        return True, None, None
    return False, None, None


def _matched_product_names(frame: pd.DataFrame, query_words: list[str]) -> list[str]:
    if "Product" not in frame.columns or not query_words:
        return []

    product_names = (
        frame["Product"]
        .dropna()
        .astype(str)
        .str.strip()
        .loc[lambda values: values.ne("")]
        .drop_duplicates()
        .tolist()
    )
    matches: list[tuple[int, str]] = []
    for name in product_names:
        product_words = _canonical_product_words(name)
        if _contains_word_sequence(query_words, product_words):
            matches.append((len(product_words), name))
        elif _contains_word_sequence(product_words, query_words):
            matches.append((len(query_words), name))

    if not matches:
        return []
    best_match_length = max(score for score, _ in matches)
    return [name for score, name in matches if score == best_match_length]


def _product_question_answer(
    frame: pd.DataFrame,
    question: str,
    query_words: list[str],
    requested_date: date | None,
    date_was_requested: bool,
    date_text: str | None,
) -> str:
    product_label = " ".join(word.capitalize() for word in query_words)
    if "Product" not in frame.columns:
        return "Product-specific analysis is unavailable because the required 'Product' column is missing."

    product_names = _matched_product_names(frame, query_words)
    if not product_names:
        date_label = (
            f" on {requested_date.isoformat()}"
            if requested_date is not None
            else f" on '{date_text}'" if date_text else ""
        )
        return (
            f"No matching records were found for product '{product_label}'"
            f"{date_label}."
        )

    normalized_names = {
        tuple(_canonical_product_words(name))
        for name in product_names
    }
    product_words = frame["Product"].map(
        lambda value: tuple(_canonical_product_words(str(value)))
        if pd.notna(value)
        else ()
    )
    matching_rows = frame.loc[product_words.isin(normalized_names)]
    matched_label = ", ".join(product_names)

    if date_was_requested:
        if requested_date is None:
            if date_text:
                return (
                    f"The requested date '{date_text}' is invalid. "
                    "Use a valid date such as YYYY-MM-DD."
                )
            return "Please provide a specific date or ask for today."
        if "Date" not in matching_rows.columns:
            return (
                f"Date-specific analysis for {matched_label} is unavailable "
                "because the required 'Date' column is missing."
            )
        parsed_dates = pd.to_datetime(matching_rows["Date"], errors="coerce")
        matching_rows = matching_rows.loc[
            parsed_dates.dt.strftime("%Y-%m-%d") == requested_date.isoformat()
        ]
        if matching_rows.empty:
            date_label = (
                f"today ({requested_date.isoformat()})"
                if date_text == "today"
                else requested_date.isoformat()
            )
            return (
                f"No matching records were found for {matched_label} "
                f"on {date_label}."
            )

    normalized_question = question.casefold()
    if re.search(r"\bcit(?:y|ies)\b", normalized_question):
        if "City" not in matching_rows.columns:
            return (
                f"City information for {matched_label} is unavailable "
                "because the required 'City' column is missing."
            )
        cities = sorted(
            {
                str(value).strip()
                for value in matching_rows["City"]
                if pd.notna(value) and str(value).strip()
            },
            key=str.casefold,
        )
        if not cities:
            return f"No city values were found for {matched_label}."
        return f"Sales for {matched_label} were recorded in: {', '.join(cities)}."

    asks_average = bool(re.search(r"\baverage|avg\b", normalized_question))
    asks_units = bool(
        re.search(r"\bhow many\b|\bunits?\b|\bquantit(?:y|ies)\b", normalized_question)
    )
    metric_column = "Units_Sold" if asks_units else "Total_Sales"
    metric_label = (
        "Average units sold per record"
        if asks_average and asks_units
        else "Average revenue per record"
        if asks_average
        else "Units sold"
        if asks_units
        else "Revenue"
    )
    if metric_column not in matching_rows.columns:
        return (
            f"{metric_label} for {matched_label} is unavailable because "
            f"the required '{metric_column}' column is missing."
        )

    values = _numeric_column(matching_rows, metric_column).dropna()
    if values.empty:
        return f"{metric_label} for {matched_label} is unavailable; no numeric values were found."
    result = float(values.mean() if asks_average else values.sum())
    if not math.isfinite(result):
        return f"{metric_label} for {matched_label} is unavailable; the result is not finite."
    return f"{metric_label} for {matched_label}: {_format_number(result)}."


def _answer_dataset_question(frame: pd.DataFrame, question: str) -> str | None:
    normalized = " ".join(question.lower().split())
    student_answer = _student_question_answer(frame, question)
    if student_answer is not None:
        return student_answer
    employee_answer = _employee_question_answer(frame, question)
    if employee_answer is not None:
        return employee_answer

    date_was_requested, requested_date, date_text = _requested_date(question)
    query_words = _product_query_words(question)
    has_product_question_intent = bool(
        re.search(
            r"\b(?:sales?|revenue|amount|units?|sold|city|cities|date|today)\b",
            normalized,
        )
    )
    product_metric_column = (
        "Units_Sold"
        if re.search(r"\b(?:how many|units?|quantity|quantities)\b", normalized)
        else "Total_Sales"
    )
    asks_product_city = bool(re.search(r"\bcit(?:y|ies)\b", normalized))
    can_answer_product_question = (
        "Product" in frame.columns
        and has_product_question_intent
        and (
            (asks_product_city and "City" in frame.columns)
            or product_metric_column in frame.columns
        )
        and (not date_was_requested or "Date" in frame.columns)
    )
    if query_words and can_answer_product_question:
        return _product_question_answer(
            frame,
            question,
            query_words,
            requested_date,
            date_was_requested,
            date_text,
        )

    asks_for_a_specific_date = bool(
        re.search(
            r"\b(?:specific|particular)\s+date\b|\bon\s+(?:a|the)\s+date\b",
            normalized,
        )
    )
    if date_was_requested and (
        requested_date is not None
        or date_text is not None
        or asks_for_a_specific_date
    ) and "Total_Sales" in frame.columns and "Date" in frame.columns:
        if requested_date is None:
            if date_text:
                return (
                    f"The requested date '{date_text}' is invalid. "
                    "Use a valid date such as YYYY-MM-DD."
                )
            return "Please provide a specific date or ask for today."
        parsed_dates = pd.to_datetime(frame["Date"], errors="coerce")
        dated_frame = frame.loc[
            parsed_dates.dt.strftime("%Y-%m-%d") == requested_date.isoformat()
        ]
        if dated_frame.empty:
            date_label = (
                f"today ({requested_date.isoformat()})"
                if date_text == "today"
                else requested_date.isoformat()
            )
            return f"No matching records were found on {date_label}."
        frame = dated_frame

    analysis = _analyze_dataset(frame)
    asks_about_sales = bool(
        re.search(r"\b(?:revenue|sales|amount|order value)\b", normalized)
    )
    if re.search(r"\bcategor(?:y|ies)\b", normalized) and re.search(
        r"\b(?:average|avg)\b", normalized
    ) and asks_about_sales:
        if "Category" in frame.columns and "Total_Sales" in frame.columns:
            category_labels = (
                frame["Category"]
                .astype("string")
                .fillna("Unspecified")
                .str.strip()
                .replace("", "Unspecified")
            )
            grouped = pd.DataFrame(
                {
                    "category": category_labels,
                    "revenue": _numeric_column(frame, "Total_Sales"),
                }
            ).dropna(subset=["revenue"])
            averages = grouped.groupby("category", sort=False)["revenue"].mean()
            if averages.empty:
                return "Average category revenue is unavailable; no numeric sales were found."
            values = "; ".join(
                f"{name}: {_format_number(float(value))}"
                for name, value in averages.items()
            )
            return f"Average revenue per record by category: {values}."

    if re.search(r"\bcategor(?:y|ies)\b", normalized) and any(
        word in normalized
        for word in ("revenue", "sales", "highest", "most", "total", "breakdown")
    ):
        if analysis.category_revenue is not None:
            values = "; ".join(
                f"{item.category}: {_format_number(item.revenue)}"
                for item in analysis.category_revenue
            )
            return f"Revenue by category: {values}."

    category_aggregate_words = bool(
        re.search(
            r"\b(?:count|how many|unique|distinct|total|sum|average|avg|mean|"
            r"highest|maximum|max|lowest|minimum|min|sort|top|bottom|group|by)\b",
            normalized,
        )
    )
    if re.search(r"\bcategor(?:y|ies)\b", normalized) and not category_aggregate_words:
        if "Category" in frame.columns:
            values = sorted(
                {
                    str(value).strip()
                    for value in frame["Category"]
                    if pd.notna(value) and str(value).strip()
                },
                key=str.casefold,
            )
            return (
                "Categories in this dataset: " + ", ".join(values) + "."
                if values
                else "No category values were found in this dataset."
            )

    if (
        re.search(r"\b(?:average|avg)\b", normalized)
        and re.search(r"\b(?:order\s+value|revenue|sales)\b", normalized)
        and not re.search(r"\bproducts?\b", normalized)
    ):
        if "Total_Sales" in frame.columns:
            values = _numeric_column(frame, "Total_Sales").dropna()
            if values.empty:
                return "Average revenue is unavailable; no numeric sales values were found."
            return f"Average revenue per record: {_format_number(float(values.mean()))}."

    if (
        re.search(r"\b(?:how many|count|number of)\b", normalized)
        and re.search(r"\b(?:records?|rows?|entries|observations)\b", normalized)
        and not _question_requires_query_plan(normalized)
    ):
        return f"Records: {len(frame.index)}."

    if re.search(r"\b(?:summary|summarize|summarise|overview)\b", normalized) or re.search(
        r"\b(?:describe|summarize|summarise)\s+(?:the|this)\s+dataset\b",
        normalized,
    ):
        if (
            analysis.total_revenue is None
            and analysis.total_units_sold is None
            and analysis.student_metrics is None
            and analysis.employee_metrics is None
        ):
            profile_summary = "; ".join(
                f"{column.name} ({column.data_type}, {column.unique_count} unique, "
                f"{column.missing_count} missing"
                + (
                    f", min={column.minimum}, max={column.maximum}, "
                    f"average={column.average}"
                    if column.average is not None
                    else ""
                )
                + ")"
                for column in analysis.profile.columns[:30]
            )
            return (
                f"Dataset summary: {analysis.profile.row_count} rows; "
                f"{analysis.profile.column_count} columns; {profile_summary}."
            )
        summary_parts = [
            f"{len(frame.index)} rows",
            f"{len(frame.columns)} columns",
            "columns: " + ", ".join(str(column) for column in frame.columns[:30]),
        ]
        if len(frame.columns) > 30:
            summary_parts.append(
                f"{len(frame.columns) - 30} additional columns omitted"
            )
        if analysis.total_revenue is not None:
            summary_parts.append(
                f"total revenue {_format_number(analysis.total_revenue)}"
            )
        if analysis.total_units_sold is not None:
            summary_parts.append(
                f"total units sold {_format_number(analysis.total_units_sold)}"
            )
        if analysis.category_revenue is not None:
            summary_parts.append(
                f"{len(analysis.category_revenue)} categories with sales"
            )
        if analysis.student_metrics is not None:
            student_metrics = analysis.student_metrics
            if student_metrics.total_students is not None:
                summary_parts.append(
                    f"total students {student_metrics.total_students}"
                )
            if student_metrics.average_marks is not None:
                summary_parts.append(
                    f"average marks {_format_number(student_metrics.average_marks)}"
                )
            if student_metrics.highest_marks is not None:
                summary_parts.append(
                    f"highest marks {_format_number(student_metrics.highest_marks)}"
                )
            if student_metrics.average_attendance is not None:
                summary_parts.append(
                    "average attendance "
                    f"{_format_number(student_metrics.average_attendance)}"
                )
        if analysis.employee_metrics is not None:
            employee_metrics = analysis.employee_metrics
            if employee_metrics.total_employees is not None:
                summary_parts.append(
                    f"total employees {employee_metrics.total_employees}"
                )
            if employee_metrics.average_salary is not None:
                summary_parts.append(
                    f"average salary {_format_number(employee_metrics.average_salary)}"
                )
            if employee_metrics.highest_salary is not None:
                summary_parts.append(
                    f"highest salary {_format_number(employee_metrics.highest_salary)}"
                )
        return "Dataset summary: " + "; ".join(summary_parts) + "."

    if "product" in normalized and asks_about_sales and re.search(
        r"\b(?:average|avg)\b",
        normalized,
    ):
        if "Product" in frame.columns and "Total_Sales" in frame.columns:
            grouped = pd.DataFrame(
                {
                    "product": frame["Product"].astype("string").fillna("Unspecified").str.strip(),
                    "revenue": _numeric_column(frame, "Total_Sales"),
                }
            ).dropna(subset=["revenue"])
            averages = grouped.groupby("product", sort=False)["revenue"].mean()
            if averages.empty:
                return "Average product revenue is unavailable; no numeric sales values were found."
            values = "; ".join(
                f"{name}: {_format_number(float(value))}"
                for name, value in averages.items()
            )
            return f"Average revenue per record by product: {values}."

    if (
        "product" in normalized
        and asks_about_sales
        and re.search(r"\b(?:top|highest|best)\b", normalized)
    ):
        if analysis.highest_revenue_product is not None:
            product = analysis.highest_revenue_product
            return (
                f"{product.name} has the highest product revenue at "
                f"{_format_number(product.revenue)}."
            )

    if (
        "city" in normalized
        and asks_about_sales
        and re.search(r"\b(?:top|highest|best)\b", normalized)
    ):
        if analysis.highest_revenue_city is not None:
            city = analysis.highest_revenue_city
            return (
                f"{city.name} has the highest city revenue at "
                f"{_format_number(city.revenue)}."
            )

    asks_for_revenue_trend = bool(
        re.search(r"\b(?:trend|over time)\b", normalized)
        or (
            re.search(r"\b(?:date|month)\b", normalized)
            and re.search(r"\b(?:revenue|sales)\b", normalized)
        )
    )
    if asks_for_revenue_trend:
        if analysis.revenue_over_time is not None:
            values = "; ".join(
                f"{point.date}: {_format_number(point.revenue)}"
                for point in analysis.revenue_over_time[:20]
            )
            suffix = " (showing the first 20 periods)" if len(analysis.revenue_over_time) > 20 else ""
            return f"Revenue over time: {values}{suffix}."

    if re.search(
        r"\b(?:units?\s+sold|units?|quantit(?:y|ies))\b",
        normalized,
    ) and not re.search(r"\b(?:unit\s+(?:price|cost|weight))\b", normalized):
        if analysis.total_units_sold is not None:
            if re.search(r"\baverage|avg\b", normalized):
                numeric_units = _numeric_column(frame, "Units_Sold").dropna()
                if numeric_units.empty:
                    return "Average units sold per record is unavailable; no numeric values were found."
                return (
                    "Average units sold per record: "
                    f"{_format_number(float(numeric_units.mean()))}."
                )
            return f"Total units sold: {_format_number(analysis.total_units_sold)}."

    if (
        re.search(r"\b(?:how many|count|number of)\b", normalized)
        and re.search(r"\b(?:rows?|columns?|fields?)\b", normalized)
        and not _question_requires_query_plan(normalized)
    ):
        return (
            f"This dataset has {len(frame.index)} rows and "
            f"{len(frame.columns)} columns."
        )

    if (
        "revenue" in normalized
        or "sales" in normalized
        or re.search(r"\border\s+value\b", normalized)
    ):
        if analysis.total_revenue is not None:
            if re.search(r"\baverage|avg\b", normalized):
                numeric_revenue = _numeric_column(frame, "Total_Sales").dropna()
                if numeric_revenue.empty:
                    return "Average revenue per record is unavailable; no numeric values were found."
                return (
                    "Average revenue per record: "
                    f"{_format_number(float(numeric_revenue.mean()))}."
                )
            return f"Total revenue: {_format_number(analysis.total_revenue)}."

    return _generic_numeric_question_answer(frame, question)


def _pandas_facts_for_question(
    frame: pd.DataFrame,
    question: str,
    history: list[dict[str, str]],
) -> str | None:
    normalized = " ".join(question.lower().split())
    legacy_group_question = bool(
        (
            "Category" in frame.columns
            and "Total_Sales" in frame.columns
            and re.search(r"\bcategor(?:y|ies)\b", normalized)
            and re.search(r"\b(?:revenue|sales)\b", normalized)
        )
        or (
            "Department" in frame.columns
            and re.search(r"\b(?:employee|employees|staff)\b", normalized)
            and re.search(r"\bdepartment\b", normalized)
            and re.search(r"\b(?:each|count|how many)\b", normalized)
        )
        or (
            "Total_Sales" in frame.columns
            and "Date" in frame.columns
            and re.search(r"\b(?:revenue|sales)\b", normalized)
            and re.search(r"\b(?:date|month|trend|over time)\b", normalized)
        )
    )
    if _question_requires_query_plan(question) and not legacy_group_question:
        return None

    query_words = _product_query_words(question)
    has_product_intent = bool(
        re.search(
            r"\b(?:sales?|revenue|amount|units?|sold|city|cities|date|today)\b",
            normalized,
        )
    )
    if query_words and has_product_intent:
        return _answer_dataset_question(frame, question)

    asks_for_all_products = bool(
        re.search(r"\b(?:all products|overall|entire dataset|whole dataset)\b", normalized)
    )
    asks_for_category_breakdown = bool(
        re.search(r"\bcategor(?:y|ies)\b", normalized)
    )
    if asks_for_all_products or asks_for_category_breakdown:
        return _answer_dataset_question(frame, question)

    previous_user_question = next(
        (
            message["message"]
            for message in reversed(history)
            if message.get("role") == "user"
        ),
        None,
    )
    if previous_user_question:
        previous_words = _product_query_words(previous_user_question)
        previous_normalized = previous_user_question.casefold()
        previous_has_product_intent = bool(
            re.search(
                r"\b(?:sales?|revenue|amount|units?|sold|city|cities|date|today)\b",
                previous_normalized,
            )
        )
        if previous_words and previous_has_product_intent:
            products = _matched_product_names(frame, previous_words)
            carried_product = " ".join(products or previous_words)
            return _answer_dataset_question(
                frame,
                f"{question} {carried_product}",
            )

    return _answer_dataset_question(frame, question)


@router.post("/upload", response_model=DatasetUploadResponse)
def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DatasetUploadResponse:
    filename, extension, frame, source_fingerprint, content = _read_uploaded_dataset(file)
    column_names = list(frame.columns)
    preview_rows = _preview_rows(frame)
    analysis = _analyze_dataset(frame)
    context_documents, context_truncated = _dataset_context_chunks(
        frame,
        filename,
        analysis,
    )

    try:
        user = db.scalar(select(User).where(User.email == DEMO_USER_EMAIL))
        if user is None:
            user = User(email=DEMO_USER_EMAIL, full_name=DEMO_USER_NAME)
            db.add(user)
            db.flush()

        dataset = UploadedDataset(
            user_id=user.id,
            original_filename=filename,
            file_type=extension,
            row_count=len(frame.index),
            column_count=len(column_names),
        )
        db.add(dataset)
        db.flush()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not save uploaded dataset metadata")
        raise HTTPException(
            status_code=503,
            detail="The dataset was analyzed, but its metadata could not be saved.",
        ) from exc

    try:
        _persist_dataset_content(dataset.id, content)
    except HTTPException:
        db.rollback()
        raise

    try:
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        try:
            if db.get(UploadedDataset, dataset.id) is None:
                _remove_dataset_content(dataset.id)
        except SQLAlchemyError:
            logger.exception(
                "Could not verify dataset metadata after a failed commit; "
                "retaining its persistent file"
            )
        logger.exception("Could not save uploaded dataset metadata")
        raise HTTPException(
            status_code=503,
            detail="The dataset was analyzed, but its metadata could not be saved.",
        ) from exc

    try:
        db.refresh(dataset)
    except SQLAlchemyError as exc:
        logger.exception("Could not refresh saved dataset metadata")
        raise HTTPException(
            status_code=503,
            detail="The dataset was saved, but its metadata could not be refreshed.",
        ) from exc

    rag_status = "ready"
    rag_message = None
    try:
        index_result = replace_dataset_index(
            dataset.id,
            source_fingerprint,
            context_documents,
            truncated=context_truncated,
        )
        if index_result.truncated:
            rag_status = "partial"
            rag_message = (
                "The dataset was uploaded, but vector search is limited to a bounded "
                "subset of its rows. Exact Pandas calculations still use the full file."
            )
    except RAGServiceError as exc:
        rag_status = "unavailable"
        rag_message = str(exc)
        logger.warning(
            "Dataset %s was saved without a ready RAG index (%s)",
            dataset.id,
            type(exc).__name__,
        )

    return DatasetUploadResponse(
        id=dataset.id,
        original_filename=dataset.original_filename,
        file_type=dataset.file_type,
        row_count=dataset.row_count,
        column_count=dataset.column_count,
        column_names=column_names,
        preview_rows=preview_rows,
        analysis=analysis,
        rag_status=rag_status,
        rag_message=rag_message,
    )


def _owned_dataset(db: Session, dataset_id: int) -> UploadedDataset | None:
    return db.scalar(
        select(UploadedDataset)
        .join(User)
        .where(
            UploadedDataset.id == dataset_id,
            User.email == DEMO_USER_EMAIL,
        )
    )


@router.put("/{dataset_id}/index", response_model=DatasetIndexResponse)
def reindex_dataset(
    dataset_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DatasetIndexResponse:
    try:
        dataset = _owned_dataset(db, dataset_id)
    except SQLAlchemyError as exc:
        logger.exception("Could not verify dataset ownership for reindex")
        raise HTTPException(
            status_code=503,
            detail="Could not verify the dataset before reindexing.",
        ) from exc
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    filename, extension, frame, source_fingerprint, content = _read_uploaded_dataset(file)
    previous_content = _read_persisted_dataset_content(dataset_id)
    analysis = _analyze_dataset(frame)
    context_documents, context_truncated = _dataset_context_chunks(
        frame,
        filename,
        analysis,
    )
    try:
        index_result = replace_dataset_index(
            dataset_id,
            source_fingerprint,
            context_documents,
            truncated=context_truncated,
        )
    except RAGServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    _persist_dataset_content(dataset_id, content)
    try:
        dataset.original_filename = filename
        dataset.file_type = extension
        dataset.row_count = len(frame.index)
        dataset.column_count = len(frame.columns)
        db.execute(delete(ChatHistory).where(ChatHistory.dataset_id == dataset_id))
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        storage_restored = True
        try:
            if previous_content is None:
                storage_restored = _remove_dataset_content(dataset_id)
            else:
                _persist_dataset_content(dataset_id, previous_content)
        except HTTPException:
            storage_restored = False
            logger.exception(
                "Could not restore the previous file for dataset %s",
                dataset_id,
            )
        logger.exception("Vector index was updated but dataset metadata could not be saved")
        detail = (
            "The vector index was updated, but MySQL metadata could not be saved. "
            "Retry indexing before continuing the conversation."
        )
        if not storage_restored:
            detail += " The previous persistent upload could not be restored."
        raise HTTPException(
            status_code=503,
            detail=detail,
        ) from exc

    rag_status = "partial" if index_result.truncated else "ready"
    rag_message = (
        "Vector search is limited to a bounded subset of the dataset rows."
        if index_result.truncated
        else None
    )
    return DatasetIndexResponse(
        dataset_id=dataset_id,
        indexed_chunks=index_result.indexed_chunks,
        rag_status=rag_status,
        rag_message=rag_message,
    )


@router.delete("/{dataset_id}/index")
def remove_dataset_index(
    dataset_id: int,
    db: Session = Depends(get_db),
) -> dict[str, str | bool]:
    try:
        dataset = _owned_dataset(db, dataset_id)
    except SQLAlchemyError as exc:
        logger.exception("Could not verify dataset ownership for index deletion")
        raise HTTPException(
            status_code=503,
            detail="Could not verify the dataset before deleting its index.",
        ) from exc
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    try:
        deleted = delete_dataset_index(dataset_id)
    except RAGServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "deleted" if deleted else "not_found", "deleted": deleted}


@router.post("/ask", response_model=DatasetQuestionResponse)
def ask_dataset(
    file: UploadFile = File(...),
    dataset_id: int = Form(...),
    question: str = Form(..., min_length=1, max_length=500),
    db: Session = Depends(get_db),
) -> DatasetQuestionResponse:
    filename, _, frame, source_fingerprint, _ = _read_uploaded_dataset(file)
    normalized_question = question.strip()
    if not normalized_question:
        raise HTTPException(status_code=400, detail="Enter a question about the dataset.")

    try:
        dataset = _owned_dataset(db, dataset_id)
    except SQLAlchemyError as exc:
        logger.exception("Could not verify dataset ownership for chat")
        raise HTTPException(
            status_code=503,
            detail="Could not verify the dataset before answering.",
        ) from exc
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    if (
        dataset.row_count != len(frame.index)
        or dataset.column_count != len(frame.columns)
    ):
        raise HTTPException(
            status_code=409,
            detail="The selected file does not match the stored dataset metadata.",
        )

    try:
        recent_messages = db.scalars(
            select(ChatHistory)
            .where(
                ChatHistory.dataset_id == dataset_id,
                ChatHistory.user_id == dataset.user_id,
            )
            .order_by(ChatHistory.created_at.desc(), ChatHistory.id.desc())
            .limit(12)
        ).all()
    except SQLAlchemyError as exc:
        logger.exception("Could not load dataset conversation history")
        raise HTTPException(
            status_code=503,
            detail="Could not load the conversation history for this dataset.",
        ) from exc

    history = [
        {"role": message.role, "message": message.message}
        for message in reversed(recent_messages)
        if message.role in {"user", "assistant"}
    ]
    pandas_facts = _pandas_facts_for_question(
        frame,
        normalized_question,
        history,
    )
    try:
        needs_rag = pandas_facts is None
        if needs_rag:
            analysis = _analyze_dataset(frame)
            plan = plan_dataset_question(
                normalized_question,
                analysis.profile.model_dump(mode="json"),
                history,
            )
            pandas_facts = execute_dataset_query(frame, plan)
            needs_rag = plan.action == "explain" or plan.needs_explanation

        if needs_rag:
            answer = _answer_with_dataset_rag(
                dataset_id,
                source_fingerprint,
                filename,
                frame,
                normalized_question,
                pandas_facts,
                history,
            )
        else:
            if pandas_facts is None:
                raise DatasetQueryError("No exact result was produced for this query.")
            answer = pandas_facts
    except DatasetQueryError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not safely apply that query to this dataset: {exc}",
        ) from exc
    except RAGIndexNotFoundError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RAGServiceError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        db.add_all(
            [
                ChatHistory(
                    user_id=dataset.user_id,
                    dataset_id=dataset_id,
                    role="user",
                    message=normalized_question,
                ),
                ChatHistory(
                    user_id=dataset.user_id,
                    dataset_id=dataset_id,
                    role="assistant",
                    message=answer,
                ),
            ]
        )
        db.commit()
    except SQLAlchemyError as exc:
        db.rollback()
        logger.exception("Could not save dataset conversation history")
        raise HTTPException(
            status_code=503,
            detail="The answer was generated, but conversation history could not be saved.",
        ) from exc

    return DatasetQuestionResponse(answer=answer)


def _answer_with_dataset_rag(
    dataset_id: int,
    source_fingerprint: str,
    filename: str,
    frame: pd.DataFrame,
    question: str,
    pandas_facts: str | None,
    history: list[dict[str, str]],
) -> str:
    try:
        return answer_with_rag(
            dataset_id,
            source_fingerprint,
            question,
            pandas_facts,
            history,
        )
    except RAGIndexNotFoundError:
        logger.info(
            "Rebuilding dataset %s index with local embeddings",
            dataset_id,
        )
        context_documents, context_truncated = _dataset_context_chunks(
            frame,
            filename,
            _analyze_dataset(frame),
        )
        replace_dataset_index(
            dataset_id,
            source_fingerprint,
            context_documents,
            truncated=context_truncated,
        )
        return answer_with_rag(
            dataset_id,
            source_fingerprint,
            question,
            pandas_facts,
            history,
        )
