import unittest
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd
from fastapi import HTTPException, UploadFile
from app.main import app
from sqlalchemy import create_engine, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.dataset_query import DatasetQueryPlan
from app.datasets import (
    DEMO_USER_EMAIL,
    MAX_UPLOAD_BYTES,
    _answer_dataset_question,
    _analyze_dataset,
    _dataset_context_chunks,
    _dataset_storage_path,
    ask_dataset,
    remove_dataset_index,
    reindex_dataset,
    upload_dataset,
)
from app.models import ChatHistory, UploadedDataset, User
from app.rag import (
    DatasetIndexResult,
    RAGIndexNotFoundError,
    RAGServiceError,
)


class DatasetUploadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.upload_storage = TemporaryDirectory()
        self.addCleanup(self.upload_storage.cleanup)
        storage_patch = patch(
            "app.datasets.UPLOAD_STORAGE_DIRECTORY",
            Path(self.upload_storage.name),
        )
        storage_patch.start()
        self.addCleanup(storage_patch.stop)
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.session_factory = sessionmaker(bind=self.engine, class_=Session)
        self.session = self.session_factory()

    def tearDown(self) -> None:
        self.session.close()
        Base.metadata.drop_all(bind=self.engine)
        self.engine.dispose()

    def upload(self, filename: str, content: bytes):
        uploaded_file = UploadFile(filename=filename, file=BytesIO(content))
        try:
            with patch(
                "app.datasets.replace_dataset_index",
                return_value=DatasetIndexResult(indexed_chunks=1, truncated=False),
            ):
                return upload_dataset(uploaded_file, self.session)
        finally:
            uploaded_file.file.close()

    def ask(self, question: str, content: bytes) -> str:
        frame = pd.read_csv(BytesIO(content))
        return _answer_dataset_question(frame, question)

    def test_upload_endpoint_is_registered(self) -> None:
        self.assertIn("/datasets/upload", app.openapi()["paths"])
        self.assertIn("/datasets/ask", app.openapi()["paths"])
        self.assertIn("/datasets/{dataset_id}/index", app.openapi()["paths"])

    def test_csv_upload_returns_preview_and_persists_metadata(self) -> None:
        content = b"order_id,revenue\nA-1,12.5\nB-2,20\n"
        result = self.upload(
            r"..\..\orders.csv",
            content,
        )

        self.assertEqual(result.original_filename, "orders.csv")
        self.assertEqual(result.file_type, "csv")
        self.assertEqual(result.row_count, 2)
        self.assertEqual(result.column_count, 2)
        self.assertEqual(result.column_names, ["order_id", "revenue"])
        self.assertEqual(result.preview_rows, [["A-1", "12.5"], ["B-2", "20.0"]])
        self.assertEqual(result.analysis.profile.row_count, 2)
        self.assertEqual(result.analysis.profile.column_count, 2)
        self.assertEqual(
            [column.name for column in result.analysis.profile.columns],
            ["order_id", "revenue"],
        )

        saved = self.session.scalar(select(UploadedDataset))
        user = self.session.scalar(select(User))
        self.assertIsNotNone(saved)
        self.assertIsNotNone(user)
        self.assertEqual(saved.original_filename, "orders.csv")
        self.assertEqual(saved.row_count, 2)
        self.assertEqual(saved.column_count, 2)
        self.assertEqual(user.email, DEMO_USER_EMAIL)
        self.assertEqual(_dataset_storage_path(result.id).read_bytes(), content)

    def test_upload_rolls_back_metadata_when_persistent_storage_fails(self) -> None:
        uploaded_file = UploadFile(
            filename="orders.csv",
            file=BytesIO(b"order_id,revenue\nA-1,12.5\n"),
        )
        try:
            with patch(
                "app.datasets._persist_dataset_content",
                side_effect=HTTPException(
                    status_code=503,
                    detail="The uploaded dataset could not be saved to persistent storage.",
                ),
            ):
                with self.assertRaises(HTTPException) as raised:
                    upload_dataset(uploaded_file, self.session)
        finally:
            uploaded_file.file.close()

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(
            self.session.scalar(select(func.count()).select_from(UploadedDataset)),
            0,
        )

    def test_xlsx_upload_returns_dataset_columns(self) -> None:
        workbook = BytesIO()
        pd.DataFrame({"city": ["Oslo"], "score": [7]}).to_excel(
            workbook,
            index=False,
            engine="openpyxl",
        )

        result = self.upload("cities.xlsx", workbook.getvalue())

        self.assertEqual(result.row_count, 1)
        self.assertEqual(result.column_names, ["city", "score"])
        self.assertEqual(result.preview_rows, [["Oslo", "7"]])

    def test_six_row_sales_upload_calculates_only_supported_metrics(self) -> None:
        content = (
            "Category,Total_Sales,Units_Sold,Customer\n"
            "Electronics,100,2,A\n"
            "Home,50,1,B\n"
            "Electronics,25,3,C\n"
            "Home,75,2,D\n"
            "Accessories,10,5,E\n"
            "Accessories,40,4,F\n"
        ).encode()

        result = self.upload("six-row-sales.csv", content)

        self.assertEqual(result.row_count, 6)
        self.assertEqual(result.column_count, 4)
        self.assertEqual(result.analysis.total_revenue, 300.0)
        self.assertEqual(result.analysis.total_units_sold, 17.0)
        self.assertEqual(
            [
                (item.category, item.revenue)
                for item in result.analysis.category_revenue
            ],
            [("Electronics", 125.0), ("Home", 125.0), ("Accessories", 50.0)],
        )
        self.assertEqual(
            set(result.analysis.unavailable_metrics),
            {"highest_revenue_product", "highest_revenue_city", "revenue_over_time"},
        )

    def test_analysis_includes_dataset_rankings_and_date_series(self) -> None:
        content = (
            "Date,Product,Category,Units_Sold,Unit_Price,City,Total_Sales\n"
            "2026-12-01,Laptop,Electronics,2,55000,Hyderabad,110000\n"
            "2026-12-02,Mouse,Accessories,10,500,Chennai,5000\n"
            "2026-12-03,Keyboard,Accessories,6,1200,Mumbai,7200\n"
            "2026-12-04,Phone,Electronics,3,12000,Hyderabad,36000\n"
            "2026-12-05,Headphones,Accessories,4,1000,Delhi,4000\n"
            "2026-12-06,Laptop,Electronics,5,11000,Bengaluru,55000\n"
        ).encode()

        result = self.upload("sample-sales.csv", content)
        analysis = result.analysis

        self.assertEqual(result.row_count, 6)
        self.assertEqual(result.column_count, 7)
        self.assertEqual(analysis.total_revenue, 217200.0)
        self.assertEqual(analysis.total_units_sold, 30.0)
        self.assertEqual(
            [(item.category, item.revenue) for item in analysis.category_revenue],
            [("Electronics", 201000.0), ("Accessories", 16200.0)],
        )
        self.assertEqual(
            (analysis.highest_revenue_product.name, analysis.highest_revenue_product.revenue),
            ("Laptop", 165000.0),
        )
        self.assertEqual(
            (analysis.highest_revenue_city.name, analysis.highest_revenue_city.revenue),
            ("Hyderabad", 146000.0),
        )
        self.assertEqual(
            [(point.date, point.revenue) for point in analysis.revenue_over_time],
            [
                ("2026-12-01", 110000.0),
                ("2026-12-02", 5000.0),
                ("2026-12-03", 7200.0),
                ("2026-12-04", 36000.0),
                ("2026-12-05", 4000.0),
                ("2026-12-06", 55000.0),
            ],
        )

    def test_student_dataset_metrics_use_detected_columns(self) -> None:
        content = (
            "Student_ID,Marks,Attendance\n"
            "S-001,80,90\n"
            "S-002,95,80\n"
            "S-002,65,\n"
        ).encode()

        result = self.upload("students.csv", content)

        self.assertEqual(result.analysis.total_revenue, None)
        self.assertEqual(result.analysis.total_units_sold, None)
        self.assertEqual(
            result.analysis.student_metrics.model_dump(),
            {
                "total_students": 2,
                "average_marks": 80.0,
                "highest_marks": 95.0,
                "average_attendance": 85.0,
            },
        )
        self.assertIsNone(result.analysis.employee_metrics)

    def test_employee_dataset_metrics_include_department_counts(self) -> None:
        content = (
            "Employee ID,Salary,Department\n"
            "E-001,70000,Engineering\n"
            "E-002,90000,Engineering\n"
            "E-003,110000,Sales\n"
        ).encode()

        result = self.upload("employees.csv", content)

        self.assertEqual(result.analysis.total_revenue, None)
        self.assertEqual(result.analysis.total_units_sold, None)
        self.assertIsNone(result.analysis.student_metrics)
        self.assertEqual(
            result.analysis.employee_metrics.model_dump(),
            {
                "total_employees": 3,
                "average_salary": 90000.0,
                "highest_salary": 110000.0,
                "department_employee_counts": [
                    {"department": "Engineering", "employee_count": 2},
                    {"department": "Sales", "employee_count": 1},
                ],
            },
        )

    def test_questions_use_pandas_for_student_employee_and_generic_datasets(self) -> None:
        student = pd.DataFrame(
            {
                "Student_ID": ["S-001", "S-002", "S-002"],
                "Marks": [80, 95, 65],
                "Attendance": [90, 80, None],
            }
        )
        self.assertEqual(
            _answer_dataset_question(student, "How many students are there?"),
            "Total students: 2.",
        )
        self.assertEqual(
            _answer_dataset_question(student, "What is the average marks?"),
            "Average marks: 80.",
        )
        self.assertEqual(
            _answer_dataset_question(student, "What are the highest marks?"),
            "Highest marks: 95.",
        )
        self.assertEqual(
            _answer_dataset_question(student, "What is average attendance?"),
            "Average attendance: 85.",
        )

        employee = pd.DataFrame(
            {
                "Employee ID": ["E-001", "E-002", "E-003"],
                "Salary": [70000, 90000, 110000],
                "Department": ["Engineering", "Engineering", "Sales"],
            }
        )
        self.assertEqual(
            _answer_dataset_question(employee, "How many employees are there?"),
            "Total employees: 3.",
        )
        self.assertEqual(
            _answer_dataset_question(employee, "What is the average salary?"),
            "Average salary: 90,000.",
        )
        self.assertEqual(
            _answer_dataset_question(employee, "What is the highest salary?"),
            "Highest salary: 110,000.",
        )
        self.assertEqual(
            _answer_dataset_question(employee, "How many employees are in each department?"),
            "Employees by department: Engineering: 2; Sales: 1.",
        )

        other = pd.DataFrame({"Age": [20, 30, 40], "Income": [100, 200, 300]})
        self.assertEqual(
            _answer_dataset_question(other, "What is the average Age?"),
            "Average age: 30.",
        )
        self.assertEqual(
            _answer_dataset_question(other, "What is the highest Income?"),
            "Highest income: 300.",
        )

    def test_non_sales_metrics_are_added_to_rag_context(self) -> None:
        student = pd.DataFrame(
            {
                "Student_ID": ["S-001", "S-002"],
                "Marks": [80, 100],
                "Attendance": [90, 80],
            }
        )
        student_context, _ = _dataset_context_chunks(
            student,
            "students.csv",
            _analyze_dataset(student),
        )
        self.assertIn("average marks=90.0", student_context[0])
        self.assertIn("highest marks=100.0", student_context[0])
        self.assertIn("average attendance=85.0", student_context[0])
        self.assertIn("Detected columns: Student_ID (object", student_context[0])
        self.assertNotIn("Unavailable metric total_revenue", student_context[0])

        employee = pd.DataFrame(
            {
                "Employee ID": ["E-001", "E-002"],
                "Salary": [70000, 90000],
                "Department": ["Engineering", "Sales"],
            }
        )
        employee_context, _ = _dataset_context_chunks(
            employee,
            "employees.csv",
            _analyze_dataset(employee),
        )
        self.assertIn("average salary=80000.0", employee_context[0])
        self.assertIn("employees in Engineering=1", employee_context[0])

    def test_generic_questions_do_not_use_unrelated_sales_handlers(self) -> None:
        service_metrics = pd.DataFrame(
            {
                "Service Zone": ["North", "South"],
                "Quality Index": [80, 100],
                "Review Count": [4, 6],
            }
        )
        inventory = pd.DataFrame(
            {
                "Product": ["Chair", "Table"],
                "Weight": [10, 30],
                "Total_Sales": [100, 200],
            }
        )

        self.assertEqual(
            _answer_dataset_question(
                service_metrics,
                "What is the average Quality Index?",
            ),
            "Average quality index: 90.",
        )
        self.assertIsNone(
            _answer_dataset_question(
                inventory,
                "What is the average product weight?",
            )
        )

    def test_dataset_question_answers_use_uploaded_file_values(self) -> None:
        content = (
            "Category,Total_Sales,Units_Sold,Product\n"
            "Electronics,100,2,Speaker\n"
            "Accessories,20,3,Cable\n"
            "Electronics,50,5,Speaker\n"
        ).encode()
        answer = self.ask("Which product has the highest revenue?", content)

        self.assertEqual(answer, "Speaker has the highest product revenue at 150.")
        self.assertEqual(
            self.ask("Show revenue by category", content),
            "Revenue by category: Electronics: 150; Accessories: 20.",
        )
        self.assertEqual(
            self.ask("Show average revenue by category", content),
            (
                "Average revenue per record by category: "
                "Electronics: 75; Accessories: 20."
            ),
        )
        self.assertEqual(
            self.ask("What is average order value?", content),
            "Average revenue per record: 56.67.",
        )
        self.assertEqual(
            self.ask("Show average revenue by product", content),
            "Average revenue per record by product: Speaker: 75; Cable: 20.",
        )
        self.assertEqual(
            self.ask("Summarize this dataset", content),
            (
                "Dataset summary: 3 rows; 4 columns; columns: Category, "
                "Total_Sales, Units_Sold, Product; total revenue 170; "
                "total units sold 10; 2 categories with sales."
            ),
        )

    def test_chat_route_uses_dataset_scoped_rag_and_saves_turns(self) -> None:
        content = (
            b"Product,Total_Sales,Units_Sold\n"
            b"Laptop,100,2\n"
            b"Mouse,50,9\n"
        )
        dataset = self.upload("question-data.csv", content)
        uploaded_file = UploadFile(filename="question-data.csv", file=BytesIO(content))
        try:
            with (
                patch(
                    "app.datasets.plan_dataset_question",
                    return_value=DatasetQueryPlan(action="explain"),
                ),
                patch(
                    "app.datasets.answer_with_rag",
                    return_value="Laptop revenue is 100.",
                ) as answer_with_rag,
            ):
                result = ask_dataset(
                    uploaded_file,
                    dataset.id,
                    "What patterns are evident?",
                    self.session,
                )
        finally:
            uploaded_file.file.close()

        self.assertEqual(result.answer, "Laptop revenue is 100.")
        self.assertEqual(answer_with_rag.call_args.args[0], dataset.id)
        self.assertIn("Dataset profile: 2 records", answer_with_rag.call_args.args[3])
        follow_up_file = UploadFile(
            filename="question-data.csv",
            file=BytesIO(content),
        )
        try:
            with (
                patch(
                    "app.datasets.plan_dataset_question",
                    return_value=DatasetQueryPlan(action="explain"),
                ),
                patch(
                    "app.datasets.answer_with_rag",
                    return_value="The same laptop data has two units sold.",
                ) as answer_follow_up,
            ):
                follow_up = ask_dataset(
                    follow_up_file,
                    dataset.id,
                    "Can you expand on those patterns?",
                    self.session,
                )
        finally:
            follow_up_file.file.close()

        self.assertIn(
            {"role": "user", "message": "What patterns are evident?"},
            answer_follow_up.call_args.args[4],
        )
        self.assertIn(
            {"role": "assistant", "message": "Laptop revenue is 100."},
            answer_follow_up.call_args.args[4],
        )
        self.assertIn(
            "Dataset profile: 2 records",
            answer_follow_up.call_args.args[3],
        )
        self.assertEqual(follow_up.answer, "The same laptop data has two units sold.")
        saved = self.session.scalars(
            select(ChatHistory)
            .where(ChatHistory.dataset_id == dataset.id)
            .order_by(ChatHistory.id)
        ).all()
        self.assertEqual(
            [message.role for message in saved],
            ["user", "assistant", "user", "assistant"],
        )

    def test_chat_route_rejects_a_dataset_not_owned_by_demo_user(self) -> None:
        content = b"Product,Total_Sales\nLaptop,100\n"
        dataset = self.upload("question-data.csv", content)
        uploaded_file = UploadFile(filename="question-data.csv", file=BytesIO(content))
        try:
            with patch("app.datasets.answer_with_rag") as answer_with_rag:
                with self.assertRaises(HTTPException) as raised:
                    ask_dataset(
                        uploaded_file,
                        dataset.id + 100,
                        "What is laptop revenue?",
                        self.session,
                    )
        finally:
            uploaded_file.file.close()

        self.assertEqual(raised.exception.status_code, 404)
        answer_with_rag.assert_not_called()

    def test_exact_pandas_answer_bypasses_llm_and_is_saved_to_chat_history(self) -> None:
        content = b"Total_Sales,Units_Sold\n100,2\n50,1\n"
        dataset = self.upload("totals.csv", content)
        uploaded_file = UploadFile(filename="totals.csv", file=BytesIO(content))
        try:
            with patch("app.datasets.answer_with_rag") as answer_with_rag:
                result = ask_dataset(
                    uploaded_file,
                    dataset.id,
                    "What is total revenue?",
                    self.session,
                )
        finally:
            uploaded_file.file.close()

        self.assertEqual(result.answer, "Total revenue: 150.")
        answer_with_rag.assert_not_called()
        saved = self.session.scalars(
            select(ChatHistory)
            .where(ChatHistory.dataset_id == dataset.id)
            .order_by(ChatHistory.id)
        ).all()
        self.assertEqual(
            [(message.role, message.message) for message in saved],
            [
                ("user", "What is total revenue?"),
                ("assistant", "Total revenue: 150."),
            ],
        )

    def test_api_answers_student_employee_and_generic_numeric_questions_with_pandas(self) -> None:
        cases = (
            (
                "students.csv",
                b"Student_ID,Marks,Attendance\nS-001,80,90\nS-002,100,80\n",
                "What is the average marks?",
                "Average marks: 90.",
            ),
            (
                "employees.csv",
                b"Employee ID,Salary,Department\nE-001,70000,IT\nE-002,90000,HR\n",
                "What is the highest salary?",
                "Highest salary: 90,000.",
            ),
            (
                "survey.csv",
                b"Score,Region\n70,North\n90,South\n",
                "What is the average Score?",
                "Average score: 80.",
            ),
        )
        for filename, content, question, expected_answer in cases:
            with self.subTest(filename=filename):
                dataset = self.upload(filename, content)
                uploaded_file = UploadFile(
                    filename=filename,
                    file=BytesIO(content),
                )
                try:
                    with patch("app.datasets.answer_with_rag") as answer_with_rag:
                        result = ask_dataset(
                            uploaded_file,
                            dataset.id,
                            question,
                            self.session,
                        )
                finally:
                    uploaded_file.file.close()

                self.assertEqual(result.answer, expected_answer)
                answer_with_rag.assert_not_called()

    def test_api_uses_groq_plan_and_pandas_for_generic_filtered_aggregation(self) -> None:
        content = (
            b"Region,Output kWh,Machine Code\n"
            b"North,10,M-1\n"
            b"North,8,M-2\n"
            b"South,4,M-3\n"
        )
        dataset = self.upload("energy.csv", content)
        uploaded_file = UploadFile(filename="energy.csv", file=BytesIO(content))
        plan = DatasetQueryPlan(
            action="aggregate",
            column="Output kWh",
            aggregation="sum",
            filters=[
                {"column": "Region", "operator": "eq", "value": "North"}
            ],
        )
        try:
            with (
                patch(
                    "app.datasets.plan_dataset_question",
                    return_value=plan,
                ) as plan_question,
                patch("app.datasets.answer_with_rag") as answer_with_rag,
            ):
                result = ask_dataset(
                    uploaded_file,
                    dataset.id,
                    "What is the total output for North?",
                    self.session,
                )
        finally:
            uploaded_file.file.close()

        self.assertEqual(result.answer, "Sum of Output kWh: 18.")
        plan_question.assert_called_once()
        answer_with_rag.assert_not_called()
        saved = self.session.scalars(
            select(ChatHistory)
            .where(ChatHistory.dataset_id == dataset.id)
            .order_by(ChatHistory.id)
        ).all()
        self.assertEqual(saved[-1].message, "Sum of Output kWh: 18.")

    def test_api_maps_product_word_to_a_non_sales_measure(self) -> None:
        content = b"Product,Weight,Total_Sales\nChair,10,100\nTable,30,200\n"
        dataset = self.upload("inventory.csv", content)
        uploaded_file = UploadFile(filename="inventory.csv", file=BytesIO(content))
        plan = DatasetQueryPlan(
            action="aggregate",
            column="Weight",
            aggregation="mean",
        )
        try:
            with (
                patch(
                    "app.datasets.plan_dataset_question",
                    return_value=plan,
                ),
                patch("app.datasets.answer_with_rag") as answer_with_rag,
            ):
                result = ask_dataset(
                    uploaded_file,
                    dataset.id,
                    "What is the average product weight?",
                    self.session,
                )
        finally:
            uploaded_file.file.close()

        self.assertEqual(result.answer, "Mean of Weight: 20.")
        answer_with_rag.assert_not_called()

    def test_generic_question_planner_failure_returns_service_unavailable(self) -> None:
        content = b"Region,Output\nNorth,10\nSouth,4\n"
        dataset = self.upload("output.csv", content)
        uploaded_file = UploadFile(filename="output.csv", file=BytesIO(content))
        try:
            with (
                patch(
                    "app.datasets.plan_dataset_question",
                    side_effect=RAGServiceError(
                        "Groq question interpretation timed out after 30 seconds."
                    ),
                ),
                self.assertRaises(HTTPException) as raised,
            ):
                ask_dataset(
                    uploaded_file,
                    dataset.id,
                    "What is the total output for North?",
                    self.session,
                )
        finally:
            uploaded_file.file.close()

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("interpretation timed out", raised.exception.detail)
        self.assertEqual(
            self.session.scalar(
                select(func.count()).select_from(ChatHistory)
            ),
            0,
        )

    def test_open_question_rebuilds_an_old_or_missing_vector_index(self) -> None:
        content = b"Product,Total_Sales\nLaptop,100\n"
        dataset = self.upload("question-data.csv", content)
        uploaded_file = UploadFile(filename="question-data.csv", file=BytesIO(content))
        try:
            with (
                patch(
                    "app.datasets.plan_dataset_question",
                    return_value=DatasetQueryPlan(action="explain"),
                ),
                patch(
                    "app.datasets.answer_with_rag",
                    side_effect=[RAGIndexNotFoundError(), "Grounded response."],
                ) as answer_with_rag,
                patch(
                    "app.datasets.replace_dataset_index",
                    return_value=DatasetIndexResult(indexed_chunks=2, truncated=False),
                ) as replace_index,
            ):
                result = ask_dataset(
                    uploaded_file,
                    dataset.id,
                    "What patterns are evident?",
                    self.session,
                )
        finally:
            uploaded_file.file.close()

        self.assertEqual(result.answer, "Grounded response.")
        replace_index.assert_called_once()
        self.assertEqual(answer_with_rag.call_count, 2)

    def test_groq_failure_is_returned_as_a_service_unavailable_response(self) -> None:
        content = b"Product,Total_Sales\nLaptop,100\n"
        dataset = self.upload("question-data.csv", content)
        uploaded_file = UploadFile(filename="question-data.csv", file=BytesIO(content))
        try:
            with (
                patch(
                    "app.datasets.plan_dataset_question",
                    return_value=DatasetQueryPlan(action="explain"),
                ),
                patch(
                    "app.datasets.answer_with_rag",
                    side_effect=RAGServiceError(
                        "Groq answer generation timed out after 30 seconds. Please try again."
                    ),
                ),
            ):
                with self.assertRaises(HTTPException) as raised:
                    ask_dataset(
                        uploaded_file,
                        dataset.id,
                        "What patterns are evident?",
                        self.session,
                    )
        finally:
            uploaded_file.file.close()

        self.assertEqual(raised.exception.status_code, 503)
        self.assertIn("timed out", raised.exception.detail)

    def test_reindex_updates_metadata_and_clears_previous_chat_turns(self) -> None:
        dataset = self.upload("old.csv", b"Product,Total_Sales\nLaptop,100\n")
        user = self.session.scalar(select(User))
        self.session.add(
            ChatHistory(
                user_id=user.id,
                dataset_id=dataset.id,
                role="user",
                message="old question",
            )
        )
        self.session.commit()
        new_content = b"Product,Total_Sales\nLaptop,200\nMouse,50\n"
        uploaded_file = UploadFile(filename="replacement.csv", file=BytesIO(new_content))
        try:
            with patch(
                "app.datasets.replace_dataset_index",
                return_value=DatasetIndexResult(indexed_chunks=2, truncated=False),
            ):
                result = reindex_dataset(dataset.id, uploaded_file, self.session)
        finally:
            uploaded_file.file.close()

        self.assertEqual(result.rag_status, "ready")
        self.assertEqual(result.indexed_chunks, 2)
        saved_dataset = self.session.get(UploadedDataset, dataset.id)
        self.assertEqual(saved_dataset.original_filename, "replacement.csv")
        self.assertEqual(saved_dataset.row_count, 2)
        self.assertEqual(
            _dataset_storage_path(dataset.id).read_bytes(),
            new_content,
        )
        self.assertEqual(
            self.session.scalar(
                select(func.count()).select_from(ChatHistory).where(
                    ChatHistory.dataset_id == dataset.id
                )
            ),
            0,
        )

    def test_failed_reindex_restores_the_previous_persistent_upload(self) -> None:
        original_content = b"Product,Total_Sales\nLaptop,100\n"
        dataset = self.upload("original.csv", original_content)
        replacement_content = b"Product,Total_Sales\nLaptop,200\n"
        uploaded_file = UploadFile(
            filename="replacement.csv",
            file=BytesIO(replacement_content),
        )
        try:
            with (
                patch(
                    "app.datasets.replace_dataset_index",
                    return_value=DatasetIndexResult(indexed_chunks=1, truncated=False),
                ),
                patch.object(
                    self.session,
                    "commit",
                    side_effect=SQLAlchemyError("simulated metadata failure"),
                ),
            ):
                with self.assertRaises(HTTPException) as raised:
                    reindex_dataset(dataset.id, uploaded_file, self.session)
        finally:
            uploaded_file.file.close()

        self.assertEqual(raised.exception.status_code, 503)
        self.assertEqual(
            _dataset_storage_path(dataset.id).read_bytes(),
            original_content,
        )

    def test_delete_index_does_not_delete_dataset_metadata(self) -> None:
        dataset = self.upload("dataset.csv", b"Product,Total_Sales\nLaptop,100\n")
        with patch("app.datasets.delete_dataset_index", return_value=True):
            result = remove_dataset_index(dataset.id, self.session)

        self.assertTrue(result["deleted"])
        self.assertIsNotNone(self.session.get(UploadedDataset, dataset.id))

    def test_upload_succeeds_when_rag_provider_is_unavailable(self) -> None:
        uploaded_file = UploadFile(
            filename="no-key.csv",
            file=BytesIO(b"Product,Total_Sales\nLaptop,100\n"),
        )
        try:
            with patch(
                "app.datasets.replace_dataset_index",
                side_effect=RAGServiceError(
                    "Groq is not configured. Add GROQ_API_KEY to backend/.env."
                ),
            ):
                result = upload_dataset(uploaded_file, self.session)
        finally:
            uploaded_file.file.close()

        self.assertEqual(result.rag_status, "unavailable")
        self.assertIn("GROQ_API_KEY", result.rag_message)
        self.assertEqual(
            self.session.scalar(select(func.count()).select_from(UploadedDataset)),
            1,
        )

    def test_product_questions_filter_revenue_units_and_cities(self) -> None:
        today = date.today()
        yesterday = today - timedelta(days=1)
        content = (
            "Date,Product,Units_Sold,City,Total_Sales\n"
            f"{today.isoformat()},Laptop,2,Seattle,100\n"
            f"{today.isoformat()},Mouse,4,Seattle,25\n"
            f"{yesterday.isoformat()},Laptop,3,Portland,150\n"
            f"{yesterday.isoformat()},Phone,1,Seattle,200\n"
        ).encode()

        self.assertEqual(
            self.ask("What is the total laptop sales amount?", content),
            "Revenue for Laptop: 250.",
        )
        self.assertEqual(
            self.ask("How many laptops were sold?", content),
            "Units sold for Laptop: 5.",
        )
        self.assertEqual(
            self.ask("Which city sold laptops?", content),
            "Sales for Laptop were recorded in: Portland, Seattle.",
        )

    def test_product_sales_are_filtered_by_explicit_date_and_today(self) -> None:
        today = date.today()
        yesterday = today - timedelta(days=1)
        missing_date = today - timedelta(days=10)
        content = (
            "Date,Product,Units_Sold,City,Total_Sales\n"
            f"{today.isoformat()},Laptop,2,Seattle,100\n"
            f"{today.isoformat()},Mouse,4,Seattle,25\n"
            f"{yesterday.isoformat()},Laptop,3,Portland,150\n"
            f"{yesterday.isoformat()},Phone,1,Seattle,200\n"
        ).encode()

        self.assertEqual(
            self.ask(f"What were laptop sales on {yesterday.isoformat()}?", content),
            "Revenue for Laptop: 150.",
        )
        self.assertEqual(
            self.ask("What is total laptop sales today amount?", content),
            "Revenue for Laptop: 100.",
        )
        self.assertEqual(
            self.ask("What is total phone sales today amount?", content),
            f"No matching records were found for Phone on today ({today.isoformat()}).",
        )
        self.assertEqual(
            self.ask(f"What were laptop sales on {missing_date.isoformat()}?", content),
            f"No matching records were found for Laptop on {missing_date.isoformat()}.",
        )

    def test_unknown_product_question_never_returns_overall_revenue(self) -> None:
        content = (
            "Product,Total_Sales,Units_Sold\n"
            "Laptop,100,2\n"
            "Mouse,25,4\n"
        ).encode()

        self.assertEqual(
            self.ask("What is total tablet sales amount?", content),
            "No matching records were found for product 'Tablet'.",
        )

    def test_pandas_average_and_general_date_filter_are_exact(self) -> None:
        today = date.today()
        yesterday = today - timedelta(days=1)
        content = (
            "Date,Product,Total_Sales,Units_Sold\n"
            f"{today.isoformat()},Laptop,100,2\n"
            f"{yesterday.isoformat()},Mouse,50,4\n"
        ).encode()

        self.assertEqual(
            self.ask("What is average revenue?", content),
            "Average revenue per record: 75.",
        )
        self.assertEqual(
            self.ask(f"What was revenue on {today.isoformat()}?", content),
            "Total revenue: 100.",
        )
        self.assertEqual(
            self.ask("What was total sales today?", content),
            "Total revenue: 100.",
        )
        self.assertEqual(
            self.ask("Show revenue by date", content),
            (
                "Revenue over time: "
                f"{yesterday.isoformat()}: 50; {today.isoformat()}: 100."
            ),
        )

    def test_missing_analysis_columns_are_marked_unavailable(self) -> None:
        result = self.upload("products.csv", b"Product,Count\nWidget,2\n")

        self.assertIsNone(result.analysis.total_revenue)
        self.assertIsNone(result.analysis.total_units_sold)
        self.assertIsNone(result.analysis.category_revenue)
        self.assertIn("total_revenue", result.analysis.unavailable_metrics)
        self.assertIn("total_units_sold", result.analysis.unavailable_metrics)
        self.assertIn("category_revenue", result.analysis.unavailable_metrics)
        self.assertIn("revenue_over_time", result.analysis.unavailable_metrics)

    def test_xls_upload_is_read_with_xlrd(self) -> None:
        try:
            import xlwt
        except ImportError:
            self.skipTest("xlwt is needed only to generate an XLS test workbook.")

        workbook = xlwt.Workbook()
        sheet = workbook.add_sheet("Data")
        sheet.write(0, 0, "name")
        sheet.write(0, 1, "value")
        sheet.write(1, 0, "sample")
        sheet.write(1, 1, 4)
        content = BytesIO()
        workbook.save(content)

        result = self.upload("sample.xls", content.getvalue())

        self.assertEqual(result.row_count, 1)
        self.assertEqual(result.column_names, ["name", "value"])
        self.assertEqual(result.preview_rows[0][0], "sample")
        self.assertIn(result.preview_rows[0][1], {"4", "4.0"})

    def test_invalid_empty_unsupported_and_oversized_uploads_are_rejected(self) -> None:
        cases = [
            ("notes.txt", b"not a dataset", 415),
            ("empty.csv", b"", 400),
            ("headers-only.csv", b"item,amount\n", 400),
            ("bad.csv", b"\xff\xfe", 400),
            ("invalid.xlsx", b"not an Excel workbook", 400),
            ("large.csv", b"x" * (MAX_UPLOAD_BYTES + 1), 413),
        ]

        for filename, content, status_code in cases:
            with self.subTest(filename=filename):
                with self.assertRaises(HTTPException) as raised:
                    self.upload(filename, content)
                self.assertEqual(raised.exception.status_code, status_code)

    def test_demo_workspace_user_is_reused(self) -> None:
        self.upload("first.csv", b"v\n1\n")
        self.upload("second.csv", b"v\n2\n")

        user_count = self.session.scalar(select(func.count()).select_from(User))
        dataset_count = self.session.scalar(
            select(func.count()).select_from(UploadedDataset)
        )
        self.assertEqual(user_count, 1)
        self.assertEqual(dataset_count, 2)

    def test_duplicate_excel_column_names_are_made_unique(self) -> None:
        workbook = BytesIO()
        pd.DataFrame([["first", "second"]], columns=["value", "value"]).to_excel(
            workbook,
            index=False,
            engine="openpyxl",
        )

        result = self.upload("duplicate-columns.xlsx", workbook.getvalue())

        self.assertEqual(len(result.column_names), 2)
        self.assertEqual(len(set(result.column_names)), 2)
        self.assertEqual(result.preview_rows, [["first", "second"]])


if __name__ == "__main__":
    unittest.main()
