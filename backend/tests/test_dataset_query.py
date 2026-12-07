import unittest

import pandas as pd
from pydantic import ValidationError

from app.dataset_query import (
    DatasetFilter,
    DatasetProfile,
    DatasetQueryError,
    DatasetQueryPlan,
    build_dataset_profile,
    execute_dataset_query,
)


class DatasetQueryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "Region": ["North", "North", "South", "South"],
                "Machine Code": ["M-1", "M-2", "M-3", "M-4"],
                "Output kWh": [10, 8, 4, 6],
                "Status": ["active", "active", "inactive", "active"],
            }
        )

    def test_profile_describes_arbitrary_columns_and_numeric_summaries(self) -> None:
        profile = build_dataset_profile(self.frame)

        self.assertIsInstance(profile, DatasetProfile)
        self.assertEqual(profile.row_count, 4)
        self.assertEqual(profile.column_count, 4)
        self.assertEqual(
            [column.name for column in profile.columns],
            ["Region", "Machine Code", "Output kWh", "Status"],
        )
        output = profile.columns[2]
        self.assertEqual(output.data_type, "int64")
        self.assertEqual(output.minimum, 4)
        self.assertEqual(output.maximum, 10)
        self.assertEqual(output.average, 7)
        self.assertEqual(profile.columns[0].unique_count, 2)

    def test_aggregate_and_record_count_apply_pandas_filters(self) -> None:
        total = execute_dataset_query(
            self.frame,
            DatasetQueryPlan(
                action="aggregate",
                column="Output kWh",
                aggregation="sum",
                filters=[
                    DatasetFilter(column="Region", operator="eq", value="north")
                ],
            ),
        )
        count = execute_dataset_query(
            self.frame,
            DatasetQueryPlan(
                action="count_records",
                filters=[
                    DatasetFilter(column="Output kWh", operator="gt", value=6)
                ],
            ),
        )

        self.assertEqual(total, "Sum of Output kWh: 18.")
        self.assertEqual(count, "Matching records: 2.")
        self.assertEqual(
            execute_dataset_query(
                self.frame,
                DatasetQueryPlan(
                    action="aggregate",
                    column="Output kWh",
                    aggregation="min",
                ),
            ),
            "Min of Output kWh: 4.",
        )
        self.assertEqual(
            execute_dataset_query(
                self.frame,
                DatasetQueryPlan(
                    action="aggregate",
                    column="Output kWh",
                    aggregation="max",
                ),
            ),
            "Max of Output kWh: 10.",
        )

    def test_grouping_sorting_and_category_counts_use_actual_columns(self) -> None:
        grouped = execute_dataset_query(
            self.frame,
            DatasetQueryPlan(
                action="group_aggregate",
                group_by="Region",
                column="Output kWh",
                aggregation="mean",
                ascending=False,
            ),
        )
        sorted_rows = execute_dataset_query(
            self.frame,
            DatasetQueryPlan(
                action="sort_rows",
                sort_by="Output kWh",
                ascending=False,
                limit=2,
            ),
        )
        counts = execute_dataset_query(
            self.frame,
            DatasetQueryPlan(action="value_counts", column="Status"),
        )
        unique_count = execute_dataset_query(
            self.frame,
            DatasetQueryPlan(action="unique_count", column="Region"),
        )

        self.assertEqual(
            grouped,
            "Mean of Output kWh by Region: North: 9; South: 5.",
        )
        self.assertIn("Sorted 4 records by", sorted_rows)
        self.assertIn("M-1", sorted_rows)
        self.assertEqual(counts, "Counts for Status: active: 3; inactive: 1.")
        self.assertEqual(unique_count, "Unique values in Region: 2.")
        self.assertEqual(
            execute_dataset_query(
                self.frame,
                DatasetQueryPlan(action="unique_values", column="Region"),
            ),
            "Unique values in Region: North, South.",
        )

    def test_unrelated_schemas_support_generic_aggregations(self) -> None:
        climate = pd.DataFrame(
            {
                "Station": ["A", "A", "B"],
                "Temperature C": [20, 22, 30],
                "Rain mm": [1, 0, 2],
            }
        )
        service = pd.DataFrame(
            {
                "Service Line": ["Imaging", "Imaging", "Urgent Care"],
                "Wait Minutes": [12, 16, 8],
                "Outcome": ["resolved", "resolved", "referred"],
            }
        )
        education = pd.DataFrame(
            {
                "Course Name": ["Math", "Math", "History"],
                "Enrollment": [20, 24, 10],
                "Campus": ["East", "West", "East"],
            }
        )

        self.assertEqual(
            execute_dataset_query(
                climate,
                DatasetQueryPlan(
                    action="group_aggregate",
                    group_by="Station",
                    column="Temperature C",
                    aggregation="mean",
                    ascending=False,
                ),
            ),
            "Mean of Temperature C by Station: B: 30; A: 21.",
        )
        self.assertEqual(
            execute_dataset_query(
                service,
                DatasetQueryPlan(
                    action="aggregate",
                    column="Wait Minutes",
                    aggregation="mean",
                ),
            ),
            "Mean of Wait Minutes: 12.",
        )
        self.assertEqual(
            execute_dataset_query(
                education,
                DatasetQueryPlan(
                    action="group_aggregate",
                    group_by="Course Name",
                    aggregation="count",
                    ascending=False,
                ),
            ),
            "Count of records by Course Name: Math: 2; History: 1.",
        )

    def test_filter_rows_supports_literal_text_matching(self) -> None:
        result = execute_dataset_query(
            self.frame,
            DatasetQueryPlan(
                action="filter_rows",
                filters=[
                    DatasetFilter(
                        column="Machine Code",
                        operator="contains",
                        value="-1",
                    )
                ],
            ),
        )

        self.assertIn("Matched 1 record.", result)
        self.assertIn("M-1", result)

    def test_string_date_columns_support_date_range_filters(self) -> None:
        frame = pd.DataFrame(
            {
                "Observed On": ["2025-01-01", "2025-01-02", "2025-01-03"],
                "Reading": [5, 10, 15],
            }
        )

        self.assertEqual(
            build_dataset_profile(frame).columns[0].data_type,
            "datetime",
        )
        result = execute_dataset_query(
            frame,
            DatasetQueryPlan(
                action="aggregate",
                column="Reading",
                aggregation="sum",
                filters=[
                    DatasetFilter(
                        column="Observed On",
                        operator="gt",
                        value="2025-01-01",
                    )
                ],
            ),
        )

        self.assertEqual(result, "Sum of Reading: 25.")

    def test_query_plan_rejects_unexpected_executable_fields(self) -> None:
        with self.assertRaises(ValidationError):
            DatasetQueryPlan.model_validate(
                {
                    "action": "aggregate",
                    "column": "Output kWh",
                    "aggregation": "sum",
                    "python_code": "frame.eval('...')",
                }
            )

    def test_executor_rejects_unmatched_columns_and_non_numeric_aggregations(self) -> None:
        with self.assertRaises(DatasetQueryError):
            execute_dataset_query(
                self.frame,
                DatasetQueryPlan(
                    action="aggregate",
                    column="Unknown Metric",
                    aggregation="sum",
                ),
            )

    def test_integer_aggregations_preserve_large_values_exactly(self) -> None:
        large_values = pd.DataFrame(
            {"Metric": [9_007_199_254_740_993, 1]}
        )

        self.assertEqual(
            execute_dataset_query(
                large_values,
                DatasetQueryPlan(
                    action="aggregate",
                    column="Metric",
                    aggregation="sum",
                ),
            ),
            "Sum of Metric: 9,007,199,254,740,994.",
        )
        self.assertEqual(
            build_dataset_profile(large_values).columns[0].maximum,
            9_007_199_254_740_993,
        )

        with self.assertRaises(DatasetQueryError):
            execute_dataset_query(
                self.frame,
                DatasetQueryPlan(
                    action="aggregate",
                    column="Status",
                    aggregation="mean",
                ),
            )


if __name__ == "__main__":
    unittest.main()
