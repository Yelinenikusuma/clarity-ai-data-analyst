function formatNumber(value) {
  return value.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

function formatMetric(value, numericRows, totalRows, unavailableReason) {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    return `Unavailable: ${unavailableReason || "No valid numeric values are available."}`;
  }

  const excludedRows = Math.max(totalRows - numericRows, 0);
  const coverage = excludedRows > 0
    ? ` (${numericRows} numeric rows; ${excludedRows} rows excluded)`
    : ` (${numericRows} numeric rows)`;
  return `${formatNumber(value)}${coverage}`;
}

export function buildDatasetReport(dataset) {
  if (!dataset?.analysis) {
    throw new Error("Upload a dataset before generating a report.");
  }

  const { analysis } = dataset;
  const unavailable = analysis.unavailable_metrics ?? {};
  const categoryRevenue = Array.isArray(analysis.category_revenue)
    ? analysis.category_revenue
    : [];
  const categoryLines = categoryRevenue.length
    ? categoryRevenue.map(({ category, revenue }) => `- ${category}: ${formatNumber(revenue)}`)
    : [`Unavailable: ${unavailable.category_revenue || "Category revenue could not be calculated."}`];

  return [
    "DATASET ANALYSIS REPORT",
    `Dataset: ${dataset.original_filename}`,
    `Generated: ${new Date().toLocaleString()}`,
    "",
    "DATASET OVERVIEW",
    `Rows: ${dataset.row_count}`,
    `Columns: ${dataset.column_count}`,
    `Column names: ${dataset.column_names.join(", ")}`,
    "",
    "TOTALS",
    `Total revenue (Total_Sales): ${formatMetric(
      analysis.total_revenue,
      analysis.total_revenue_numeric_rows,
      dataset.row_count,
      unavailable.total_revenue,
    )}`,
    `Total units sold (Units_Sold): ${formatMetric(
      analysis.total_units_sold,
      analysis.units_sold_numeric_rows,
      dataset.row_count,
      unavailable.total_units_sold,
    )}`,
    "",
    "REVENUE BY CATEGORY (Category × Total_Sales)",
    ...categoryLines,
  ].join("\n");
}
