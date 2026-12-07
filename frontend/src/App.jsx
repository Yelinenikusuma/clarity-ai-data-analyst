import React, { useEffect, useRef, useState } from "react";
import {
  ArrowDownToLine,
  ArrowUpRight,
  BarChart3,
  Bell,
  Check,
  CircleAlert,
  ChevronDown,
  ChevronRight,
  CircleHelp,
  Database,
  FileSpreadsheet,
  FileText,
  LayoutDashboard,
  LoaderCircle,
  LockKeyhole,
  LogOut,
  Menu,
  MessageSquareText,
  Paperclip,
  Plus,
  Send,
  Settings,
  ShieldCheck,
  Sparkles,
  Upload,
  Users,
  X,
} from "lucide-react";
import { Doughnut, Line } from "react-chartjs-2";
import {
  askDataset,
  getApiHealth,
  getDatabaseHealth,
  MAX_UPLOAD_SIZE_BYTES,
  uploadDataset,
} from "./services/api.js";
import { buildDatasetReport } from "./services/reports.js";
import {
  BarElement,
  CategoryScale,
  Chart as ChartJS,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
  ArcElement,
} from "chart.js";

ChartJS.register(
  ArcElement,
  BarElement,
  CategoryScale,
  Filler,
  Legend,
  LinearScale,
  LineElement,
  PointElement,
  Tooltip,
);

const palette = {
  purple: "#7357e8",
  green: "#1d9a74",
  muted: "#a9afbd",
  grid: "#eef0f5",
};

const chartColors = [palette.purple, "#9d8bed", "#c5bbf7", "#e7e3fa", "#73c5a5"];
const ASK_REQUEST_TIMEOUT_MS = 120_000;

function formatDashboardNumber(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "Unavailable";
  return value.toLocaleString("en-US", { maximumFractionDigits: 2 });
}

function formatCompactNumber(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return new Intl.NumberFormat("en-US", {
    notation: "compact",
    maximumFractionDigits: 1,
  }).format(value);
}

const lineOptions = {
  responsive: true,
  maintainAspectRatio: false,
  plugins: { legend: { display: false }, tooltip: { backgroundColor: "#202032", padding: 11, displayColors: false } },
  scales: {
    x: { grid: { display: false }, border: { display: false }, ticks: { color: "#999eae", font: { size: 11 } } },
    y: { border: { display: false, dash: [4, 4] }, grid: { color: palette.grid }, ticks: { color: "#999eae", font: { size: 11 }, callback: formatDashboardNumber } },
  },
};

function App() {
  const [page, setPage] = useState("dashboard");
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [datasetName, setDatasetName] = useState("");
  const [previewRows, setPreviewRows] = useState([]);
  const [totalRows, setTotalRows] = useState(0);
  const [columns, setColumns] = useState([]);
  const [uploadedDataset, setUploadedDataset] = useState(null);
  const [uploadedFile, setUploadedFile] = useState(null);
  const [chatInput, setChatInput] = useState("");
  const [messages, setMessages] = useState([]);
  const [asking, setAsking] = useState(false);
  const [notice, setNotice] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [backendStatus, setBackendStatus] = useState({
    loading: true,
    apiOnline: false,
    databaseOnline: false,
    error: "",
  });
  const [healthCheckAttempt, setHealthCheckAttempt] = useState(0);
  const inputRef = useRef(null);
  const questionRequestId = useRef(0);
  const analysis = uploadedDataset?.analysis;
  const hasDataset = Boolean(uploadedDataset);
  const categoryRevenue = analysis?.category_revenue ?? [];
  const revenueOverTime = analysis?.revenue_over_time ?? [];
  const departmentEmployeeCounts = analysis?.employee_metrics?.department_employee_counts ?? [];
  const studentMetrics = analysis?.student_metrics;
  const employeeMetrics = analysis?.employee_metrics;
  const dashboardInsights = [];
  if (analysis?.highest_revenue_product) {
    dashboardInsights.push({
      icon: <ArrowUpRight size={14} />,
      title: "Highest-revenue product",
      value: `${analysis.highest_revenue_product.name} · ${formatDashboardNumber(analysis.highest_revenue_product.revenue)}`,
      tone: "purple-bullet",
    });
  }
  if (analysis?.highest_revenue_city) {
    dashboardInsights.push({
      icon: <Check size={14} />,
      title: "Highest-revenue city",
      value: `${analysis.highest_revenue_city.name} · ${formatDashboardNumber(analysis.highest_revenue_city.revenue)}`,
      tone: "green-bullet",
    });
  }
  if (categoryRevenue[0]) {
    dashboardInsights.push({
      icon: <Users size={14} />,
      title: "Top category by revenue",
      value: `${categoryRevenue[0].category} · ${formatDashboardNumber(categoryRevenue[0].revenue)}`,
      tone: "amber-bullet",
    });
  }
  if (studentMetrics?.highest_marks != null) {
    dashboardInsights.push({
      icon: <ArrowUpRight size={14} />,
      title: "Highest marks",
      value: formatDashboardNumber(studentMetrics.highest_marks),
      tone: "purple-bullet",
    });
  }
  if (employeeMetrics?.highest_salary != null) {
    dashboardInsights.push({
      icon: <ArrowUpRight size={14} />,
      title: "Highest salary",
      value: formatDashboardNumber(employeeMetrics.highest_salary),
      tone: "purple-bullet",
    });
  }
  if (departmentEmployeeCounts[0]) {
    dashboardInsights.push({
      icon: <Users size={14} />,
      title: "Largest department",
      value: `${departmentEmployeeCounts[0].department} · ${formatDashboardNumber(departmentEmployeeCounts[0].employee_count)} employees`,
      tone: "green-bullet",
    });
  }

  useEffect(() => {
    let active = true;
    const controller = new AbortController();
    const timeoutId = window.setTimeout(() => controller.abort(), 10000);

    const checkBackend = async () => {
      const [apiResult, databaseResult] = await Promise.allSettled([
        getApiHealth({ signal: controller.signal }),
        getDatabaseHealth({ signal: controller.signal }),
      ]);
      if (!active) return;

      const apiOnline = apiResult.status === "fulfilled" && apiResult.value?.status === "ok";
      const databaseOnline = databaseResult.status === "fulfilled" && databaseResult.value?.status === "ok";
      const apiError = apiResult.status === "rejected"
        ? apiResult.reason?.message ?? "The API health check failed."
        : "The API returned an unexpected health response.";
      const databaseError = databaseResult.status === "rejected"
        ? databaseResult.reason?.message ?? "The database health check failed."
        : "The database returned an unexpected health response.";

      setBackendStatus({
        loading: false,
        apiOnline,
        databaseOnline,
        error: !apiOnline ? apiError : !databaseOnline ? databaseError : "",
      });
    };

    checkBackend().finally(() => window.clearTimeout(timeoutId));
    return () => {
      active = false;
      window.clearTimeout(timeoutId);
      controller.abort();
    };
  }, [healthCheckAttempt]);

  const notify = (text, type = "success") => {
    setNotice({ text, type });
    window.setTimeout(() => setNotice(null), 3200);
  };

  const readFile = async (file) => {
    if (!file) return;
    const extension = file.name.split(".").pop()?.toLowerCase();
    if (!["csv", "xlsx", "xls"].includes(extension)) {
      notify("Please choose a CSV or Excel file.", "error");
      if (inputRef.current) inputRef.current.value = "";
      return;
    }
    if (file.size > MAX_UPLOAD_SIZE_BYTES) {
      notify("File size exceeds the 10 MB upload limit.", "error");
      if (inputRef.current) inputRef.current.value = "";
      return;
    }

    setUploading(true);
    try {
      const dataset = await uploadDataset(file);
      const nextColumns = dataset.column_names;
      const nextPreviewRows = dataset.preview_rows.map((values) => Object.fromEntries(
        nextColumns.map((column, index) => [column, values[index] ?? ""]),
      ));
      setColumns(nextColumns);
      setTotalRows(dataset.row_count);
      setPreviewRows(nextPreviewRows);
      setDatasetName(dataset.original_filename);
      setUploadedDataset(dataset);
      setUploadedFile(file);
      setMessages([]);
      questionRequestId.current += 1;
      setAsking(false);
      if (dataset.rag_status === "unavailable") {
        notify(
          `Uploaded ${dataset.original_filename}. AI chat is unavailable: ${dataset.rag_message || "RAG indexing failed."}`,
          "error",
        );
      } else if (dataset.rag_status === "partial") {
        notify(
          `Uploaded ${dataset.original_filename}. ${dataset.rag_message || "Vector search is limited."}`,
        );
      } else {
        notify(`Uploaded ${dataset.original_filename} successfully.`);
      }
    } catch (error) {
      notify(error instanceof Error ? error.message : "Dataset upload failed.", "error");
    } finally {
      setUploading(false);
      if (inputRef.current) inputRef.current.value = "";
    }
  };

  const sendMessage = async (suggestedText) => {
    const text = (suggestedText ?? chatInput).trim();
    if (!text) return;
    if (!uploadedFile) {
      notify("Upload a dataset before asking questions.", "error");
      return;
    }

    const requestId = questionRequestId.current + 1;
    questionRequestId.current = requestId;
    setMessages((current) => [...current, { role: "user", text }]);
    setChatInput("");
    setAsking(true);
    const requestController = new AbortController();
    const requestTimeoutId = window.setTimeout(
      () => requestController.abort(),
      ASK_REQUEST_TIMEOUT_MS,
    );
    try {
      const result = await askDataset(
        uploadedFile,
        uploadedDataset.id,
        text,
        { signal: requestController.signal },
      );
      if (requestId === questionRequestId.current) {
        setMessages((current) => [...current, { role: "assistant", text: result.answer }]);
      }
    } catch (error) {
      if (requestId === questionRequestId.current) {
        notify(
          requestController.signal.aborted
            ? "Analysis timed out. Please try again."
            : error instanceof Error
              ? error.message
              : "Dataset analysis failed.",
          "error",
        );
      }
    } finally {
      window.clearTimeout(requestTimeoutId);
      if (requestId === questionRequestId.current) setAsking(false);
    }
  };

  const downloadReport = () => {
    if (!uploadedDataset) {
      notify("Upload a dataset before generating a report.", "error");
      return;
    }

    const report = buildDatasetReport(uploadedDataset);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([report], { type: "text/plain;charset=utf-8" }));
    link.download = "clarity-analysis-report.txt";
    link.click();
    URL.revokeObjectURL(link.href);
    notify("Your report has been downloaded.");
  };

  if (page === "login" || page === "register") {
    return (
      <AuthPage
        mode={page}
        onSwitch={(mode) => setPage(mode)}
      />
    );
  }

  return (
    <div className="app-shell">
      {mobileNavOpen && <button className="mobile-backdrop" aria-label="Close navigation" onClick={() => setMobileNavOpen(false)} />}
      <aside className={`sidebar ${mobileNavOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-mark"><Sparkles size={18} strokeWidth={2.2} /></div>
          <span>clarity<span className="brand-period">.</span></span>
          <button className="sidebar-close icon-button" aria-label="Close menu" onClick={() => setMobileNavOpen(false)}><X size={18} /></button>
        </div>
        <div className="workspace-select">
          <div className="workspace-avatar">A</div>
          <div className="workspace-copy"><strong>Acme Studio</strong><span>Free workspace</span></div>
          <ChevronDown size={15} className="workspace-chevron" />
        </div>
        <div className="nav-label">WORKSPACE</div>
        <nav className="main-nav" aria-label="Main navigation">
          <NavItem icon={<LayoutDashboard size={18} />} label="Overview" active={page === "dashboard"} onClick={() => setPage("dashboard")} />
          <NavItem icon={<Database size={18} />} label="Datasets" onClick={() => document.getElementById("dataset-card")?.scrollIntoView({ behavior: "smooth" })} />
          <NavItem icon={<MessageSquareText size={18} />} label="AI Analyst" onClick={() => document.getElementById("chat-card")?.scrollIntoView({ behavior: "smooth" })} />
          <NavItem icon={<FileText size={18} />} label="Reports" onClick={downloadReport} />
          <NavItem icon={<Users size={18} />} label="Team" onClick={() => notify("Team management will be available soon.")} />
        </nav>
        <div className="sidebar-bottom">
          <div className="plan-card">
            <div className="plan-icon"><Sparkles size={16} /></div>
            <strong>Upgrade your plan</strong>
            <p>Unlock unlimited analyses and more.</p>
            <button onClick={() => notify("Plan options will be available soon.")}>Explore plans <ArrowUpRight size={14} /></button>
          </div>
          <NavItem icon={<CircleHelp size={18} />} label="Help & support" onClick={() => notify("Help center coming soon.")} />
          <NavItem icon={<Settings size={18} />} label="Settings" onClick={() => notify("Settings will be available soon.")} />
          <div className="profile-row">
            <div className="profile-avatar">AM</div>
            <div className="profile-copy"><strong>Alex Morgan</strong><span>alex@acme.studio</span></div>
            <button className="icon-button profile-menu" aria-label="Sign out" onClick={() => setPage("login")}><LogOut size={16} /></button>
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="mobile-menu icon-button" aria-label="Open menu" onClick={() => setMobileNavOpen(true)}><Menu size={20} /></button>
            <div className="breadcrumbs"><span>Workspace</span><ChevronRight size={14} /><strong>Overview</strong></div>
          </div>
          <div className="topbar-actions">
            <span className="today-label">{new Date().toLocaleDateString(undefined, { weekday: "long", month: "long", day: "numeric", year: "numeric" })}</span>
            <div
              className={`service-status service-status-${backendStatus.loading ? "loading" : !backendStatus.apiOnline ? "error" : backendStatus.databaseOnline ? "connected" : "database-error"}`}
              aria-live="polite"
              title={backendStatus.error}
            >
              <span className="service-status-dot" />
              <span>{backendStatus.loading
                ? "Checking API"
                : !backendStatus.apiOnline
                  ? "Backend unavailable"
                  : backendStatus.databaseOnline
                    ? "API & MySQL connected"
                    : "MySQL unavailable"}</span>
              {!backendStatus.loading && (!backendStatus.apiOnline || !backendStatus.databaseOnline) && (
                <button
                  className="service-retry"
                  type="button"
                  onClick={() => setHealthCheckAttempt((attempt) => attempt + 1)}
                >
                  Retry
                </button>
              )}
            </div>
            <button className="icon-button notification-button" aria-label="Notifications" onClick={() => notify("You're all caught up.")}><Bell size={18} /><i /></button>
            <div className="top-avatar">AM</div>
          </div>
        </header>

        <div className="content">
          <section className="welcome-row">
            <div>
              <div className="eyebrow"><span className="live-dot" /> YOUR DATA, MADE CLEAR</div>
              <h1>Good morning, Alex <span className="wave">✦</span></h1>
              <p>{hasDataset ? `Dashboard insights from ${datasetName}.` : "Upload a CSV or Excel dataset to populate your dashboard."}</p>
            </div>
            <button className="button button-primary" onClick={() => inputRef.current?.click()}><Plus size={17} /> New analysis</button>
          </section>

          <section className="metrics-grid" aria-label="Dataset summary">
            {(!hasDataset || analysis?.total_revenue != null) && <MetricCard title="Total revenue" value={hasDataset ? formatDashboardNumber(analysis.total_revenue) : "—"} context={hasDataset ? "From this dataset" : "Upload a dataset"} icon={<BarChart3 size={18} />} iconTone="violet" />}
            {(!hasDataset || analysis?.total_units_sold != null) && <MetricCard title="Total units sold" value={hasDataset ? formatDashboardNumber(analysis.total_units_sold) : "—"} context={hasDataset ? "From this dataset" : "Upload a dataset"} icon={<ShoppingBagIcon />} iconTone="blue" />}
            {studentMetrics?.total_students != null && <MetricCard title="Total students" value={formatDashboardNumber(studentMetrics.total_students)} context="Unique students in this dataset" icon={<Users size={18} />} iconTone="violet" />}
            {studentMetrics?.average_marks != null && <MetricCard title="Average marks" value={formatDashboardNumber(studentMetrics.average_marks)} context="From available marks" icon={<BarChart3 size={18} />} iconTone="blue" />}
            {studentMetrics?.highest_marks != null && <MetricCard title="Highest marks" value={formatDashboardNumber(studentMetrics.highest_marks)} context="Highest recorded mark" icon={<ArrowUpRight size={18} />} iconTone="amber" />}
            {studentMetrics?.average_attendance != null && <MetricCard title="Average attendance" value={formatDashboardNumber(studentMetrics.average_attendance)} context="From available attendance values" icon={<Check size={18} />} iconTone="green" />}
            {employeeMetrics?.total_employees != null && <MetricCard title="Total employees" value={formatDashboardNumber(employeeMetrics.total_employees)} context="Unique employees in this dataset" icon={<Users size={18} />} iconTone="violet" />}
            {employeeMetrics?.average_salary != null && <MetricCard title="Average salary" value={formatDashboardNumber(employeeMetrics.average_salary)} context="From available salary values" icon={<BarChart3 size={18} />} iconTone="blue" />}
            {employeeMetrics?.highest_salary != null && <MetricCard title="Highest salary" value={formatDashboardNumber(employeeMetrics.highest_salary)} context="Highest recorded salary" icon={<ArrowUpRight size={18} />} iconTone="amber" />}
            <MetricCard title="Rows" value={hasDataset ? totalRows.toLocaleString() : "—"} context={hasDataset ? "Uploaded data rows" : "Upload a dataset"} icon={<Database size={18} />} iconTone="amber" />
            <MetricCard title="Columns" value={hasDataset ? columns.length.toLocaleString() : "—"} context={hasDataset ? "Uploaded data columns" : "Upload a dataset"} icon={<LayoutDashboard size={18} />} iconTone="green" />
          </section>

          {(revenueOverTime.length > 0 || categoryRevenue.length > 0 || departmentEmployeeCounts.length > 0) && <section className="analysis-grid">
            {revenueOverTime.length > 0 && <article className="card revenue-card">
              <div className="card-header">
                <div><h2>Revenue over time</h2><p>Total_Sales grouped by Date</p></div>
                <span className="select-button">All dates</span>
              </div>
              <>
                <div className="chart-legend"><span className="legend-dot purple-dot" />Revenue <span className="legend-muted">·</span><span className="legend-note">From Total_Sales</span></div>
                <div className="revenue-chart">
                  <Line data={{ labels: revenueOverTime.map((point) => point.date), datasets: [{ data: revenueOverTime.map((point) => point.revenue), borderColor: palette.purple, backgroundColor: "rgba(115,87,232,.08)", borderWidth: 2.5, pointRadius: 0, pointHoverRadius: 5, pointHoverBackgroundColor: palette.purple, fill: true, tension: 0.4 }] }} options={lineOptions} />
                </div>
                <div className="chart-footer"><span>{revenueOverTime[0].date}</span><span>{revenueOverTime[revenueOverTime.length - 1].date}</span></div>
              </>
            </article>}
            {categoryRevenue.length > 0 && <article className="card category-card">
              <div className="card-header"><div><h2>Revenue by category</h2><p>Total_Sales grouped by Category</p></div></div>
              <>
                <div className="doughnut-wrap">
                  <Doughnut data={{ labels: categoryRevenue.map((item) => item.category), datasets: [{ data: categoryRevenue.map((item) => item.revenue), backgroundColor: categoryRevenue.map((_, index) => chartColors[index % chartColors.length]), borderWidth: 0, hoverOffset: 4 }] }} options={{ responsive: true, maintainAspectRatio: false, cutout: "76%", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (context) => `${context.label}: ${formatDashboardNumber(context.raw)}` } } } }} />
                  <div className="doughnut-center"><strong>{formatCompactNumber(analysis?.total_revenue)}</strong><span>Total revenue</span></div>
                </div>
                <div className="category-legend">
                  {categoryRevenue.map((item, index) => <LegendItem key={item.category} color={chartColors[index % chartColors.length]} label={item.category} value={formatDashboardNumber(item.revenue)} />)}
                </div>
              </>
            </article>}
            {departmentEmployeeCounts.length > 0 && <article className="card category-card">
              <div className="card-header"><div><h2>Employees by department</h2><p>Employee count grouped by department</p></div></div>
              <>
                <div className="doughnut-wrap">
                  <Doughnut data={{ labels: departmentEmployeeCounts.map((item) => item.department), datasets: [{ data: departmentEmployeeCounts.map((item) => item.employee_count), backgroundColor: departmentEmployeeCounts.map((_, index) => chartColors[index % chartColors.length]), borderWidth: 0, hoverOffset: 4 }] }} options={{ responsive: true, maintainAspectRatio: false, cutout: "76%", plugins: { legend: { display: false }, tooltip: { callbacks: { label: (context) => `${context.label}: ${formatDashboardNumber(context.raw)} employees` } } } }} />
                  <div className="doughnut-center"><strong>{formatCompactNumber(employeeMetrics?.total_employees)}</strong><span>Employees</span></div>
                </div>
                <div className="category-legend">
                  {departmentEmployeeCounts.map((item, index) => <LegendItem key={item.department} color={chartColors[index % chartColors.length]} label={item.department} value={formatDashboardNumber(item.employee_count)} />)}
                </div>
              </>
            </article>}
          </section>}

          <section className="lower-grid">
            <article className="card dataset-card" id="dataset-card">
              <div className="card-header dataset-header">
                <div className="dataset-title"><div className="file-icon"><FileSpreadsheet size={18} /></div><div><h2>Your dataset</h2><p><span className="dataset-name">{datasetName || "No dataset uploaded"}</span><span className="dataset-meta">{hasDataset ? ` · ${totalRows.toLocaleString()} rows · ${columns.length.toLocaleString()} columns` : " · Upload a CSV or Excel file to begin"}</span></p></div></div>
                <button className="button button-outline button-small" disabled={uploading} onClick={() => inputRef.current?.click()}><Upload size={15} /> Upload new</button>
              </div>
              <div className="table-scroll">
                <table className="data-table">
                  <thead><tr>{columns.map((column, index) => <th key={`${column}-${index}`}>{column.replaceAll("_", " ")}</th>)}</tr></thead>
                  <tbody>{previewRows.length
                    ? previewRows.map((row, index) => <tr key={`${datasetName}-${index}`}>{columns.map((column) => <td key={`${column}-${index}`}>{column.toLowerCase().includes("status") ? <StatusPill value={row[column]} /> : row[column] ?? "—"}</td>)}</tr>)
                    : <tr><td colSpan={Math.max(columns.length, 1)}>{hasDataset ? "This dataset has no preview rows." : "Upload a dataset to preview its rows."}</td></tr>}</tbody>
                </table>
              </div>
              <div className="table-footer"><span>{hasDataset ? <>Showing first <strong>{previewRows.length}</strong> of <strong>{totalRows.toLocaleString()}</strong> rows</> : "No dataset loaded"}</span><span className="preview-label">Dataset preview</span></div>
            </article>

            <article className="card insight-card">
              <div className="insight-topline"><span className="insight-icon"><Sparkles size={16} /></span><span>DATA INSIGHTS</span></div>
              <h2>What stands out</h2>
              <p className="insight-intro">{hasDataset ? `Calculated from ${totalRows.toLocaleString()} uploaded rows.` : "Upload a dataset to generate insights from your data."}</p>
              {dashboardInsights.length
                ? dashboardInsights.slice(0, 3).map((insight) => (
                  <DatasetInsight
                    key={insight.title}
                    icon={insight.icon}
                    title={insight.title}
                    value={insight.value}
                    tone={insight.tone}
                  />
                ))
                : <div className="dashboard-empty-insight">{hasDataset
                  ? "No additional summary insights are available for this dataset."
                  : "Insights from your dataset will appear here after upload."}</div>}
              <button className="text-button" onClick={() => document.getElementById("chat-card")?.scrollIntoView({ behavior: "smooth" })}>Ask about your data <ArrowUpRight size={14} /></button>
            </article>
          </section>

          <section className="card chat-card" id="chat-card">
            <div className="chat-heading"><div className="chat-heading-icon"><Sparkles size={17} /></div><div><h2>Ask your data anything</h2><p>{hasDataset ? `Questions are analyzed against ${datasetName}.` : "Upload a dataset to ask questions about its contents."}</p></div><span className="powered-label"><span /> DATA ANALYST</span></div>
            <div className="chat-content">
              <div className="chat-conversation">
                {messages.slice(-4).map((message, index) => (
                  <div key={`${message.role}-${index}-${message.text.slice(0, 12)}`} className={`chat-message ${message.role === "user" ? "chat-user" : "chat-assistant"}`}>
                    {message.role === "assistant" && <div className="assistant-avatar"><Sparkles size={13} /></div>}
                    <div className="message-bubble">{message.text}</div>
                  </div>
                ))}
                {messages.length === 0 && <div className="chat-empty-state">{hasDataset
                  ? "Dataset ready. Ask about totals, categories, top products, cities, or revenue by date."
                  : "Upload a dataset to start a data-backed conversation."}</div>}
                {hasDataset && uploadedDataset.rag_status !== "ready" && (
                  <div className="chat-empty-state" role="status">
                    {uploadedDataset.rag_message || "Vector search is not fully available for this dataset."}
                  </div>
                )}
                {asking && <div className="chat-empty-state" role="status"><LoaderCircle size={14} className="spin" /> Analyzing your dataset...</div>}
                {hasDataset && <div className="suggestion-row"><span>Try asking</span><button type="button" disabled={asking} onClick={() => sendMessage("Show revenue by category")}>Revenue by category <ArrowUpRight size={12} /></button><button type="button" disabled={asking} onClick={() => sendMessage("Which product has the highest revenue?")}>Top-revenue product <ArrowUpRight size={12} /></button></div>}
              </div>
              <form className="chat-composer" onSubmit={(event) => { event.preventDefault(); sendMessage(); }}>
                <button type="button" className="composer-attach icon-button" aria-label="Attach data" onClick={() => inputRef.current?.click()}><Paperclip size={17} /></button>
                <input value={chatInput} onChange={(event) => setChatInput(event.target.value)} placeholder={hasDataset ? "Ask a question about your data..." : "Upload a dataset to ask a question"} aria-label="Ask a question about your data" disabled={!uploadedFile || asking || uploading} />
                <button className="send-button" type="submit" aria-label="Send question" disabled={!chatInput.trim() || !uploadedFile || asking || uploading}><Send size={16} /></button>
              </form>
              <div className="privacy-note"><LockKeyhole size={11} /> Your data is private and secure</div>
            </div>
          </section>

          <footer className="page-footer"><span>© {new Date().getFullYear()} Clarity Analytics</span><span>Thoughtful insights, powered by AI <Sparkles size={12} /></span><button onClick={downloadReport}><ArrowDownToLine size={13} /> Download report</button></footer>
        </div>
      </main>
      <input ref={inputRef} type="file" accept=".csv,.xlsx,.xls" className="visually-hidden" disabled={uploading} onChange={(event) => readFile(event.target.files?.[0])} />
      {uploading && <div className="upload-status"><LoaderCircle size={16} className="spin" /> Uploading and analyzing your dataset...</div>}
      {notice && <div className={`toast toast-${notice.type}`} role={notice.type === "error" ? "alert" : "status"}>{notice.type === "error" ? <CircleAlert size={16} /> : <Check size={16} />}{notice.text}<button className="icon-button" aria-label="Dismiss notification" onClick={() => setNotice(null)}><X size={14} /></button></div>}
    </div>
  );
}

function NavItem({ icon, label, active = false, onClick }) {
  return <button className={`nav-item ${active ? "nav-active" : ""}`} onClick={onClick}>{icon}<span>{label}</span>{active && <span className="nav-indicator" />}</button>;
}

function MetricCard({ title, value, context, icon, iconTone }) {
  return (
    <article className="card metric-card">
      <div className="metric-top"><span>{title}</span><span className={`metric-icon ${iconTone}`}>{icon}</span></div>
      <div className="metric-value">{value}</div>
      <div className="metric-bottom"><span className="metric-context">{context}</span></div>
    </article>
  );
}

function DatasetInsight({ icon, title, value, tone }) {
  return (
    <div className="insight-item">
      <div className={`insight-bullet ${tone}`}>{icon}</div>
      <p><strong>{title}</strong><span>{value}</span></p>
    </div>
  );
}

function LegendItem({ color, label, value }) {
  return <div className="category-legend-item"><span className="legend-swatch" style={{ backgroundColor: color }} /><span>{label}</span><strong>{value}</strong></div>;
}

function StatusPill({ value }) {
  const status = String(value).toLowerCase();
  return <span className={`status-pill status-${status}`}>{value}</span>;
}

function ShoppingBagIcon() {
  return <FileSpreadsheet size={18} />;
}

function AuthPage({ mode, onSwitch }) {
  const isRegister = mode === "register";
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState("");
  const [email, setEmail] = useState("");
  const submit = (event) => {
    event.preventDefault();
    if (!email.trim()) {
      setError("Enter your email address to continue.");
      return;
    }
    setError("Authentication will be connected to the FastAPI service in the next step.");
  };

  return (
    <main className="auth-page">
      <section className="auth-panel">
        <div className="auth-brand"><div className="brand-mark"><Sparkles size={18} /></div><span>clarity<span className="brand-period">.</span></span></div>
        <div className="auth-main">
          <div className="auth-eyebrow"><ShieldCheck size={14} /> YOUR DATA, MADE CLEAR</div>
          <h1>{isRegister ? "Make sense of your data." : "Welcome back."}</h1>
          <p className="auth-subtitle">{isRegister ? "Create your account and start asking better questions." : "Sign in to pick up where your data left off."}</p>
          <form className="auth-form" onSubmit={submit}>
            {isRegister && <label>Full name<input type="text" placeholder="Alex Morgan" autoComplete="name" /></label>}
            <label>Email address<input type="email" placeholder="you@company.com" autoComplete="email" value={email} onChange={(event) => setEmail(event.target.value)} required /></label>
            <label>Password<div className="password-field"><input type={showPassword ? "text" : "password"} placeholder="At least 8 characters" autoComplete={isRegister ? "new-password" : "current-password"} required minLength={8} /><button type="button" onClick={() => setShowPassword((value) => !value)}>{showPassword ? "Hide" : "Show"}</button></div></label>
            {!isRegister && <button type="button" className="forgot-link" onClick={() => setError("Password reset will be available when authentication is configured.")}>Forgot password?</button>}
            <button type="submit" className="button button-primary auth-submit">{isRegister ? "Create account" : "Sign in"} <ArrowUpRight size={16} /></button>
            {error && <div className="auth-notice" role="status">{error}</div>}
          </form>
          <div className="auth-switch">{isRegister ? "Already have an account?" : "New to Clarity?"} <button onClick={() => { setError(""); onSwitch(isRegister ? "login" : "register"); }}>{isRegister ? "Sign in" : "Create an account"}</button></div>
          <div className="auth-demo"><div className="demo-lock"><LockKeyhole size={15} /></div><span>Secure by design. Your data stays yours.</span></div>
        </div>
        <div className="auth-footer"><span>© 2024 Clarity Analytics</span><span>Privacy</span><span>Terms</span></div>
      </section>
      <aside className="auth-aside">
        <div className="auth-aside-decoration decoration-one" /><div className="auth-aside-decoration decoration-two" />
        <div className="auth-aside-content">
          <div className="aside-mini-label"><span className="live-dot" /> YOUR PERSONAL DATA ANALYST</div>
          <h2>From questions<br />to <em>clarity.</em></h2>
          <p>Upload your data. Ask anything. Get answers that help you move forward.</p>
          <div className="aside-preview">
            <div className="aside-preview-top"><div className="preview-avatar"><Sparkles size={14} /></div><span>Clarity AI</span><span className="preview-online">Online</span></div>
            <div className="preview-question">Which category grew the most this month?</div>
            <div className="preview-answer"><div className="answer-check"><Check size={12} /></div><div><strong>Electronics is up 24%</strong><span>That's $8,420 more than last month, driven mostly by headphones and speakers.</span></div></div>
            <div className="preview-bars"><span style={{ height: "36%" }} /><span style={{ height: "48%" }} /><span style={{ height: "43%" }} /><span style={{ height: "62%" }} /><span style={{ height: "58%" }} /><span style={{ height: "78%" }} /><span style={{ height: "100%" }} /></div>
            <div className="preview-months"><span>Jan</span><span>Feb</span><span>Mar</span><span>Apr</span><span>May</span><span>Jun</span><span>Jul</span></div>
          </div>
          <div className="aside-proof"><div className="proof-avatars"><span>J</span><span>M</span><span>S</span><span>+</span></div><span>Trusted by <strong>2,400+</strong> curious teams</span></div>
        </div>
        <div className="aside-footer"><span>Made for people who work with data.</span><span>Thoughtfully, Clarity <Sparkles size={12} /></span></div>
      </aside>
    </main>
  );
}

export default App;
