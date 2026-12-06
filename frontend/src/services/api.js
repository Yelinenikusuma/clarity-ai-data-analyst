const DEFAULT_API_BASE_URL = import.meta.env.DEV
  ? "http://127.0.0.1:8001"
  : "";

export const MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024;

const configuredApiBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim();
export const API_BASE_URL = (
  configuredApiBaseUrl || DEFAULT_API_BASE_URL
).replace(/\/+$/, "");

function apiUrl(path) {
  if (!API_BASE_URL) {
    throw new Error("Set VITE_API_BASE_URL to the deployed FastAPI service URL.");
  }
  return `${API_BASE_URL}${path}`;
}

async function get(path, { signal } = {}) {
  const response = await fetch(apiUrl(path), {
    headers: { Accept: "application/json" },
    signal,
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}.`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Use the HTTP status when the server does not return a JSON error body.
    }
    throw new Error(detail);
  }

  return response.json();
}

export function getApiHealth(options) {
  return get("/health", options);
}

export function getDatabaseHealth(options) {
  return get("/db/health", options);
}

export async function uploadDataset(file, { signal } = {}) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(apiUrl("/datasets/upload"), {
    method: "POST",
    headers: { Accept: "application/json" },
    body: formData,
    signal,
  });

  if (!response.ok) {
    let detail = `Upload failed with status ${response.status}.`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Use the HTTP status when the server does not return a JSON error body.
    }
    throw new Error(detail);
  }

  const dataset = await response.json();
  if (
    !dataset
    || !Number.isInteger(dataset.id)
    || !Number.isInteger(dataset.row_count)
    || !Number.isInteger(dataset.column_count)
    || !Array.isArray(dataset.column_names)
    || !Array.isArray(dataset.preview_rows)
    || !dataset.analysis
    || typeof dataset.analysis !== "object"
    || typeof dataset.rag_status !== "string"
  ) {
    throw new Error("The server returned an invalid dataset response.");
  }
  return dataset;
}

export async function askDataset(file, datasetId, question, { signal } = {}) {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("dataset_id", String(datasetId));
  formData.append("question", question);

  const response = await fetch(apiUrl("/datasets/ask"), {
    method: "POST",
    headers: { Accept: "application/json" },
    body: formData,
    signal,
  });

  if (!response.ok) {
    let detail = `Question failed with status ${response.status}.`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Use the HTTP status when the server does not return a JSON error body.
    }
    throw new Error(detail);
  }

  const result = await response.json();
  if (typeof result.answer !== "string") {
    throw new Error("The server returned an invalid answer.");
  }
  return result;
}

export async function reindexDataset(datasetId, file, { signal } = {}) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(apiUrl(`/datasets/${datasetId}/index`), {
    method: "PUT",
    headers: { Accept: "application/json" },
    body: formData,
    signal,
  });
  if (!response.ok) {
    let detail = `Reindex failed with status ${response.status}.`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Use the HTTP status when the server does not return a JSON error body.
    }
    throw new Error(detail);
  }
  return response.json();
}

export async function deleteDatasetIndex(datasetId, { signal } = {}) {
  const response = await fetch(apiUrl(`/datasets/${datasetId}/index`), {
    method: "DELETE",
    headers: { Accept: "application/json" },
    signal,
  });
  if (!response.ok) {
    let detail = `Index deletion failed with status ${response.status}.`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // Use the HTTP status when the server does not return a JSON error body.
    }
    throw new Error(detail);
  }
  return response.json();
}
