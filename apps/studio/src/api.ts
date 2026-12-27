export interface ModelSpec {
  name: string;
  weights_id: string;
  num_classes: number;
  input_size: [number, number, number];
  resize_size: number;
  crop_size: number;
  approx_weights_mb: number;
  weights_url: string;
  license_notes: string;
}

export interface ExperimentSummaryRow {
  experiment_id: string;
  status: string;
  model_id: string;
  dataset_name: string;
  strategy: string;
  completed_trials: number;
  total_trials_planned: number;
  baseline_accuracy: number | null;
  mean_degradation: number | null;
  non_finite_trial_count: number;
}

export interface FP32Inspection {
  bit_index: number;
  bit_field: string;
  bit_before: number;
  bit_after: number;
  before_hex: string;
  after_hex: string;
  before_class: string;
  after_class: string;
  before_value: number | null;
  after_value: number | null;
  is_after_finite: boolean;
}

export interface ExperimentDetail {
  summary: {
    campaign_id: string;
    status: string;
    fault_mechanism: string;
    original_model_unchanged: boolean;
    summary: {
      sampling_label: string;
      completed_trials: number;
      total_trials_planned: number;
      non_finite_trial_count: number;
      failure_rate: { note: string };
      accuracy_delta_stats: { mean: number | null; median: number | null; max: number | null };
      layer_summaries: Array<{
        tensor_name: string;
        trial_count: number;
        failure_count: number;
        non_finite_trial_count: number;
        degradation_stats: { mean: number | null };
      }>;
      warnings: string[];
    };
  };
  baseline: { accuracy: number; top5_accuracy: number | null; mean_cross_entropy_loss: number | null };
  model_manifest: { model_id: string; model_sha256: string; total_parameters: number };
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL ?? "").replace(/\/+$/, "");

function apiUrl(path: string): string {
  return `${API_BASE}${path}`;
}

export async function fetchModels(): Promise<ModelSpec[]> {
  const res = await fetch(apiUrl("/api/v1/models"));
  if (!res.ok) throw new Error(`Failed to fetch models (${res.status})`);
  return res.json();
}

export async function fetchExperiments(): Promise<ExperimentSummaryRow[]> {
  const res = await fetch(apiUrl("/api/v1/experiments"));
  if (!res.ok) throw new Error(`Failed to fetch experiments (${res.status})`);
  return res.json();
}

export async function fetchExperimentDetail(id: string): Promise<ExperimentDetail> {
  const res = await fetch(apiUrl(`/api/v1/experiments/${encodeURIComponent(id)}`));
  if (!res.ok) throw new Error(`Failed to load experiment '${id}' (${res.status})`);
  return res.json();
}

export async function inspectFp32(value: number, bitIndex: number): Promise<FP32Inspection> {
  if (!Number.isFinite(value)) {
    throw new Error("Enter a finite FP32 number (NaN and Infinity cannot be sent as JSON floats).");
  }
  const res = await fetch(apiUrl("/api/v1/faults/inspect-fp32"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ value, bit_index: bitIndex }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail ?? "Inspection failed");
  }
  return res.json();
}
