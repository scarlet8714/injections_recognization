/**
 * Unified TypeScript contracts mirroring `src/core/models.py` and `src/core/mock_his.py`.
 * Keeping frontend types aligned with the Python core contract makes swapping between
 * Mock, local Python HTTP API, and future Tauri Rust / Mobile ONNX inference seamless.
 */

export type BackendKind = "mock" | "http-python" | "tauri-native";

export type WorkflowStage =
  | "WAITING_FORM"
  | "WAITING_BOTTLES"
  | "REVIEWING"
  | "COMPLETED";

export interface HisReturnOrderItem {
  drug_serial: number;
  code: string;
  name: string;
  chinese_name: string;
  expected_qty: number;
  unit: string;
}

export interface PatientRecord {
  mrn: string;
  name: string;
  gender: string;
  birth_date: string;
  ward_bed: string;
  attending_physician: string;
  has_his_return_record: boolean;
  his_form_number: string | null;
  his_return_items: HisReturnOrderItem[];
}

export interface ExpectedLineItem {
  line: number;
  drug_serial: number | null;
  code: string | null;
  name: string | null;
  chinese_name: string | null;
  unit: string | null;
  dosage_forms: string[];
  declared_qty: number | null;
  actual_qty: number | null;
  review: string[];
}

export interface BackendHealth {
  ok: boolean;
  device: string;
  camera_index: number;
  camera_rotate: number;
  focus_search: string;
  catalog_entries: number;
  mock_patients: number;
  audit_records: number;
}

export interface ExpectedManifest {
  source_file: string;
  layout_label: string;
  mrn: string | null;
  issued_date: string | null;
  form_number: string | null;
  items: ExpectedLineItem[];
  review: string[];
  requires_review: boolean;
  raw_manifest?: Record<string, unknown>;
}

export interface BottleEvidence {
  bottle_id: number;
  status: "matched" | "review" | "not_found" | "skipped";
  reason: string;
  drug_serial: number | null;
  code: string | null;
  name: string | null;
  chinese_name: string | null;
  raw_evidence?: Record<string, unknown>;
}

export interface ReconciliationItem {
  line: number;
  drug_serial: number | null;
  code: string | null;
  name: string | null;
  chinese_name: string | null;
  unit: string | null;
  dosage_forms: string[];
  expected_qty: number | null;
  observed_qty: number;
  status: "matched" | "missing" | "excess" | "needs_review";
  matched_bottle_ids: number[];
  reasons: string[];
}

export interface WrongMedicine {
  bottle_id: number;
  drug_serial: number | null;
  code: string | null;
  name: string | null;
  chinese_name: string | null;
  detail: string;
}

export interface UnresolvedBottle {
  bottle_id: number;
  status: string;
  reason: string;
  hint?: string;
}

export interface ReconciliationResult {
  mrn: string | null;
  form_number: string | null;
  summary_status: "matched" | "matched_with_review" | "needs_review" | "discrepancy";
  requires_review: boolean;
  form_review: string[];
  patient: PatientRecord | null;
  items: ReconciliationItem[];
  wrong_medicines: WrongMedicine[];
  unresolved_bottles: UnresolvedBottle[];
}

export interface SignOffRecord {
  id: number;
  signed_at: string;
  operator: string;
  mrn: string | null;
  form_number: string | null;
  summary_status: ReconciliationResult["summary_status"];
  note: string;
  result: ReconciliationResult;
}

export type MockBottleScenario = "all_matched" | "short_one" | "wrong_medicine" | "ambiguous_bottle";
