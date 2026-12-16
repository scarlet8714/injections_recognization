/**
 * Pluggable inference & reconciliation backend layer.
 *
 * UI components ONLY talk to `VerificationBackend`. Swapping from Mock -> Local Python HTTP
 * -> Tauri Rust / Mobile On-Device (ONNX Runtime / CoreML) requires zero React UI changes.
 */

import { invoke } from "@tauri-apps/api/core";
import type {
  BackendHealth,
  BackendKind,
  BottleEvidence,
  ExpectedManifest,
  MockBottleScenario,
  PatientRecord,
  ReconciliationItem,
  ReconciliationResult,
  SignOffRecord,
  UnresolvedBottle,
  WrongMedicine,
} from "@/types/verification";

export interface SampleFormPreset {
  id: string;
  label: string;
  description: string;
  mrn: string;
  manifest: ExpectedManifest;
}

export interface VerificationBackend {
  readonly kind: BackendKind;
  readonly displayName: string;
  checkHealth(): Promise<BackendHealth | null>;
  getLivePreviewUrl(): string | null;
  listSampleForms(): SampleFormPreset[];
  lookupPatient(mrn: string | null): Promise<PatientRecord | null>;
  parseReturnForm(presetId: string): Promise<ExpectedManifest>;
  captureReturnForm(): Promise<ExpectedManifest>;
  uploadReturnForm(file: File): Promise<ExpectedManifest>;
  scanBottles(manifest: ExpectedManifest, scenario?: MockBottleScenario): Promise<BottleEvidence[]>;
  reconcile(manifest: ExpectedManifest, bottles: BottleEvidence[]): Promise<ReconciliationResult>;
  signOff(result: ReconciliationResult, operator: string, note: string): Promise<SignOffRecord>;
  listSignOffs(): Promise<SignOffRecord[]>;
}

const MOCK_PATIENTS: Record<string, PatientRecord> = {
  "00002345": {
    mrn: "00002345",
    name: "王樣本",
    gender: "男",
    birth_date: "1991-04-18",
    ward_bed: "9B06-2",
    attending_physician: "周範例",
    has_his_return_record: true,
    his_form_number: "0000012345",
    his_return_items: [
      { drug_serial: 16472, code: "LASII", name: "Lasix 20mg 2mL inj", chinese_name: "來喜妥注射液", expected_qty: 2, unit: "支" },
      { drug_serial: 16384, code: "THROT", name: "Through 20mg tab", chinese_name: "便通樂膜衣錠", expected_qty: 1, unit: "粒" },
      { drug_serial: 17558, code: "GASTE", name: "Gaster 20mg tab", chinese_name: "非潰", expected_qty: 1, unit: "粒" },
    ],
  },
  "00006789": {
    mrn: "00006789",
    name: "林測試",
    gender: "女",
    birth_date: "1978-09-03",
    ward_bed: "7A12-1",
    attending_physician: "陳示範",
    has_his_return_record: false,
    his_form_number: null,
    his_return_items: [],
  },
  "00004512": {
    mrn: "00004512",
    name: "張模擬",
    gender: "男",
    birth_date: "1965-11-22",
    ward_bed: "5C03-1",
    attending_physician: "李內科",
    has_his_return_record: true,
    his_form_number: "0000012401",
    his_return_items: [
      { drug_serial: 15485, code: "CEFAZ", name: "Cefazolin 1000mg inj", chinese_name: "信華", expected_qty: 2, unit: "支" },
      { drug_serial: 16405, code: "TRANI", name: "Transamin 250mg 5mL inj", chinese_name: "斷血炎注射液", expected_qty: 1, unit: "支" },
      { drug_serial: 17294, code: "AMPI5", name: "Ampicillin 500mg inj", chinese_name: "安博黴素注射劑", expected_qty: 1, unit: "支" },
    ],
  },
};

const SAMPLE_FORMS: SampleFormPreset[] = [
  {
    id: "form-00002345",
    label: "病歷號 00002345（王樣本）",
    description: "本次實拍點陣樣張｜系統已有退藥紀錄（1 針劑＋2 口服）",
    mrn: "00002345",
    manifest: {
      source_file: "captured_form_00002345.png",
      layout_label: "點陣列印退藥申請單",
      mrn: "00002345",
      issued_date: "2026-11-12",
      form_number: "0000012345",
      items: [
        {
          line: 1,
          drug_serial: 16472,
          code: "LASII",
          name: "Lasix 20mg 2mL inj",
          chinese_name: "來喜妥注射液",
          unit: "支",
          dosage_forms: ["ampoule", "injection"],
          declared_qty: 2,
          actual_qty: 2,
          review: ["actual_quantity_review"],
        },
        {
          line: 2,
          drug_serial: 16384,
          code: "THROT",
          name: "Through 20mg tab",
          chinese_name: "便通樂膜衣錠",
          unit: "粒",
          dosage_forms: ["tablet"],
          declared_qty: 1,
          actual_qty: 1,
          review: ["actual_quantity_review"],
        },
        {
          line: 3,
          drug_serial: 17558,
          code: "GASTE",
          name: "Gaster 20mg tab",
          chinese_name: "非潰",
          unit: "粒",
          dosage_forms: ["tablet"],
          declared_qty: 1,
          actual_qty: 1,
          review: ["actual_quantity_review"],
        },
      ],
      review: [],
      requires_review: true,
    },
  },
  {
    id: "form-00006789",
    label: "病歷號 00006789（林測試）",
    description: "系統未預建退藥紀錄（僅有病歷主檔）｜純針劑紙本退藥",
    mrn: "00006789",
    manifest: {
      source_file: "paper_only_00006789.png",
      layout_label: "白底框線退藥申請單",
      mrn: "00006789",
      issued_date: "2026-12-15",
      form_number: "0000012488",
      items: [
        {
          line: 1,
          drug_serial: 15485,
          code: "CEFAZ",
          name: "Cefazolin 1000mg inj",
          chinese_name: "信華",
          unit: "支",
          dosage_forms: ["vial", "injection"],
          declared_qty: 2,
          actual_qty: null,
          review: [],
        },
        {
          line: 2,
          drug_serial: 16472,
          code: "LASII",
          name: "Lasix 20mg 2mL inj",
          chinese_name: "來喜妥注射液",
          unit: "支",
          dosage_forms: ["ampoule", "injection"],
          declared_qty: 1,
          actual_qty: null,
          review: [],
        },
      ],
      review: [],
      requires_review: false,
    },
  },
  {
    id: "form-00004512",
    label: "病歷號 00004512（張模擬）",
    description: "系統已有退藥紀錄｜多品項注射劑（共 4 支）",
    mrn: "00004512",
    manifest: {
      source_file: "injections_batch_00004512.png",
      layout_label: "點陣列印退藥申請單",
      mrn: "00004512",
      issued_date: "2026-12-16",
      form_number: "0000012401",
      items: [
        {
          line: 1,
          drug_serial: 15485,
          code: "CEFAZ",
          name: "Cefazolin 1000mg inj",
          chinese_name: "信華",
          unit: "支",
          dosage_forms: ["vial", "injection"],
          declared_qty: 2,
          actual_qty: 2,
          review: [],
        },
        {
          line: 2,
          drug_serial: 16405,
          code: "TRANI",
          name: "Transamin 250mg 5mL inj",
          chinese_name: "斷血炎注射液",
          unit: "支",
          dosage_forms: ["ampoule", "injection"],
          declared_qty: 1,
          actual_qty: 1,
          review: [],
        },
        {
          line: 3,
          drug_serial: 17294,
          code: "AMPI5",
          name: "Ampicillin 500mg inj",
          chinese_name: "安博黴素注射劑",
          unit: "支",
          dosage_forms: ["vial", "injection"],
          declared_qty: 1,
          actual_qty: 1,
          review: [],
        },
      ],
      review: [],
      requires_review: false,
    },
  },
];

function reconcileLocally(
  manifest: ExpectedManifest,
  bottles: BottleEvidence[],
  patient: PatientRecord | null
): ReconciliationResult {
  const confirmedBySerial = new Map<number, BottleEvidence[]>();
  const unresolvedBottles: UnresolvedBottle[] = [];

  for (const b of bottles) {
    if (b.status === "matched" && b.drug_serial !== null) {
      const list = confirmedBySerial.get(b.drug_serial) ?? [];
      list.push(b);
      confirmedBySerial.set(b.drug_serial, list);
    } else {
      unresolvedBottles.push({
        bottle_id: b.bottle_id,
        status: b.status,
        reason: b.reason,
        hint: b.chinese_name ?? b.name ?? undefined,
      });
    }
  }

  const linesBySerial = new Map<number, number[]>();
  const working = manifest.items.map((item, idx) => {
    const expectedQty = item.actual_qty ?? item.declared_qty;
    if (item.drug_serial !== null) {
      const arr = linesBySerial.get(item.drug_serial) ?? [];
      arr.push(idx);
      linesBySerial.set(item.drug_serial, arr);
    }
    return { item, expectedQty, allocated: [] as BottleEvidence[] };
  });

  const wrongMedicines: WrongMedicine[] = [];
  for (const [serial, list] of confirmedBySerial.entries()) {
    const targets = linesBySerial.get(serial);
    if (!targets || targets.length === 0) {
      for (const b of list) {
        wrongMedicines.push({
          bottle_id: b.bottle_id,
          drug_serial: b.drug_serial,
          code: b.code,
          name: b.name,
          chinese_name: b.chinese_name,
          detail: "此藥品未列於本張退藥申請單上",
        });
      }
      continue;
    }
    let remaining = [...list];
    for (const idx of targets) {
      const cap = working[idx].expectedQty;
      if (cap === null) {
        working[idx].allocated.push(...remaining);
        remaining = [];
        break;
      }
      working[idx].allocated.push(...remaining.slice(0, cap));
      remaining = remaining.slice(cap);
    }
    if (remaining.length > 0) {
      working[targets[targets.length - 1]].allocated.push(...remaining);
    }
  }

  let hasDiscrepancy = wrongMedicines.length > 0;
  let hasNeedsReview = unresolvedBottles.length > 0;

  const items: ReconciliationItem[] = working.map(({ item, expectedQty, allocated }) => {
    const observed = allocated.length;
    const reasons: string[] = [];
    let status: ReconciliationItem["status"];
    if (item.drug_serial === null || expectedQty === null) {
      status = "needs_review";
      hasNeedsReview = true;
      reasons.push(item.drug_serial === null ? "主檔未鎖定" : "單上數量未讀出");
    } else if (observed === expectedQty) {
      status = "matched";
    } else if (observed < expectedQty) {
      status = "missing";
      hasDiscrepancy = true;
      reasons.push(`少退 ${expectedQty - observed} ${item.unit ?? "件"}`);
    } else {
      status = "excess";
      hasDiscrepancy = true;
      reasons.push(`多退 ${observed - expectedQty} ${item.unit ?? "件"}`);
    }
    return {
      line: item.line,
      drug_serial: item.drug_serial,
      code: item.code,
      name: item.name,
      chinese_name: item.chinese_name,
      unit: item.unit,
      dosage_forms: item.dosage_forms,
      expected_qty: expectedQty,
      observed_qty: observed,
      status,
      matched_bottle_ids: allocated.map((b) => b.bottle_id),
      reasons,
    };
  });

  const requiresReview = hasDiscrepancy || hasNeedsReview || manifest.requires_review;
  const summaryStatus: ReconciliationResult["summary_status"] = hasDiscrepancy
    ? "discrepancy"
    : hasNeedsReview
      ? "needs_review"
      : manifest.requires_review
        ? "matched_with_review"
        : "matched";

  return {
    mrn: manifest.mrn,
    form_number: manifest.form_number,
    summary_status: summaryStatus,
    requires_review: requiresReview,
    form_review: manifest.items.flatMap((it) => it.review.map((r) => `Line ${it.line}: ${r}`)),
    patient,
    items,
    wrong_medicines: wrongMedicines,
    unresolved_bottles: unresolvedBottles,
  };
}

const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

export class MockVerificationBackend implements VerificationBackend {
  readonly kind: BackendKind = "mock";
  readonly displayName = "離線模擬模式（Mock）";
  private auditRecords: SignOffRecord[] = [];

  getLivePreviewUrl(): string | null {
    return null;
  }

  async checkHealth(): Promise<BackendHealth> {
    return {
      ok: true,
      device: "mock-offline",
      camera_index: 0,
      camera_rotate: 180,
      focus_search: "fast-autofocus",
      catalog_entries: 1478,
      mock_patients: Object.keys(MOCK_PATIENTS).length,
      audit_records: this.auditRecords.length,
    };
  }

  listSampleForms(): SampleFormPreset[] {
    return SAMPLE_FORMS;
  }

  async lookupPatient(mrn: string | null): Promise<PatientRecord | null> {
    if (!mrn) return null;
    return MOCK_PATIENTS[mrn] ?? null;
  }

  async parseReturnForm(presetId: string): Promise<ExpectedManifest> {
    await delay(220);
    const found = SAMPLE_FORMS.find((f) => f.id === presetId) ?? SAMPLE_FORMS[0];
    return structuredClone(found.manifest);
  }

  async captureReturnForm(): Promise<ExpectedManifest> {
    return this.parseReturnForm(SAMPLE_FORMS[0].id);
  }

  async uploadReturnForm(): Promise<ExpectedManifest> {
    return this.parseReturnForm(SAMPLE_FORMS[0].id);
  }

  async scanBottles(
    manifest: ExpectedManifest,
    scenario: MockBottleScenario = "all_matched"
  ): Promise<BottleEvidence[]> {
    await delay(320);
    const bottles: BottleEvidence[] = [];
    let nextId = 1;

    for (const item of manifest.items) {
      const qty = item.actual_qty ?? item.declared_qty ?? 1;
      for (let i = 0; i < qty; i++) {
        bottles.push({
          bottle_id: nextId++,
          status: "matched",
          reason: "exact_match",
          drug_serial: item.drug_serial,
          code: item.code,
          name: item.name,
          chinese_name: item.chinese_name,
        });
      }
    }

    if (scenario === "short_one" && bottles.length > 0) {
      bottles.shift();
    } else if (scenario === "wrong_medicine") {
      bottles.push({
        bottle_id: nextId++,
        status: "matched",
        reason: "exact_match",
        drug_serial: 17294,
        code: "AMPI5",
        name: "Ampicillin 500mg inj",
        chinese_name: "安博黴素注射劑",
      });
    } else if (scenario === "ambiguous_bottle" && bottles.length > 0) {
      bottles[0] = {
        ...bottles[0],
        status: "review",
        reason: "對焦品質存疑（weak_focus_peak）｜禁止自動配對",
      };
    }

    return bottles;
  }

  async reconcile(manifest: ExpectedManifest, bottles: BottleEvidence[]): Promise<ReconciliationResult> {
    const patient = await this.lookupPatient(manifest.mrn);
    return reconcileLocally(manifest, bottles, patient);
  }

  async signOff(result: ReconciliationResult, operator: string, note: string): Promise<SignOffRecord> {
    const record: SignOffRecord = {
      id: this.auditRecords.length + 1,
      signed_at: new Date().toLocaleString("zh-TW", { hour12: false }),
      operator: operator.trim() || "示範藥師",
      mrn: result.mrn,
      form_number: result.form_number,
      summary_status: result.summary_status,
      note: note.trim(),
      result: structuredClone(result),
    };
    this.auditRecords = [record, ...this.auditRecords];
    return record;
  }

  async listSignOffs(): Promise<SignOffRecord[]> {
    return [...this.auditRecords];
  }
}

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    throw new Error(`伺服器回傳非 JSON 內容（HTTP ${res.status}）`);
  }
  if (!res.ok) {
    const errMsg =
      data && typeof data === "object" && "error" in data && typeof (data as { error: unknown }).error === "string"
        ? (data as { error: string }).error
        : `HTTP ${res.status} 請求失敗`;
    throw new Error(errMsg);
  }
  return data as T;
}

/**
 * Live local Python HTTP API adapter (`python -m src.core.api_server` on 127.0.0.1:8765).
 */
export class HttpPythonBackend implements VerificationBackend {
  readonly kind: BackendKind = "http-python";
  readonly displayName = "實機模式（USB 相機＋Python GPU）";

  constructor(private readonly baseUrl = "http://127.0.0.1:8765") {}

  getLivePreviewUrl(): string | null {
    return `${this.baseUrl}/api/camera/stream`;
  }

  async checkHealth(): Promise<BackendHealth | null> {
    try {
      return await fetchJson<BackendHealth>(`${this.baseUrl}/api/health`);
    } catch {
      return null;
    }
  }

  listSampleForms(): SampleFormPreset[] {
    return SAMPLE_FORMS;
  }

  async lookupPatient(mrn: string | null): Promise<PatientRecord | null> {
    if (!mrn) return null;
    return fetchJson<PatientRecord | null>(`${this.baseUrl}/api/patients/${encodeURIComponent(mrn)}`);
  }

  async parseReturnForm(): Promise<ExpectedManifest> {
    return this.captureReturnForm();
  }

  async captureReturnForm(): Promise<ExpectedManifest> {
    return fetchJson<ExpectedManifest>(`${this.baseUrl}/api/form/capture`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
  }

  async uploadReturnForm(file: File): Promise<ExpectedManifest> {
    return fetchJson<ExpectedManifest>(
      `${this.baseUrl}/api/form/upload?name=${encodeURIComponent(file.name)}`,
      {
        method: "POST",
        body: file,
      }
    );
  }

  async scanBottles(): Promise<BottleEvidence[]> {
    const res = await fetchJson<{ bottles: BottleEvidence[] }>(`${this.baseUrl}/api/bottles/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    return res.bottles;
  }

  async reconcile(manifest: ExpectedManifest, bottles: BottleEvidence[]): Promise<ReconciliationResult> {
    return fetchJson<ReconciliationResult>(`${this.baseUrl}/api/reconcile`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ manifest, bottles }),
    });
  }

  async signOff(result: ReconciliationResult, operator: string, note: string): Promise<SignOffRecord> {
    return fetchJson<SignOffRecord>(`${this.baseUrl}/api/sign-off`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ result, operator, note }),
    });
  }

  async listSignOffs(): Promise<SignOffRecord[]> {
    return fetchJson<SignOffRecord[]>(`${this.baseUrl}/api/sign-offs`);
  }
}

/**
 * Reserved adapter for future Tauri v2 Rust / Mobile On-Device inference (ONNX Runtime / CoreML).
 */
export class TauriNativeBackend implements VerificationBackend {
  readonly kind: BackendKind = "tauri-native";
  readonly displayName = "Tauri 原生／手機端離線推論（預留介面）";

  getLivePreviewUrl(): string | null {
    return null;
  }

  async checkHealth(): Promise<BackendHealth | null> {
    try {
      await invoke("get_backend_capabilities");
      return null;
    } catch {
      return null;
    }
  }

  listSampleForms(): SampleFormPreset[] {
    return SAMPLE_FORMS;
  }

  async lookupPatient(): Promise<PatientRecord | null> {
    throw new Error("TauriNativeBackend 將於未來手機端 Rust/ONNX 階段實作。");
  }
  async parseReturnForm(): Promise<ExpectedManifest> {
    throw new Error("TauriNativeBackend 將於未來手機端 Rust/ONNX 階段實作。");
  }
  async captureReturnForm(): Promise<ExpectedManifest> {
    throw new Error("TauriNativeBackend 將於未來手機端 Rust/ONNX 階段實作。");
  }
  async uploadReturnForm(): Promise<ExpectedManifest> {
    throw new Error("TauriNativeBackend 將於未來手機端 Rust/ONNX 階段實作。");
  }
  async scanBottles(): Promise<BottleEvidence[]> {
    throw new Error("TauriNativeBackend 將於未來手機端 Rust/ONNX 階段實作。");
  }
  async reconcile(): Promise<ReconciliationResult> {
    throw new Error("TauriNativeBackend 將於未來手機端 Rust/ONNX 階段實作。");
  }
  async signOff(): Promise<SignOffRecord> {
    throw new Error("TauriNativeBackend 將於未來手機端 Rust/ONNX 階段實作。");
  }
  async listSignOffs(): Promise<SignOffRecord[]> {
    return [];
  }
}

export function createBackend(kind: BackendKind = "http-python"): VerificationBackend {
  switch (kind) {
    case "http-python":
      return new HttpPythonBackend();
    case "tauri-native":
      return new TauriNativeBackend();
    default:
      return new MockVerificationBackend();
  }
}
