import { useEffect, useMemo, useRef, useState, type ChangeEvent } from "react";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  ClipboardCheck,
  Cpu,
  FileText,
  Loader2,
  Lock,
  PackageSearch,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Upload,
  UserRound,
  Video,
  VideoOff,
  XCircle,
} from "lucide-react";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardFooter, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Separator } from "@/components/ui/separator";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { createBackend } from "@/services/backend";
import type {
  BackendHealth,
  BackendKind,
  ExpectedManifest,
  MockBottleScenario,
  PatientRecord,
  ReconciliationItem,
  ReconciliationResult,
  SignOffRecord,
  WorkflowStage,
} from "@/types/verification";

const STAGES: { key: WorkflowStage; step: number; label: string }[] = [
  { key: "WAITING_FORM", step: 1, label: "掃描退藥單" },
  { key: "WAITING_BOTTLES", step: 2, label: "等待放置藥瓶" },
  { key: "REVIEWING", step: 3, label: "比對病歷與數量" },
  { key: "COMPLETED", step: 4, label: "OK 結案留存" },
];

const SCENARIO_OPTIONS: { id: MockBottleScenario; label: string }[] = [
  { id: "all_matched", label: "全部吻合" },
  { id: "short_one", label: "缺件（少 1 件）" },
  { id: "wrong_medicine", label: "混入還錯藥" },
  { id: "ambiguous_bottle", label: "模糊瓶待確認" },
];

function itemStatusBadge(status: ReconciliationItem["status"]) {
  switch (status) {
    case "matched":
      return <Badge variant="success">吻合</Badge>;
    case "missing":
      return <Badge variant="danger">缺件</Badge>;
    case "excess":
      return <Badge variant="danger">多件</Badge>;
    default:
      return <Badge variant="warning">待確認</Badge>;
  }
}

function dosageBadge(forms: string[]) {
  if (forms.includes("injection") || forms.includes("ampoule") || forms.includes("vial")) {
    return <Badge variant="default">針劑</Badge>;
  }
  if (forms.includes("tablet") || forms.includes("capsule")) {
    return <Badge variant="secondary">口服</Badge>;
  }
  return <Badge variant="outline">其他</Badge>;
}

export default function App() {
  const [backendKind, setBackendKind] = useState<BackendKind>("http-python");
  const backend = useMemo(() => createBackend(backendKind), [backendKind]);
  const sampleForms = useMemo(() => backend.listSampleForms(), [backend]);

  const [health, setHealth] = useState<BackendHealth | null>(null);
  const [stage, setStage] = useState<WorkflowStage>("WAITING_FORM");
  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [manifest, setManifest] = useState<ExpectedManifest | null>(null);
  const [patient, setPatient] = useState<PatientRecord | null>(null);
  const [reconciliation, setReconciliation] = useState<ReconciliationResult | null>(null);
  const [scenario, setScenario] = useState<MockBottleScenario>("all_matched");
  const [guardNotice, setGuardNotice] = useState<string | null>(null);
  const [signOffDialogOpen, setSignOffDialogOpen] = useState(false);
  const [signOffNote, setSignOffNote] = useState("");
  const [lastSignOff, setLastSignOff] = useState<SignOffRecord | null>(null);
  const [auditHistory, setAuditHistory] = useState<SignOffRecord[]>([]);
  const [previewEnabled, setPreviewEnabled] = useState(true);
  const [previewNonce, setPreviewNonce] = useState(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const busy = busyMessage !== null;
  const currentStageIndex = STAGES.findIndex((s) => s.key === stage);
  const livePreviewUrl = backend.getLivePreviewUrl();
  const activeStreamSrc =
    livePreviewUrl && health && previewEnabled ? `${livePreviewUrl}?t=${previewNonce}` : null;

  // Check backend health & load immutable audit history when backend changes
  useEffect(() => {
    let active = true;
    (async () => {
      const h = await backend.checkHealth();
      if (!active) return;
      setHealth(h);
      if (h) {
        try {
          const hist = await backend.listSignOffs();
          if (active) setAuditHistory(hist);
        } catch {
          // Ignore if offline
        }
      } else if (backendKind === "http-python") {
        setErrorMessage("尚未偵測到本機 Python API（http://127.0.0.1:8765）。請啟動 `python -m src.core.api_server` 或切換至離線模擬模式。");
      }
    })();
    return () => {
      active = false;
    };
  }, [backend, backendKind]);

  function checkFormLocked(incomingLabel: string): boolean {
    if (stage === "WAITING_FORM") return false;
    setGuardNotice(
      `已忽略新退藥單（${incomingLabel}）：目前鎖定在病歷號 ${manifest?.mrn ?? "—"} 的「${
        stage === "WAITING_BOTTLES" ? "等待放置藥瓶" : stage === "REVIEWING" ? "待 OK 結案" : "已結案"
      }」階段。若要更換下一張退藥單，請先按「取消本次作業」。`
    );
    return true;
  }

  async function acceptManifest(parsed: ExpectedManifest) {
    if (!parsed.items || parsed.items.length === 0) {
      throw new Error("未在影像中辨識到任何退藥品項，請確認退藥單完整入鏡且光線清晰。");
    }
    const patientRecord = await backend.lookupPatient(parsed.mrn);
    setManifest(parsed);
    setPatient(patientRecord);
    setReconciliation(null);
    setLastSignOff(null);
    setStage("WAITING_BOTTLES");
  }

  async function handleCaptureLiveForm() {
    if (busy || checkFormLocked("鏡頭實拍退藥單")) return;
    setBusyMessage("正在啟動 USB 鏡頭對焦拍攝並執行 PP-OCRv6 退藥單解析…");
    setErrorMessage(null);
    setGuardNotice(null);
    try {
      const parsed = await backend.captureReturnForm();
      await acceptManifest(parsed);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMessage(null);
    }
  }

  async function handleUploadFormFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || busy || checkFormLocked(file.name)) return;
    setBusyMessage(`正在以 PP-OCRv6 解析退藥單圖檔（${file.name}）…`);
    setErrorMessage(null);
    setGuardNotice(null);
    try {
      const parsed = await backend.uploadReturnForm(file);
      await acceptManifest(parsed);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMessage(null);
    }
  }

  async function handleMockFormPreset(presetId: string) {
    const target = sampleForms.find((f) => f.id === presetId);
    if (busy || checkFormLocked(target?.label ?? presetId)) return;
    setBusyMessage("正在載入模擬退藥單…");
    setErrorMessage(null);
    setGuardNotice(null);
    try {
      const parsed = await backend.parseReturnForm(presetId);
      await acceptManifest(parsed);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMessage(null);
    }
  }

  async function handleScanBottles() {
    if (!manifest || busy) return;
    if (stage !== "WAITING_BOTTLES" && stage !== "REVIEWING") return;
    setBusyMessage(
      backendKind === "http-python"
        ? "正在以 YOLO11n 定位桌上藥瓶、逐瓶快速對焦、PP-OCRv6 辨識與核對…"
        : "正在模擬掃描桌上藥瓶並執行核對…"
    );
    setErrorMessage(null);
    setGuardNotice(null);
    try {
      const bottles = await backend.scanBottles(manifest, scenario);
      const result = await backend.reconcile(manifest, bottles);
      setReconciliation(result);
      setStage("REVIEWING");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMessage(null);
    }
  }

  function handleCancelCurrentCase() {
    if (busy) return;
    setManifest(null);
    setPatient(null);
    setReconciliation(null);
    setLastSignOff(null);
    setSignOffNote("");
    setErrorMessage(null);
    setGuardNotice("已取消本次退藥作業，系統回到「等待退藥單」狀態，現在可以放置下一張退藥單。");
    setStage("WAITING_FORM");
  }

  async function handleConfirmSignOff() {
    if (!reconciliation || busy) return;
    setBusyMessage("正在寫入不可覆寫的結案稽核紀錄…");
    setErrorMessage(null);
    try {
      const rec = await backend.signOff(reconciliation, "現場藥師", signOffNote);
      const history = await backend.listSignOffs();
      setLastSignOff(rec);
      setAuditHistory(history);
      setSignOffDialogOpen(false);
      setSignOffNote("");
      setGuardNotice(null);
      setStage("COMPLETED");
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : String(err));
    } finally {
      setBusyMessage(null);
    }
  }

  function handleStartNextCase() {
    setManifest(null);
    setPatient(null);
    setReconciliation(null);
    setLastSignOff(null);
    setGuardNotice(null);
    setErrorMessage(null);
    setStage("WAITING_FORM");
  }

  function switchBackend(next: BackendKind) {
    if (stage !== "WAITING_FORM" || busy) return;
    setErrorMessage(null);
    setGuardNotice(null);
    setBackendKind(next);
  }

  const totalExpected = manifest
    ? manifest.items.reduce((acc, item) => acc + (item.actual_qty ?? item.declared_qty ?? 0), 0)
    : 0;
  const totalObserved = reconciliation
    ? reconciliation.items.reduce((acc, item) => acc + item.observed_qty, 0)
    : 0;

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/webp"
        className="hidden"
        onChange={handleUploadFormFile}
      />

      {/* Top Bar */}
      <header className="sticky top-0 z-20 border-b bg-white/95 backdrop-blur">
        <div
          className={`mx-auto flex items-center justify-between px-6 py-3.5 ${
            livePreviewUrl ? "max-w-[1680px]" : "max-w-6xl"
          }`}
        >
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-primary text-primary-foreground shadow-sm">
              <ClipboardCheck className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold leading-tight">注射劑退藥核對工作台</h1>
              <p className="text-xs text-muted-foreground">
                {health ? `${backend.displayName}｜${health.device}｜藥典 ${health.catalog_entries} 筆` : backend.displayName}
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <div className="flex rounded-lg border bg-slate-100 p-0.5 text-xs">
              <button
                type="button"
                disabled={stage !== "WAITING_FORM" || busy}
                onClick={() => switchBackend("http-python")}
                className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                  backendKind === "http-python"
                    ? "bg-white text-primary shadow-sm"
                    : "text-muted-foreground hover:text-foreground disabled:opacity-50"
                }`}
              >
                實機模式（相機＋GPU）
              </button>
              <button
                type="button"
                disabled={stage !== "WAITING_FORM" || busy}
                onClick={() => switchBackend("mock")}
                className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                  backendKind === "mock"
                    ? "bg-white text-primary shadow-sm"
                    : "text-muted-foreground hover:text-foreground disabled:opacity-50"
                }`}
              >
                離線模擬（Mock）
              </button>
            </div>

            <Badge variant={health ? "success" : "danger"} className="gap-1 py-1 text-xs">
              <Cpu className="h-3 w-3" />
              {health ? "後端已連線" : "後端未連線"}
            </Badge>
            <Badge variant="secondary" className="py-1 text-xs">
              已結案 {auditHistory.length} 筆
            </Badge>
          </div>
        </div>
      </header>

      <main
        className={`mx-auto space-y-5 px-6 py-6 ${
          livePreviewUrl ? "max-w-[1680px]" : "max-w-6xl"
        }`}
      >
        {/* 4-Step Workflow Stepper */}
        <Card>
          <CardContent className="p-4">
            <div className="grid grid-cols-4 gap-3">
              {STAGES.map((s, idx) => {
                const isActive = s.key === stage;
                const isDone = idx < currentStageIndex || (stage === "COMPLETED" && idx === 3);
                return (
                  <div
                    key={s.key}
                    className={`flex items-center gap-3 rounded-lg border px-3.5 py-2.5 transition-colors ${
                      isActive
                        ? "border-primary bg-primary/5 text-primary shadow-sm"
                        : isDone
                          ? "border-emerald-200 bg-emerald-50/70 text-emerald-800"
                          : "border-slate-200 bg-slate-50/60 text-muted-foreground"
                    }`}
                  >
                    <div
                      className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-bold ${
                        isActive
                          ? "bg-primary text-primary-foreground"
                          : isDone
                            ? "bg-emerald-600 text-white"
                            : "bg-slate-200 text-slate-600"
                      }`}
                    >
                      {isDone && !isActive ? "✓" : s.step}
                    </div>
                    <div className="min-w-0">
                      <div className="truncate text-sm font-semibold">{s.label}</div>
                      <div className="text-[11px] opacity-80">
                        {isActive ? "目前階段" : isDone ? "已完成" : "待進行"}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </CardContent>
        </Card>

        {busyMessage && (
          <Alert variant="info">
            <Loader2 className="h-4 w-4 animate-spin" />
            <AlertTitle>執行中，請稍候</AlertTitle>
            <AlertDescription>{busyMessage}</AlertDescription>
          </Alert>
        )}

        {errorMessage && (
          <Alert variant="destructive">
            <AlertTriangle className="h-4 w-4" />
            <AlertTitle>作業訊息</AlertTitle>
            <AlertDescription>{errorMessage}</AlertDescription>
          </Alert>
        )}

        {guardNotice && (
          <Alert variant={stage === "WAITING_FORM" ? "info" : "warning"}>
            <Lock className="h-4 w-4" />
            <AlertTitle>{stage === "WAITING_FORM" ? "流程狀態通知" : "流程鎖定防呆生效"}</AlertTitle>
            <AlertDescription>{guardNotice}</AlertDescription>
          </Alert>
        )}

        {/* Main Responsive Workspace (2 cols on lg, 3 cols on xl with live camera docked on the right) */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          {/* Left Column: Patient MRN + Flow Control */}
          <div className={`space-y-5 lg:col-span-4 ${livePreviewUrl ? "xl:col-span-3" : ""}`}>
            <Card>
              <CardHeader className="pb-3">
                <div className="flex items-center justify-between">
                  <CardTitle className="flex items-center gap-2">
                    <UserRound className="h-4 w-4 text-primary" />
                    病歷號與病人資訊
                  </CardTitle>
                  {stage !== "WAITING_FORM" && (
                    <Badge variant="default" className="gap-1">
                      <Lock className="h-3 w-3" />
                      單據鎖定中
                    </Badge>
                  )}
                </div>
                <CardDescription>比對假病歷資料庫（mock_patients.sqlite3）</CardDescription>
              </CardHeader>
              <CardContent className="space-y-3">
                {!manifest ? (
                  <div className="rounded-lg border border-dashed bg-slate-50 p-5 text-center text-sm text-muted-foreground">
                    尚未掃描退藥單
                    <div className="mt-1 text-xs">
                      {backendKind === "http-python"
                        ? "請將退藥單放於鏡頭下，按下「相機直拍退藥單」"
                        : "請從下方選擇一張模擬退藥單開始"}
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="rounded-lg border bg-slate-50 px-4 py-3">
                      <div className="text-xs text-muted-foreground">病歷號（MRN）</div>
                      <div className="mt-0.5 font-mono text-2xl font-bold tracking-wider text-slate-900">
                        {manifest.mrn ?? "未讀出"}
                      </div>
                      <div className="mt-1 text-xs text-muted-foreground">
                        單號：{manifest.form_number ?? "—"} ｜ 開單日：{manifest.issued_date ?? "—"}
                      </div>
                    </div>

                    {patient ? (
                      <div className="space-y-2 text-sm">
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">姓名 / 性別</span>
                          <span className="font-medium">
                            {patient.name}（{patient.gender}）
                          </span>
                        </div>
                        <div className="flex justify-between">
                          <span className="text-muted-foreground">床號 / 主治醫師</span>
                          <span className="font-medium">
                            {patient.ward_bed} / {patient.attending_physician}
                          </span>
                        </div>
                        <Separator />
                        <div className="flex items-center justify-between pt-1">
                          <span className="text-xs text-muted-foreground">HIS 退藥紀錄</span>
                          {patient.has_his_return_record ? (
                            <Badge variant="success">系統已有退藥紀錄</Badge>
                          ) : (
                            <Badge variant="warning">系統無紀錄（紙本核對）</Badge>
                          )}
                        </div>
                      </div>
                    ) : (
                      <Alert variant="warning">
                        <AlertTriangle className="h-4 w-4" />
                        <AlertTitle>查無病歷主檔</AlertTitle>
                        <AlertDescription>假病歷資料庫未找到此病歷號，請人工確認。</AlertDescription>
                      </Alert>
                    )}
                  </>
                )}
              </CardContent>
            </Card>

            {/* Step Action Control Panel */}
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="flex items-center gap-2">
                  <FileText className="h-4 w-4 text-primary" />
                  操作與流程控制
                </CardTitle>
                <CardDescription>
                  {stage === "WAITING_FORM"
                    ? "步驟 1：掃描退藥單以鎖定本次核對"
                    : stage === "WAITING_BOTTLES"
                      ? "步驟 2：請放置藥瓶，此時再拍新退藥單將被忽略"
                      : stage === "REVIEWING"
                        ? "步驟 3：檢視病歷與數量差異後按 OK 結案"
                        : "步驟 4：本次核對已寫入不可覆寫的結案紀錄"}
                </CardDescription>
              </CardHeader>

              <CardContent className="space-y-3">
                {backendKind === "http-python" ? (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs font-medium text-muted-foreground">
                      <span>{stage === "WAITING_FORM" ? "退藥單取像（真實鏡頭 / 圖檔）" : "退藥單按鈕（鎖定中）"}</span>
                      {stage !== "WAITING_FORM" && <span className="text-amber-700">鎖定中</span>}
                    </div>
                    <Button
                      className="w-full"
                      size="lg"
                      variant={stage === "WAITING_FORM" ? "default" : "outline"}
                      disabled={busy || !health}
                      onClick={handleCaptureLiveForm}
                    >
                      <Camera className="h-4 w-4" />
                      相機直拍退藥單（USB 鏡頭）
                    </Button>
                    <Button
                      className="w-full"
                      variant="outline"
                      disabled={busy || !health}
                      onClick={() => {
                        if (checkFormLocked("上傳退藥單圖檔")) return;
                        fileInputRef.current?.click();
                      }}
                    >
                      <Upload className="h-4 w-4" />
                      上傳退藥單圖片檔（JPG / PNG）
                    </Button>
                  </div>
                ) : (
                  <div className="space-y-2">
                    <div className="flex items-center justify-between text-xs font-medium text-muted-foreground">
                      <span>{stage === "WAITING_FORM" ? "模擬放置退藥單" : "防呆測試：直接放入下一張退藥單"}</span>
                      {stage !== "WAITING_FORM" && <span className="text-amber-700">鎖定中（應無反應）</span>}
                    </div>
                    <div className="space-y-2">
                      {sampleForms.map((preset) => (
                        <button
                          key={preset.id}
                          type="button"
                          disabled={busy}
                          onClick={() => handleMockFormPreset(preset.id)}
                          className={`w-full rounded-lg border p-2.5 text-left transition-colors ${
                            stage === "WAITING_FORM"
                              ? "border-slate-200 bg-white hover:border-primary hover:bg-primary/5"
                              : "border-dashed border-slate-200 bg-slate-50/70 text-slate-500 hover:border-amber-300"
                          }`}
                        >
                          <div className="text-sm font-semibold">{preset.label}</div>
                          <div className="mt-0.5 text-xs text-muted-foreground">{preset.description}</div>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {(stage === "WAITING_BOTTLES" || stage === "REVIEWING") && (
                  <>
                    <Separator />
                    <div className="space-y-2">
                      {backendKind === "mock" && (
                        <>
                          <div className="text-xs font-medium text-muted-foreground">模擬桌上藥瓶情境</div>
                          <div className="grid grid-cols-2 gap-1.5">
                            {SCENARIO_OPTIONS.map((opt) => (
                              <button
                                key={opt.id}
                                type="button"
                                onClick={() => setScenario(opt.id)}
                                className={`rounded-md border px-2.5 py-2 text-left text-xs transition-colors ${
                                  scenario === opt.id
                                    ? "border-primary bg-primary/10 font-semibold text-primary"
                                    : "border-slate-200 bg-white hover:bg-slate-50"
                                }`}
                              >
                                {opt.label}
                              </button>
                            ))}
                          </div>
                        </>
                      )}
                      <Button className="w-full" size="lg" disabled={busy || !health} onClick={handleScanBottles}>
                        <PackageSearch className="h-4 w-4" />
                        {stage === "WAITING_BOTTLES"
                          ? backendKind === "http-python"
                            ? "已放置藥瓶，啟動鏡頭掃描核對"
                            : "已放置藥瓶，開始模擬掃描核對"
                          : "重新掃描桌上藥瓶"}
                      </Button>
                    </div>
                  </>
                )}
              </CardContent>

              {stage !== "WAITING_FORM" && (
                <CardFooter className="flex flex-col gap-2 border-t pt-4">
                  {stage === "REVIEWING" && (
                    <Button
                      className="w-full bg-emerald-600 hover:bg-emerald-700"
                      size="lg"
                      disabled={busy}
                      onClick={() => setSignOffDialogOpen(true)}
                    >
                      <CheckCircle2 className="h-4 w-4" />
                      OK 確認結案
                    </Button>
                  )}
                  {stage === "COMPLETED" ? (
                    <Button className="w-full" size="lg" onClick={handleStartNextCase}>
                      <RefreshCw className="h-4 w-4" />
                      開始下一筆退藥核對
                    </Button>
                  ) : (
                    <Button
                      variant="outline"
                      className="w-full text-destructive hover:bg-red-50 hover:text-destructive"
                      disabled={busy}
                      onClick={handleCancelCurrentCase}
                    >
                      <XCircle className="h-4 w-4" />
                      取消本次作業（解除鎖定）
                    </Button>
                  )}
                </CardFooter>
              )}
            </Card>
          </div>

          {/* Right Workspace: stacks preview above table on <xl, splits into middle table + right sticky preview on xl+ */}
          <div
            className={
              livePreviewUrl
                ? "grid grid-cols-1 gap-5 lg:col-span-8 xl:col-span-9 xl:grid-cols-9 xl:items-start"
                : "space-y-5 lg:col-span-8"
            }
          >
            {/* Live Camera Preview Card (top on <xl, docked sticky on far right on xl+) */}
            {livePreviewUrl && (
              <div className="xl:order-2 xl:col-span-4 xl:sticky xl:top-20">
                <Card className="overflow-hidden">
                  <CardHeader className="flex flex-row flex-wrap items-start justify-between gap-2 space-y-0 pb-3">
                    <div className="min-w-0">
                      <CardTitle className="flex items-center gap-2">
                        <Video className="h-4 w-4 shrink-0 text-primary" />
                        即時鏡頭畫面（USB 相機）
                      </CardTitle>
                      <CardDescription className="mt-1">
                        {stage === "WAITING_FORM"
                          ? "請將退藥單完整置於畫面中央，再按左側「相機直拍退藥單」"
                          : stage === "WAITING_BOTTLES"
                            ? "請將藥瓶正面朝上平放於鏡頭內，再按左側「啟動鏡頭掃描核對」"
                            : "拍照或逐瓶對焦期間會自動暫停串流並共用同一鏡頭，掃畢自動續播"}
                      </CardDescription>
                    </div>
                    <div className="flex shrink-0 items-center gap-2">
                      {activeStreamSrc ? (
                        <Badge variant={busy ? "warning" : "success"} className="gap-1.5">
                          <span
                            className={`h-2 w-2 rounded-full ${
                              busy ? "bg-amber-500" : "animate-pulse bg-emerald-500"
                            }`}
                          />
                          {busy ? "對焦掃描中" : "即時串流中"}
                        </Badge>
                      ) : (
                        <Badge variant="outline">預覽已暫停</Badge>
                      )}
                      <Button
                        variant="outline"
                        size="sm"
                        disabled={!health}
                        onClick={() => {
                          setPreviewEnabled((prev) => {
                            const next = !prev;
                            if (next) setPreviewNonce((n) => n + 1);
                            return next;
                          });
                        }}
                      >
                        {previewEnabled ? (
                          <>
                            <VideoOff className="h-3.5 w-3.5" />
                            暫停預覽
                          </>
                        ) : (
                          <>
                            <Video className="h-3.5 w-3.5" />
                            開啟預覽
                          </>
                        )}
                      </Button>
                    </div>
                  </CardHeader>
                  <CardContent className="pt-0">
                    <div className="relative aspect-video w-full overflow-hidden rounded-lg border bg-slate-950">
                      {activeStreamSrc ? (
                        <img
                          src={activeStreamSrc}
                          alt="USB 相機即時預覽"
                          className="h-full w-full object-contain"
                        />
                      ) : (
                        <div className="flex h-full flex-col items-center justify-center gap-2 text-sm text-slate-400">
                          <VideoOff className="h-8 w-8 opacity-60" />
                          <span>{health ? "即時預覽已暫停，點擊右上角「開啟預覽」恢復" : "等待後端服務連線…"}</span>
                        </div>
                      )}
                      {busy && activeStreamSrc && (
                        <div className="absolute inset-0 flex items-center justify-center bg-slate-950/55 backdrop-blur-[1px]">
                          <div className="flex items-center gap-2.5 rounded-lg bg-white/95 px-4 py-2.5 text-sm font-semibold text-slate-900 shadow-lg">
                            <Loader2 className="h-4 w-4 animate-spin text-primary" />
                            對焦與辨識中（完成後自動恢復即時畫面）
                          </div>
                        </div>
                      )}
                    </div>
                  </CardContent>
                </Card>
              </div>
            )}

            {/* Medication Quantity Comparison & Alerts Column */}
            <div className={livePreviewUrl ? "space-y-5 xl:order-1 xl:col-span-5" : "space-y-5"}>
            {stage === "WAITING_FORM" && (
              <Card className="border-dashed">
                <CardContent className="flex flex-col items-center justify-center py-14 text-center">
                  <FileText className="h-12 w-12 text-slate-300" />
                  <h2 className="mt-4 text-lg font-semibold">請放入退藥申請單</h2>
                  <p className="mt-1 max-w-md text-sm text-muted-foreground">
                    系統會先透過 PP-OCRv6 辨識病歷號與退藥清單並鎖定本次作業，接著等待您放置藥瓶；在作業完成或取消前，放入下一張退藥單不會覆蓋目前進度。
                  </p>
                </CardContent>
              </Card>
            )}

            {stage === "WAITING_BOTTLES" && manifest && (
              <Alert variant="info">
                <PackageSearch className="h-4 w-4" />
                <AlertTitle>退藥單已確認，請放置藥瓶（共預期 {totalExpected} 件）</AlertTitle>
                <AlertDescription>
                  目前已鎖定病歷號 <strong>{manifest.mrn ?? "未讀出"}</strong> 的退藥清單。請把實體藥瓶放上平台後按下「啟動鏡頭掃描核對」；此時直接放下一張退藥單不會有反應，除非先按「取消本次作業」。
                </AlertDescription>
              </Alert>
            )}

            {reconciliation && (
              <Alert
                variant={
                  reconciliation.summary_status === "matched"
                    ? "success"
                    : reconciliation.summary_status === "discrepancy"
                      ? "destructive"
                      : "warning"
                }
              >
                {reconciliation.summary_status === "matched" ? (
                  <ShieldCheck className="h-4 w-4" />
                ) : (
                  <ShieldAlert className="h-4 w-4" />
                )}
                <AlertTitle>
                  {reconciliation.summary_status === "matched" && "核對結果：品項與數量完全吻合"}
                  {reconciliation.summary_status === "matched_with_review" &&
                    "核對結果：數量吻合（附實拍保守覆核提醒）"}
                  {reconciliation.summary_status === "needs_review" && "核對結果：有待確認項目，請藥師人工目視確認"}
                  {reconciliation.summary_status === "discrepancy" && "核對結果：發現數量差異或還錯藥，請確認後結案"}
                </AlertTitle>
                <AlertDescription>
                  病歷號 <strong>{reconciliation.mrn ?? "—"}</strong>｜單上應退 <strong>{totalExpected}</strong>{" "}
                  件，已獨立確認 <strong>{totalObserved}</strong> 件
                  {reconciliation.wrong_medicines.length > 0 &&
                    `，另檢出還錯藥 ${reconciliation.wrong_medicines.length} 件`}
                  {reconciliation.unresolved_bottles.length > 0 &&
                    `，另有模糊／待確認藥瓶 ${reconciliation.unresolved_bottles.length} 件（不自動硬配對）`}
                  。
                </AlertDescription>
              </Alert>
            )}

            {lastSignOff && stage === "COMPLETED" && (
              <Alert variant="success">
                <CheckCircle2 className="h-4 w-4" />
                <AlertTitle>已結案並寫入唯讀稽核紀錄（#{lastSignOff.id}）</AlertTitle>
                <AlertDescription>
                  操作員：{lastSignOff.operator} ｜ 結案時間：{lastSignOff.signed_at}
                  {lastSignOff.note ? ` ｜ 備註：${lastSignOff.note}` : ""}
                </AlertDescription>
              </Alert>
            )}

            {manifest && (
              <Card>
                <CardHeader className="pb-3">
                  <div className="flex items-center justify-between">
                    <div>
                      <CardTitle>退藥藥品與數量核對表</CardTitle>
                      <CardDescription>
                        {manifest.layout_label}（{manifest.source_file}）
                      </CardDescription>
                    </div>
                    <div className="text-right text-xs text-muted-foreground">
                      <div>應退總件數：{totalExpected}</div>
                      {reconciliation && <div>已確認件數：{totalObserved}</div>}
                    </div>
                  </div>
                </CardHeader>
                <CardContent>
                  <Table>
                    <TableHeader>
                      <TableRow>
                        <TableHead className="w-12">#</TableHead>
                        <TableHead className="w-24">醫令碼</TableHead>
                        <TableHead>院內標準品名</TableHead>
                        <TableHead className="w-20">劑型</TableHead>
                        <TableHead className="w-24 text-right">單上應退</TableHead>
                        <TableHead className="w-24 text-right">實掃確認</TableHead>
                        <TableHead className="w-28 text-center">核對狀態</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {manifest.items.map((item) => {
                        const recItem = reconciliation?.items.find((r) => r.line === item.line);
                        const expected = item.actual_qty ?? item.declared_qty;
                        return (
                          <TableRow key={item.line}>
                            <TableCell className="font-mono text-xs text-muted-foreground">{item.line}</TableCell>
                            <TableCell className="font-mono font-semibold">{item.code ?? "—"}</TableCell>
                            <TableCell>
                              <div className="font-medium">{item.chinese_name || item.name || "未鎖定"}</div>
                              <div className="text-xs text-muted-foreground">{item.name}</div>
                              {recItem && recItem.reasons.length > 0 && (
                                <div className="mt-1 text-xs font-medium text-red-600">
                                  {recItem.reasons.join("、")}
                                </div>
                              )}
                            </TableCell>
                            <TableCell>{dosageBadge(item.dosage_forms)}</TableCell>
                            <TableCell className="text-right font-mono text-base font-semibold">
                              {expected ?? "—"} <span className="text-xs font-normal">{item.unit ?? ""}</span>
                            </TableCell>
                            <TableCell className="text-right font-mono text-base font-semibold">
                              {recItem ? (
                                <>
                                  {recItem.observed_qty}{" "}
                                  <span className="text-xs font-normal">{item.unit ?? ""}</span>
                                </>
                              ) : (
                                <span className="text-xs font-normal text-muted-foreground">待掃描</span>
                              )}
                            </TableCell>
                            <TableCell className="text-center">
                              {recItem ? itemStatusBadge(recItem.status) : <Badge variant="outline">等待藥瓶</Badge>}
                            </TableCell>
                          </TableRow>
                        );
                      })}
                    </TableBody>
                  </Table>
                </CardContent>
              </Card>
            )}

            {reconciliation && reconciliation.wrong_medicines.length > 0 && (
              <Card className="border-red-300 bg-red-50/40">
                <CardHeader className="pb-2">
                  <CardTitle className="text-red-800">還錯藥警示（不在本張退藥單上）</CardTitle>
                </CardHeader>
                <CardContent className="space-y-2">
                  {reconciliation.wrong_medicines.map((wm) => (
                    <div
                      key={wm.bottle_id}
                      className="flex items-center justify-between rounded-md border border-red-200 bg-white px-3 py-2 text-sm"
                    >
                      <div>
                        <span className="font-mono font-bold text-red-700">Bottle #{wm.bottle_id}</span>
                        <span className="mx-2 font-mono">{wm.code}</span>
                        <span className="font-medium">{wm.chinese_name || wm.name}</span>
                      </div>
                      <Badge variant="danger">{wm.detail}</Badge>
                    </div>
                  ))}
                </CardContent>
              </Card>
            )}

            {reconciliation && reconciliation.unresolved_bottles.length > 0 && (
              <Card className="border-amber-300 bg-amber-50/40">
                <CardHeader className="pb-2">
                  <CardTitle className="text-amber-900">待確認藥瓶（不自動硬配對）</CardTitle>
                  <CardDescription>
                    依醫療安全規範，辨識模糊或對焦存疑的藥瓶不計入吻合數量，請操作員人工目視確認。
                  </CardDescription>
                </CardHeader>
                <CardContent className="space-y-2">
                  {reconciliation.unresolved_bottles.map((ub) => (
                    <div
                      key={ub.bottle_id}
                      className="flex items-center justify-between rounded-md border border-amber-200 bg-white px-3 py-2 text-sm"
                    >
                      <div>
                        <span className="font-mono font-bold text-amber-800">Bottle #{ub.bottle_id}</span>
                        <span className="ml-2 text-muted-foreground">{ub.reason}</span>
                      </div>
                      <Badge variant="warning">{ub.status}</Badge>
                    </div>
                  ))}
                </CardContent>
              </Card>
            )}

            {auditHistory.length > 0 && (
              <Card>
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm">已結案稽核紀錄（唯讀 SQLite）</CardTitle>
                </CardHeader>
                <CardContent className="space-y-2">
                  {auditHistory.slice(0, 10).map((rec) => (
                    <div
                      key={rec.id}
                      className="flex items-center justify-between rounded-md border bg-slate-50 px-3 py-2 text-xs"
                    >
                      <div>
                        <span className="font-mono font-semibold">#{rec.id}</span>
                        <span className="mx-2 font-mono">MRN {rec.mrn ?? "—"}</span>
                        <span className="text-muted-foreground">{rec.signed_at}</span>
                        {rec.note && <span className="ml-2 text-slate-700">｜{rec.note}</span>}
                      </div>
                      <Badge variant={rec.summary_status === "discrepancy" ? "danger" : "success"}>
                        {rec.summary_status}
                      </Badge>
                    </div>
                  ))}
                </CardContent>
              </Card>
            )}
            </div>
          </div>
        </div>
      </main>

      <Dialog open={signOffDialogOpen} onOpenChange={setSignOffDialogOpen}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>確認結案（唯讀稽核留存）</DialogTitle>
            <DialogDescription>
              按下「確認 OK 結案」後，病歷號 <strong>{reconciliation?.mrn ?? "—"}</strong>{" "}
              的核對結果將寫入不可覆寫的結案紀錄。
            </DialogDescription>
          </DialogHeader>
          <div className="space-y-2 py-2">
            <label className="text-sm font-medium" htmlFor="signoff-note">
              操作員備註（選填）
            </label>
            <textarea
              id="signoff-note"
              rows={3}
              value={signOffNote}
              onChange={(e) => setSignOffNote(e.target.value)}
              placeholder="例如：已人工核對實退量、已通知病房補件…"
              className="w-full rounded-md border border-input bg-background px-3 py-2 text-sm focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>
          <DialogFooter>
            <Button variant="outline" onClick={() => setSignOffDialogOpen(false)}>
              返回檢查
            </Button>
            <Button
              className="bg-emerald-600 hover:bg-emerald-700"
              disabled={busy}
              onClick={handleConfirmSignOff}
            >
              確認 OK 結案
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </div>
  );
}
