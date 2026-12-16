# 注射劑退藥核對系統（Injections Recognition）

醫院注射劑退藥核對系統：整合**印刷退藥單解析（含病歷號）**、**多瓶定位與快速對焦**、**PP-OCRv6 標籤辨識**、**嘉基院內 SQLite 藥品資料庫查詢**、**確定性核對引擎（含不可覆寫結案稽核）**與 **Tauri v2 ＋ React ＋ shadcn/ui 桌面工作台（含即時鏡頭畫面）**。所有核心流程支援 GPU（CUDA）與純 CPU 自動切換。

## 專案結構

```text
├── src/
│   ├── core/            # 穩定核心：資料契約、PP-OCRv6、藥品資料庫、退藥單解析、核對引擎、假病歷庫、本機 API
│   ├── hardware/        # USB 相機（含旋轉）與 Windows DirectShow 對焦控制（focus_control.exe）
│   └── strategies/      # 可插拔取像策略（平放／定焦／滾筒）與辨識策略（OCR／DINO）
├── desktop/             # Tauri v2 + React + TypeScript + shadcn/ui 操作員桌面工作台（可抽換後端介面）
├── data/
│   ├── database/        # 嘉基 1,478 筆 medicines.sqlite3（唯讀）、假病歷 mock_patients.sqlite3 與匯入腳本
│   ├── models/          # YOLO11n 與 PP-OCRv6 small 權重（不進 Git，由 setup_models.py 安裝）
│   └── dataset/         # 藥瓶偵測訓練／驗證資料集
├── experiments/         # 訓練與實驗腳本（如 train_yolo.py）及跨主機輕量實驗紀錄（experiments/logs/）
├── runs/                # 本機實拍影像、掃描結果與不可覆寫結案稽核資料庫（不進 Git）
├── tests/               # 離線單元測試（35 項，不需相機或 GPU）
└── docs/                # 操作手冊、報告與簡報（.pptx 不進 Git）
```

開發規範、醫療安全紅線與消融實驗原則見 [AGENTS.md](AGENTS.md)。

---

## 新機移機與環境安裝清單

換電腦 `git clone` 後，照以下 A → D 步驟即可完整還原開發與實機環境。

### A. Python 虛擬環境（Python 3.13）

於專案根目錄建立 `.venv`：

```powershell
python -m venv .venv
```

**1. NVIDIA GPU 環境（CUDA 12.6）**

```powershell
.\.venv\Scripts\python.exe -m pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

> **Windows 注意事項**：
> - 同行程同時使用 PyTorch 與 PaddlePaddle 時，須先載入 `torch` 再載入 `paddle`（核心程式已處理）。
> - 若出現 `cudnn_cnn64_9.dll` 載入錯誤，將 `.venv\Lib\site-packages\torch\lib\cudnn*64_9.dll` 複製覆蓋至 `.venv\Lib\site-packages\nvidia\cudnn\bin\` 以對齊 cuDNN 版本即可。

**2. 純 CPU 環境（無獨顯電腦）**

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

### B. 模型權重安裝（`data/models/`）

模型二進位檔不進 Git；新機執行以下指令自動下載官方 PP-OCRv6 small 與 `yolo11n.pt`，並檢查自訓權重是否到位：

```powershell
.\.venv\Scripts\python.exe .\data\models\setup_models.py
.\.venv\Scripts\python.exe .\data\models\setup_models.py --check
```

> **移機必備提醒**：自訓藥瓶偵測權重 `data/models/yolo11n_bottles.pt` 不在 Git 中，移機時請從原主機手動複製到 `data/models/yolo11n_bottles.pt`（或於新機執行 `python -m experiments.train_yolo` 重新訓練）。

### C. 桌面工作台環境（`desktop/`：Tauri v2 ＋ React ＋ shadcn/ui）

若需啟動或開發桌面 App，新機需安裝以下工具：

1. **Node.js（v22+）與 pnpm**：安裝 Node.js 後執行 `npm install -g pnpm`。
2. **Visual Studio C++ Build Tools**（Windows 編譯 Tauri 必備，勾選「使用 C++ 的桌面開發」含 Windows SDK）。
3. **Rust 工具鏈（`rustup`）**：下載並安裝官方 `rustup-init.exe`（預設 `stable-x86_64-pc-windows-msvc`），安裝後重開終端機確認 `rustc --version` 與 `cargo --version`。
4. **安裝前端相依套件**：

```powershell
Set-Location .\desktop
pnpm.cmd install
```

*(Windows PowerShell 若因執行原則阻擋 `pnpm.ps1`，改用 `pnpm.cmd` 即可。)*

### D. 移機快速驗證

```powershell
# 1. 離線單元測試（應 35/35 全數通過）
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# 2. 驗證前端 TypeScript 與 Vite 建置
Set-Location .\desktop; pnpm.cmd build
```

---

## 常用指令

以下預設從專案根目錄執行。`--device` 預設為 `auto`（有 GPU 自動用 `gpu:0`，否則退回 `cpu`；可手動指定 `--device cpu`）。

### 1. 啟動桌面核對工作台（實機模式：含即時鏡頭畫面）

開啟兩個終端機視窗：

```powershell
# 視窗 1：啟動本機 Python GPU API（常駐熱模型＋共用鏡頭 MJPEG 串流）
.\.venv\Scripts\python.exe -m src.core.api_server --host 127.0.0.1 --port 8765

# 視窗 2：啟動 Tauri v2 原生桌面視窗
Set-Location .\desktop
pnpm.cmd tauri dev
```

- 若只要在瀏覽器純看介面外觀／離線模擬流程（Mock 模式），僅執行 `cd desktop` 後跑 `pnpm.cmd dev`（`http://localhost:1420`）即可。
- 操作員按 **OK 確認結案** 後，會寫入本機不可覆寫的 SQLite 稽核檔 `runs/reconciliation_audit.sqlite3`。

### 2. 解析退藥單（CLI，支援消融實驗開關）

```powershell
.\.venv\Scripts\python.exe -m src.core.workflow parse-form <退藥單圖片路徑> -o .\runs\form_result.json
```

可用消融開關：
- `--no-auto-rotate`：關閉四方向自動轉正
- `--no-deskew`：關閉去傾斜座標對齊
- `--no-cell-crop`：關閉二階段短數字補讀
- `--no-catalog`：僅輸出 OCR 與表格解析結果，不查 SQLite
- `--device cpu`：強制使用 CPU 執行

### 3. 藥瓶掃描、離線辨識與端到端核對（CLI）

```powershell
# 檢查 USB 相機 DirectShow 對焦範圍與狀態
.\.venv\Scripts\python.exe -m src.core.workflow focus-info --camera-index 0

# 現場拍攝並辨識桌上藥瓶
.\.venv\Scripts\python.exe -m src.core.workflow scan-bottles --expected 4 --rotate 180 --focus-search fast-autofocus

# 離線重跑既有藥瓶掃描辨識
.\.venv\Scripts\python.exe -m src.core.workflow identify-scan .\runs\scan_20261215_030957_711680 -o .\runs\bottles_result.json

# 離線執行核對引擎（退藥單 JSON × 藥瓶辨識 JSON × 假病歷庫）
.\.venv\Scripts\python.exe -m src.core.workflow reconcile .\runs\form_result.json .\runs\bottles_result.json -o .\runs\reconcile_result.json
```

### 4. 資料庫維護與 YOLO11n 重訓

```powershell
# 重建假病歷測試資料庫（data/database/mock_patients.sqlite3）
.\.venv\Scripts\python.exe -m src.core.mock_his

# 更新嘉基院內藥品資料庫（data/database/medicines.sqlite3）
.\.venv\Scripts\python.exe .\data\database\import_medicines.py

# 重新訓練 YOLO11n 藥瓶偵測模型
.\.venv\Scripts\python.exe -m experiments.train_yolo
```

---

## 待辦事項（TODO）

- [ ] **定焦相機對焦評估與抽換支援**：實測定焦相機是否足以清晰辨識藥瓶標籤；於 `src/strategies/acquisition/` 新增定焦取像策略，並在 `workflow.py` 與 `api_server.py` 加上 `--fixed-focus`（或無手動對焦能力時自動切換）開關，方便與逐瓶快速對焦進行系統對照實驗。
- [ ] **淡粉紅色手寫退藥單獨立處理**：針對非結構化手寫退藥單（簡稱、跨欄填寫、劑量與數量混寫）另行設計辨識與覆核流程。
- [ ] **工作台自動化觸發**：於 `WAITING_BOTTLES` 階段偵測鏡頭畫面放入藥瓶且靜止穩定後自動開掃，減少手動點擊。
- [ ] **多視角／滾筒機構與 DINO 視覺融合**：依 `src/strategies/` 介面擴充滾筒取像與 OCR＋DINO 融合辨識策略，進行論文對照實驗。
- [ ] **跨平台／手機端後端抽換（預留）**：視需求實作 `desktop/` 的 `TauriNativeBackend`（Rust / ONNX Runtime / CoreML）。

---

## 相關文件與實驗紀錄

- [AGENTS.md](AGENTS.md)：專案架構分層、醫療安全紅線與論文消融規範
- [data/models/README.md](data/models/README.md)：模型標準位置與安裝說明
- [experiments/logs/README.md](experiments/logs/README.md)：跨主機防衝突簡易實驗紀錄規範（原始大圖放本機 `runs/`）
- [docs/focus_manual.md](docs/focus_manual.md) / [docs/pipeline_manual.md](docs/pipeline_manual.md)：對焦與訓練操作手冊
- [docs/退藥單辨識流程圖文詳解.pdf](docs/退藥單辨識流程圖文詳解.pdf)：退藥單各階段解析原理圖文說明
