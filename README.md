# 注射劑退藥核對系統（Injections Recognition）

醫院注射劑退藥核對系統：整合**印刷退藥單解析（含病歷號）**、**多瓶定位與快速對焦**、**PP-OCRv6 標籤辨識**與**嘉基院內 SQLite 藥典查詢**。所有核心流程支援 GPU（CUDA）與純 CPU 自動切換。

## 專案結構

```text
├── src/
│   ├── core/            # 穩定核心：資料契約、PP-OCRv6 引擎、嘉基藥典查詢、退藥單解析、流程串接
│   ├── hardware/        # USB 相機（含旋轉）與 DirectShow 對焦控制
│   └── strategies/      # 可插拔取像策略（平放／滾筒）與辨識策略（OCR／DINO）
├── data/
│   ├── database/        # 嘉基 1,478 筆 medicines.sqlite3 與更新腳本
│   ├── models/          # YOLO11n 與 PP-OCRv6 small 權重
│   └── dataset/         # 藥瓶偵測訓練／驗證資料集
├── experiments/         # 訓練與實驗腳本（如 train_yolo.py）
├── runs/                # 實拍掃描與辨識輸出
├── tests/               # 離線單元測試
└── docs/                # 操作手冊與流程說明文件
```

開發規範與消融實驗原則見 [AGENTS.md](AGENTS.md)。

## 環境安裝（Python 3.13）

於專案根目錄建立虛擬環境 `.venv`：

```powershell
python -m venv .venv
```

### A. NVIDIA GPU 環境（CUDA 12.6）

```powershell
.\.venv\Scripts\python.exe -m pip install paddlepaddle-gpu==3.3.1 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements-gpu.txt
```

> **Windows 注意事項**：若同時使用 PyTorch GPU 與 PaddlePaddle-GPU 出現 `cudnn_cnn64_9.dll` 載入錯誤，將 `.venv\Lib\site-packages\torch\lib\cudnn*64_9.dll` 複製覆蓋至 `.venv\Lib\site-packages\nvidia\cudnn\bin\` 以對齊 cuDNN 版本即可。

### B. 純 CPU 環境（無獨顯電腦）

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
```

### C. 下載並確認模型權重（各主機統一安裝至 `data/models/`）

模型權重不進 Git；換新主機（Windows / Linux / Jetson）時執行以下指令即可自動下載官方權重到標準位置，並檢查自訓 `yolo11n_bottles.pt` 是否到位：

```powershell
.\.venv\Scripts\python.exe .\data\models\setup_models.py
.\.venv\Scripts\python.exe .\data\models\setup_models.py --check
```

## 常用指令

以下皆從專案根目錄執行。`--device` 預設為 `auto`（偵測到 GPU 自動使用 `gpu:0`，否則退回 `cpu`；亦可手動指定 `--device cpu`）。

### 1. 離線單元測試

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_*.py' -v
```

### 2. 解析退藥單（含病歷號、日期、單號與藥品主檔核對）

```powershell
.\.venv\Scripts\python.exe -m src.core.workflow parse-form <退藥單圖片路徑> -o .\runs\form_result.json
```

可用消融開關參數：
- `--no-auto-rotate`：關閉四方向自動轉正
- `--no-deskew`：關閉去傾斜座標對齊
- `--no-cell-crop`：關閉二階段短數字補讀
- `--no-catalog`：僅輸出 OCR 與表格解析結果，不查 SQLite
- `--device cpu`：強制使用 CPU 執行

### 3. 檢查 USB 相機對焦狀態

```powershell
.\.venv\Scripts\python.exe -m src.core.workflow focus-info --camera-index 0
```

### 4. 現場拍攝並辨識桌上藥瓶

```powershell
.\.venv\Scripts\python.exe -m src.core.workflow scan-bottles --expected 4 --rotate 180 --focus-search fast-autofocus
```

常用選項：
- `--expected N`：鏡頭前預期藥瓶數量
- `--rotate {0,90,180,270}`：鏡頭畫面順時針旋轉角度（預設 `180`）
- `--focus-search {full,range,autofocus,fast-autofocus}`：對焦搜尋模式
- `--no-iomin`：關閉重疊子框抑制（消融實驗用）
- `--device cpu`：強制以 CPU 執行偵測與 OCR

### 5. 離線重跑既有藥瓶掃描辨識

```powershell
.\.venv\Scripts\python.exe -m src.core.workflow identify-scan .\runs\scan_20261215_030957_711680 -o .\runs\bottles_result.json
```

### 6. 更新嘉基藥典資料庫 / 重訓 YOLO11n

```powershell
# 更新 data/database/medicines.sqlite3
.\.venv\Scripts\python.exe .\data\database\import_medicines.py

# 重新訓練 YOLO11n 藥瓶偵測模型
.\.venv\Scripts\python.exe -m experiments.train_yolo
```

## 相關文件與實驗紀錄

- [AGENTS.md](AGENTS.md)：專案架構分層、醫療安全與論文規範
- [data/models/README.md](data/models/README.md)：模型標準位置與安裝說明
- [experiments/logs/README.md](experiments/logs/README.md)：跨主機防衝突簡易實驗紀錄規範（原始大圖放本機 `runs/`）
- [退藥單辨識流程圖文詳解.pdf](docs/退藥單辨識流程圖文詳解.pdf)：退藥單各階段解析原理圖文說明
