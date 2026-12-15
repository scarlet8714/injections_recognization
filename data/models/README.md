# 模型權重目錄（`data/models/`）

為避免大型權重檔膨脹 Git 歷史，二進位權重不進版本控制，所有主機（Windows / Linux / Jetson）統一透過同目錄腳本安裝到相同路徑：

```powershell
# 自動下載官方模型（yolo11n.pt 與 PP-OCRv6 small det/rec）
.\.venv\Scripts\python.exe .\data\models\setup_models.py

# 只檢查目前模型是否齊全
.\.venv\Scripts\python.exe .\data\models\setup_models.py --check
```

## 標準檔案位置

| 檔案／資料夾 | 來源 | 用途 |
| --- | --- | --- |
| `data/models/PP-OCRv6_small_det_infer/` | 官方自動下載 | PP-OCRv6 文字偵測 |
| `data/models/PP-OCRv6_small_rec_infer/` | 官方自動下載 | PP-OCRv6 繁中／英文辨識 |
| `data/models/yolo11n.pt` | 官方自動下載 | YOLO11n COCO 預訓練底模 |
| `data/models/yolo11n_bottles.pt` | 自訓權重（由訓練機複製或執行 `python -m experiments.train_yolo` 產生） | 藥瓶偵測部署權重 |
