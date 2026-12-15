# 跨主機簡易實驗紀錄（`experiments/logs/`）

本資料夾僅存放**輕量 JSON 實驗摘要**（納入 Git 版本控制，方便多台主機與論文彙整）；原始大圖與完整產物統一放在被 `.gitignore` 排除的 `runs/`。

## 目錄分類（對齊實驗階段）

| 子資料夾 | 實驗範圍 |
| --- | --- |
| `return_form/` | 退藥單解析與消融（去傾斜、`cell_crop`、病歷號、藥典雙向驗證） |
| `acquisition/` | 藥瓶定位、對焦與取像策略（旋轉、IoMin、`fast-autofocus`、平台 vs 滾筒 vs RL） |
| `recognition/` | 藥瓶辨識與查庫（OCR 容錯、純 DINO vs OCR＋DINO 融合） |
| `end_to_end/` | 全流程實測與跨方案系統級比較（總耗時、GPU vs CPU） |

## 防衝突命名規則

每筆實驗獨立存檔，不共用同一個總表，徹底避免多台主機同時 `git push` 衝突：

```text
experiments/logs/<category>/YYYYMMDD_HHMMSS_<主機名稱>_<實驗簡稱>.json
```

建議直接呼叫 `experiments.log_utils.save_experiment_log(category, tag, config=..., metrics=..., notes=...)`。
