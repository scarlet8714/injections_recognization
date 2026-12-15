# 跨主機簡易實驗紀錄（`experiments/logs/`）

本資料夾僅存放**輕量文字／JSON 實驗摘要**（納入 Git 版本控制，方便桌機、筆電與 Jetson 互相參考）；原始大圖與完整產物統一放在被 `.gitignore` 排除的 `runs/`。

## 防衝突命名規則

每筆實驗獨立存成一個檔案（不共用同一個總表，徹底避免多台主機 `git push` 時產生衝突）：

```text
YYYYMMDD_HHMMSS_<主機名稱>_<實驗簡稱>.json
```

範例：`20261215_031003_DESKTOP-WIN_warm-gpu-4bottles.json`

建議直接呼叫 `experiments.log_utils.save_experiment_log(tag, config=..., metrics=..., notes=...)` 自動產生符合規則的檔名與機器環境資訊。
