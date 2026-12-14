# synth-scoliosis-gait

AIMI 期末專案：用 AASCE 的真實脊椎曲線變形 SMPL-X 人體，合成側彎步態剪影，補足 Scoliosis1K 稀少的陽性與中性樣本。模型（ScoNet-MT）與真實測試集不變，只改訓練資料。

完整計畫見 Proposal 文件：<https://claude.ai/artifact/HyzmA59X6NizWCuMpSDBdM>

## 目錄

| 路徑 | 內容 |
| --- | --- |
| `third_party/OpenGait/` | OpenGait（git submodule，不直接修改） |
| `configs/sconet/` | 各實驗的設定檔，路徑都相對於專案根目錄 |
| `scripts/run_opengait.py` | 單卡啟動器，Windows 可用，可指定 seed |
| `scripts/check_dataset.py` | 檢查解壓後的 Scoliosis1K 結構、類別數與各切分 |
| `scripts/make_dummy_dataset.py` | 產生假資料，用來測試訓練流程能否跑通 |
| `data/` | 資料集（不進版控），放法見 `data/README.md` |
| `output/` | 訓練輸出與 checkpoint（不進版控） |

## 環境

Python 3.10，RTX 4060 Ti 8 GB。

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
git submodule update --init
```

## 資料

1. 從 <https://zhouzi180.github.io/Scoliosis1K> 下載 `Scoliosis1K-sil-pkl.zip`，放到 `data/`。
2. 用申請到的密碼解壓（密碼不要寫進任何檔案）：

   ```powershell
   & "C:\Program Files\Git\usr\bin\unzip.exe" -q -P "<password>" data\Scoliosis1K-sil-pkl.zip -d data
   ```

3. 檢查：

   ```powershell
   .venv\Scripts\python scripts\check_dataset.py data\Scoliosis1K-sil-pkl
   ```

## 訓練與測試

```powershell
.venv\Scripts\python scripts\run_opengait.py --cfgs configs/sconet/e1_real_118.yaml --phase train --seed 0 --log_to_file
.venv\Scripts\python scripts\run_opengait.py --cfgs configs/sconet/e1_real_118.yaml --phase test --seed 0
```

輸出在 `output/Scoliosis1K/ScoNet/<save_name>_seed<N>/`。

先用假資料確認流程（約 20 個 iteration，會用到 GPU）：

```powershell
.venv\Scripts\python scripts\make_dummy_dataset.py output\_smoke
.venv\Scripts\python scripts\run_opengait.py --cfgs output/_smoke/smoke.yaml --phase train
.venv\Scripts\python scripts\run_opengait.py --cfgs output/_smoke/smoke.yaml --phase test
```

## 實驗對照

| # | 實驗 | 設定檔 |
| --- | --- | --- |
| E1 | 重現 ScoNet-MT（真實 1:1:8） | `configs/sconet/e1_real_118.yaml` |
| E2–E8 | 見 Proposal 第 6 節 | 尚未建立 |

## 注意

- OpenGait 的 `evaluate_scoliosis` 只輸出準確率與 macro precision / recall / F1。計畫需要的敏感度、特異度與三類各自 recall 要另外寫評估。
- 官方切分檔在 `third_party/OpenGait/datasets/Scoliosis1K/`：`112`、`114`、`118`（官方設定）、`1116`。
- Scoliosis1K、AASCE、AMASS、SMPL-X 都有授權限制，只公開腳本，不公開資料。
