# 兩人分工與執行手冊

E9 已完成訓練與驗證。兩台電腦可同時工作，不要啟動舊版整批訓練。下一次合併以能重現、知道誤差來自哪裡為目標。

| 負責人 | 先做 | 接著做 | 交付與檔案範圍 |
|---|---|---|---|
| A 主機／專案負責人 | 已驗證 E9，完成 E10 剪影變形和 E16 來源辨識原型 | 用固定分折比較輪廓、凍結 E1、零變形及角度訊號。收到 B 的姿態格式後執行體表轉移 | 負責 `research/warp.py`、`source.py`、`frozen.py`、`signal.py`、`transfer.py`、訓練與整合。提交彙總至 `reports/a/` |
| B 隊友／第二台電腦 | 依下方指令獨立驗證 E11／E12，先交付 24 列模擬結果 | 增加投影角度與幾何失配試驗，整理各條件的失敗率與誤差。若有合法 AASCE 標註再跑保留角點 | 負責 `research/register.py`、`bench_geometry.py` 和幾何測試。提交彙總至 `reports/b/` |

先依 [任務表](TASKS.md) 分別認領。B 有 GPU 時優先 GPU-01。CPU-01 可同時在另一個終端執行。兩項只共享程式，不共用輸出。下列模擬都不會啟動舊版步態訓練。

## GPU-01

使用 Python 3.10 和 NVIDIA GPU。從最新 main 建立 `b/e12-gpu`，若已經 clone 則跳過前兩行。依照 [PyTorch 官方安裝選擇器](https://pytorch.org/get-started/locally/) 選相容的 CUDA wheel，以下以主機的 cu126 作示例。

```powershell
git clone https://github.com/anthonyqwo/synth-scoliosis-gait.git
Set-Location synth-scoliosis-gait
git switch -c b/e12-gpu
py -3.10 -m venv .venv-geometry
$py = ".\.venv-geometry\Scripts\python.exe"
& $py -m pip install -r requirements-geometry.txt
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cu126
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
& $py -m research.gpu_pose --device cuda --quick
& $py -m research.gpu_pose --device cuda
Get-Content output/v2/gpu_pose/environment.json
Import-Csv output/v2/gpu_pose/results.csv | Group-Object yaw_deg
```

快速版 3 列，完整版 36 列。三個 seed × 兩種模板 × 兩種雜訊 × 三個已知相機角度，每角度 12 列。每例 10 個初始化並行、600 步 Adam。驗收要求 environment.json 內 device 為 cuda、GPU 名稱存在，保留所有失敗列。這是合成幾何投影，沒有患者資料。與 CPU-01 的最佳化器及損失項不同，不能把分數差當作硬體差異。CPU 除錯可用 `--device cpu`，不能充當 GPU 驗收。

回傳時把 `output/v2/gpu_pose/` 的 results.csv、environment.json 複製到 `reports/b/GPU-01-<短commit>/`，提交 `results(e12): GPU-01 report camera sweep`，在 PR 寫明各角度平均誤差和失敗數。A 接手時路徑改為 reports/a/。不要求上傳任何模型、影像或環境目錄。

## CPU-01

使用 Git、Python 3.10 和一般 CPU 即可，無需 OpenGait submodule、PyTorch、顯卡、CT、X 光、SMPL-X 或 AMASS。直接在 PowerShell 執行。已 clone 者從專案根目錄執行 `git switch main` 和 `git pull --ff-only`，跳過前兩行。

```powershell
git clone https://github.com/anthonyqwo/synth-scoliosis-gait.git
Set-Location synth-scoliosis-gait
git switch -c b/e11-reproduce
py -3.10 -m venv .venv-geometry
$py = ".\.venv-geometry\Scripts\python.exe"
& $py -m pip install -r requirements-geometry.txt
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
& $py -m research.bench_geometry --quick
& $py -m research.bench_geometry
Get-Content output/v2/geometry_bench/environment.json
Import-Csv output/v2/geometry_bench/results.csv | Group-Object model,mismatch,noise_mm
```

macOS／Linux 可用 `python3.10 -m venv .venv-geometry`，其後以 `.venv-geometry/bin/python` 取代 `& $py`。請從儲存庫根目錄執行模組。新開 PowerShell 後要重新設定 $py。

### 驗收與回傳

- 快速版寫到 `output/v2/geometry_quick/`，有 2 列。完整版寫到 `output/v2/geometry_bench/`，有 24 列。重跑會更新同名檔。
- 每個 seed 0、1、2 各比較 4 個條件及 2 個模型，分組後應有 8 組，每組 3 列。coronal 只做冠狀面擬合，spatial 做 10 次初始姿態。兩者在同一條件使用相同幾何真值與觀測。
- mismatch=1 將真值椎體加寬 10%、降低 10%。noise_mm=1 只對可見角點加標準差 1 mm 的高斯雜訊。參考長度假定 400 mm。保留 T4、T8、T12、L3，禁止用其真值擬合或挑解。
- 比較 held_pct（保留角點誤差占脊椎長度的百分比）、center_mm、rotation_deg、axial_deg。failed_starts 是初始化失敗次數，failed 是該條件是否沒有合格解。保留失敗列並分開報告，不用重跑到結果好看。即使投影誤差下降，也要檢查三維誤差是否下降。
- 這是解析矩形模板的已知答案試驗，沒有 CT 密度或臨床真值。第一份 PR 請附上兩個模擬輸出檔和簡短結論，說明哪種條件影響最大。不得把本機整個 output 資料夾加入版控。

```powershell
$dest = "reports/b/e11-" + (git rev-parse --short HEAD)
New-Item -ItemType Directory -Force -Path $dest
Copy-Item output/v2/geometry_bench/results.csv,output/v2/geometry_bench/environment.json -Destination $dest
git add -- $dest
git diff --cached --stat
git diff --cached --check
git commit -m "results(e11): CPU-01 reproduce paired geometry benchmark on host B"
git push -u origin b/e11-reproduce
```

到 GitHub 開 draft PR，base 選 main，請 A 複核。若沒有 push 權限，請由 A 加入協作者。不要傳帳密或私有資料。

## CAM-01

PR 標題用 `feat(e12): CAM-01 compare camera yaw against baseline`。這是開發任務，需一併提交新選項的執行指令及回歸測試。

第一份結果合併後從最新 main 建立 `b/e12-camera`。加入相機偏航 −10°、0°、+10° 的獨立選項。全域相機變換與局部旋轉分開，記錄相機是否已知。保持預設 24 列及其基準不變；新選項另存 72 列，檢查 0° 與原基準一致。把三維誤差、投影誤差及失敗數依角度並列。若尚未有授權 CT，不用等待，先完成幾何測試。

若 B 自有授權 AASCE 標註，將 annotations_train、annotations_test、correction_train.csv 和 correction_test.csv 放入 data/aasce 後執行 `& $py -m research.register`。本機基準為建模 428 份、評估 107 份。檢查 results.json 的 summary，只回傳彙總。不要上傳原始或逐例檔。

## A 的執行順序與交接

1. 依 [新版研究指南](research/README.md) 執行 E10、E11、E16。如需複核 E9，可用 `& $py scripts/verify_real.py E9 --seed 0` 檢查 749 筆預測。不要重送執行中的工作。
2. 先跑完 `& $py -m research.frozen` 再跑 `& $py -m research.signal`，核對配對樣本和分折。凍結特徵曾看過部分同一批訓練人物，列作輔助證據。僅報告彙總。
3. B 負責維持 `full_landmarks.npz` 的 pose_parameters 為 N×17×6，T1 到 L5，前三欄為按脊椎長度正規化的 XYZ，後三欄為 SciPy xyz 弧度，另有 invalid 遮罩。這是本機介面。A 合併後在本機重建，執行 `& $py -m research.transfer`，不經 Git 搬動個案資料。
4. A 與 B 共同看 E16 來源差異、角度訊號和幾何誤差，再決定是否擴大生成。未確認前不排新版整批 GPU 訓練。

## V3 真實空間實驗

背景與判定條件見 [V3 計畫](RESEARCH_PLAN_V3.md)。A 主機的 GPU 與額度已用完，E18、E19 和 HYB-02 的訓練由 B 優先認領。每個任務一個種子，先在[任務表](TASKS.md)認領並合併後再跑。

### E18 與 E19

需要 Python 3.10、單張 NVIDIA GPU、完整環境，以及已解壓的 Scoliosis1K 剪影。不需要 SMPL-X、AMASS、AASCE 或姿態檔，也不產生新資料。協定與 E2 相同：官方 118、每批 8×4、30 幀、20,000 步。T4 上一個種子約 4 小時。

```powershell
git switch main
git pull --ff-only
git switch -c b/e18-00
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest -q test_pipeline
& $py pipeline.py prepare E18 E19 --batch 8 4 --cache
& $py pipeline.py run E18 --seeds 0
& $py scripts/verify_real.py E18 --seed 0
```

E19 把 `E18` 換成 `E19`，其他種子改 `--seeds`。prepare 只需做一次，重做前先確認沒有訓練正在使用 `output/prepared/`。中斷後重下同一行 run 會從最新 checkpoint 接續，並在報告註明恢復步數。若啟用 `GAIT_RECOMPUTE`，在環境檔註明。

驗收：

- `test_pipeline` 全數通過。
- `output/prepared/E18.yaml` 的 model 為 ScoNetMix、sampler 為 RepeatSampler，切分與 `output/prepared/E2.json` 相同。
- 跑滿 20,000 步，`verify_real.py` 通過（749 筆，陰性 204、中性 126、陽性 419）。
- 回報準確率、Macro F1、三類召回率，以及與同種子 E2 的差值。

回傳：把結果目錄 `output/Scoliosis1K/ScoNetMix/<名稱>_seed<N>/eval_20000/metrics.json` 和環境檔複製到 `reports/b/E18-00-<短commit>/`，格式比照 `reports/b/E2-01-3b3f8a3/`。不要提交 predictions.csv、checkpoint、log 或任何剪影。提交訊息如 `results(e18): E18-00 report seed 0 metrics`。

### HYB-02

需要 B 本機已有 E9 與 E12 的完整準備結果（AASCE、SMPL-X、CMU 動作、Scoliosis1K 剪影與姿態）。HYB02-P 先依[研究指南](research/README.md)的 SYN-01 與 HYB-01 兩節重建前置資料，再執行：

```powershell
& $py -m unittest -q research.test_v23 research.test_hybrid
& $py -m research.hyb02_prepare
Get-Content output/v2/HYB02/prepare_summary.json
& $py pipeline.py run HYB02 --seeds 0
```

驗收：

- prepare_summary.json 的 n 為 537。
- `output/prepared/HYB02.yaml` 除 dataset_root 與 save_name 外與 E9.yaml 相同。
- 跑滿 20,000 步，metrics.json 的 n 為 749，混淆矩陣各列總和為 204、126、419。

只回傳 metrics.json、prepare_summary.json 與環境檔到 `reports/b/HYB02-<編號>-<短commit>/`。若 B 無法重建前置資料，在任務表標 BLOCKED 並寫明缺哪一步，不要改用其他資料代替。A 主機已有一份準備好的 HYB-02 資料，可由兩人私下以授權允許的方式搬移，不經 Git。
