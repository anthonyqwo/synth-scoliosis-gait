# X 光引導的三維脊椎配準、生物力學體表連動與合成步態在青少年側彎篩檢之實證驗證

**研究總結（2026-12-23）**　本研究用真實 X 光的脊椎曲線合成步態資料，檢驗能否改善側彎篩檢。詳細內容見[**期末研究總報告**](reports/final/FINAL_REPORT.md)與[**期末簡報**](reports/final/slides/ScoliosisGait_slides.pdf)（英文，22 頁）。

- **完全合成的人體沒有幫助。** 直接混入時模型只學會分辨真假，平衡來源抽樣後仍低於只重複抽樣真實資料的 `E2`。
- **`HYB-02`（真實步態加上脊椎形變）的優勢取決於評估方式。** 整段影片一次池化時，比 `E2` 高 5.95 個百分點（95% CI +5.23 到 +6.66）。改用 30 幀分段平均後是 +1.91（−6.99 到 +10.82），無法確認優勢。
- **目前不能把提升歸功於脊椎形變。** 對零形變對照的差值，由整段池化的 +3.23 變成分段平均的 −1.03。
- 官方測試集曾被多次查看，所有下游結果都屬探索性。姿態模型的 seed 0 與 `EVAL-04` 尚未完成。

[期末研究總報告](reports/final/FINAL_REPORT.md) · [簡報 PDF](reports/final/slides/ScoliosisGait_slides.pdf) · [簡報大綱](reports/final/slides/OUTLINE.md) · [V3 計畫](RESEARCH_PLAN_V3.md) · [V2 完整計畫](RESEARCH_PLAN_3D.md) · [研究細節與重現指令](research/README.md) · [共用任務表](TASKS.md) · [雙機操作手冊](TEAM.md) · [提交規範](CONTRIBUTING.md)

## 主要結果（官方 Scoliosis1K 118、749 筆測試、8×4、30 幀訓練、20,000 步）

下表全部是**整段影片一次池化**的分數。30 幀分段平均的結果見[報告 6.3 節](reports/final/FINAL_REPORT.md)與 [`reports/a/REP-02/`](reports/a/REP-02/)。p 值只描述三個種子的差值，沒有校正多重比較。

| 模型 | 範式 | 種子數 | 準確率 (%) | Macro F1 (%) | 中性召回 (%) | 陽性召回 (%) | vs `E2` 成對 Macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| `E4` / `E7_neg` | V1 直接混訓（來源捷徑崩潰） | 1 | 27.37 / 28.70 | 14.44 / 16.14 | 0.00 / 0.00 | 0.24 / 2.63 | −66.80 / −65.10 pp |
| `E1` | 真實 1:1:8 原始基準 | 3 | 74.77 ± 4.81 | 64.80 ± 3.72 | 24.07 ± 1.83 | 77.88 ± 8.39 | −17.43 ± 4.88 pp |
| `E9` | V1 2D SMPL-X 來源平衡 | 3 | 75.75 ± 2.16 | 68.42 ± 3.21 | 33.07 ± 5.85 | 76.93 ± 2.22 | −13.81 ± 2.12 pp |
| `E12` | V2 3D SMPL-X 來源平衡 | 3 | 75.61 ± 4.47 | 67.95 ± 4.84 | 32.01 ± 7.71 | 77.09 ± 6.88 | −14.27 ± 3.88 pp |
| `E14` | V2.3 E13 + 純訓練集校準 SMPL-X | 1 | 77.44 | 70.85 | 37.30 | 78.76 | −10.39 pp（較 E12 s0 +8.35 pp） |
| `E18` / `E19` | V3 同類真實特徵 `max` / `lerp` | 1 / 3 | 81.17 / 84.69 | 76.30 / 80.04 ± 1.99 | 49.21 / 55.03 | 82.34 / 87.27 | −4.94 / −2.19 ± 0.98 pp |
| `E3` | 真實類別加權損失 | 3 | 86.07 ± 2.70 | 80.68 ± 2.61 | 52.91 ± 2.00 | 90.45 ± 4.77 | −1.54 ± 2.72 pp |
| `E15` | 合成預訓練 10k + 真實微調 10k | 3 | 86.20 ± 1.87 | 80.92 ± 4.34 | 56.35 ± 14.57 | 90.45 ± 2.07 | −1.30 ± 3.56 pp |
| `E2` | 真實重複採樣 1:1:2 | 3 | 86.34 ± 1.15 | 82.23 ± 1.15 | 59.79 ± 1.21 | 88.31 ± 1.80 | 0.00 pp（強基準） |
| `HYB02_ZERO` | 零形變對照（同 537 配對、0 px） | **3（跨三卡）** | 88.78 ± 1.16 | 84.94 ± 1.08 | 63.76 ± 1.65 | 91.49 ± 1.76 | `+2.72 ± 0.94 pp`（`p=0.037`） |
| `HYB02_SINE` | 正弦曲線對照（目標角度相同，位移略小） | **3** | 89.54 ± 0.74 | 85.98 ± 0.59 | 67.46 ± 0.79 | 92.28 ± 1.46 | `+3.75 ± 0.85 pp`（`p=0.017`） |
| **`HYB-02`** | **真實步態 + E13 生物力學 3D 場（AASCE）** | **3（跨三卡）** | **91.28 ± 0.67** | **88.17 ± 1.32** | **73.55 ± 6.75** | **93.95 ± 0.69** | **`+5.95 ± 0.28 pp`（`t=36.13, p=0.00077`）** |

- **三種子配對比較（Macro F1 差值，百分點，95% 成對 t 區間）**：

  | 比較 | 整段池化 | 30 幀分段平均 |
  |---|---:|---:|
  | `HYB-02` − `E2` | +5.95（+5.23, +6.66） | +1.91（−6.99, +10.82） |
  | `HYB-02` − `HYB02_ZERO` | +3.23（+1.19, +5.27） | −1.03（−3.33, +1.27） |
  | `HYB-02` − `HYB02_SINE` | +2.19（−0.56, +4.94） | +0.99（−1.46, +3.44） |

  真實曲線是否優於正弦曲線，兩種評估都無法確認。`HYB-02` 的位移另外乘上固定倍率 1.65，沒有臨床依據（報告 4.3 節）。
- **CT 模擬與體表連動**（幾何品質，不代表篩檢變好）：`CT-05`（VerSe 5 模板、450 組無洩漏配對）中，HU 密度 DRR 的跨模板 3D 旋轉誤差比二值遮罩低 56.2%（**10.04° vs 22.94°**）；`E13` 將陽性滿增益保留率由 46.9% 提升至 **74.1%**（零殘留翻面）；`E17` 顯示真實 AASCE 曲線的頂點變異是正弦曲線的 4 倍；`MEM-01` 將 ResNet9 峰值顯存減半（−50.3%，110 張量逐值一致）。

## E10–E19 研究進度總覽

| 實驗 | 核心研究問題 | 最終狀態與關鍵數據 |
|---|---|---|
| `E10` / `HYB-01` / **`HYB-02`** | 保留真實外觀後，三維形變訊號能否轉化為下游增益？ | **DONE**：`HYB-02` E16 輪廓降至 59.8%、凍結 E1 角度探測 52.4%，三種子 Macro F1 為 **88.17% ± 1.32%**（整段池化，較 `E2` +5.95 pp；分段平均 +1.91 pp，優勢無法確認） |
| `E11` / `E12` / `CT-02..05` | 17 節三維姿態與 VerSe CT 密度投影配準精度 | **DONE**：`SKEL-01`（8.37°）、`GEO-01`（5/8 模板）、`CT-05`（DRR 10.04° vs 遮罩 22.94°）；純 SMPL-X `E12` 三種子 67.95% |
| `E13` 胸廓與肩帶 | 生物力學連動能否消除腋窩翻面並強化臨床體表特徵？ | **DONE**：537 組配對，陽性滿增益保留 **46.9% → 74.1%**、肩高差 14.9→27.9 mm、肋隆起 12.6→15.1 mm，零翻面 |
| `E14` 成像與統計校準 | 純訓練集校準能否消除 GAP-01 差距並改善純 3D 下游？ | **DONE**：`height` 降至 48.4%，`E14-00` Macro F1 **70.85%**（較 `E12` s0 +8.35 pp），但純 SMPL-X 綜合來源仍 100% |
| `E15` 預訓練＋微調 | 等步數下合成預訓練能否超越真實重複採樣？ | **DONE**：3 種子 **80.92% ± 4.34%**（與 `E2` 持平，中性召回變異較大） |
| `E16` / `GAP-01` / `POSE-01` | 來源差距、姿態訊號與零樣本遷移診斷 | **DONE**：純 SMPL-X 100%、`HYB-02` 59.8%；`POSE-01` 全特徵 59.5%；全 7 法零樣本 E1 均 33.3–33.7% |
| `E17` / `E17-CT` / `HYB02-SINE` | 配平條件下真實 X 光曲線 vs 理想正弦曲線 | **DONE**：幾何 4× 頂點變異、`E17-CT` 跨模板誤差相同（10.13° vs 10.03°）、下游 `HYB-02` − `HYB02_SINE` 三種子平均 +2.19 pp（整段）與 +0.99 pp（分段），區間都包含 0 |
| `E5` / `E8` | 類別比例曲線與加上中性分支的較強基準 | **未執行**：資料與設定已備妥；2026-12-18 暫緩舊版訓練，先改善合成方法 |
| `E18` / `E19` | 真實空間同類特徵混合（`max` / `lerp`）能否勝過 `E2`？ | **DONE**：`E18` s0 76.30% 停止、`E19` 3 種子 **80.04% ± 1.99%**（全低於 `E2`） |

> 所有官方 118 測試結果均屬探索性研究（因測試集曾用於發現 V1 來源捷徑與設定 V3 補種子門檻），且嚴格遵守零個資外洩規範（見 [CONTRIBUTING.md](CONTRIBUTING.md)）。完整匿名數據見 [`reports/a/REP-01/`](reports/a/REP-01/)，所有任務紀錄見 [TASKS.md](TASKS.md)。

<details>
<summary>舊版 E1–E9 搬機、訓練與重現指令（目前暫緩新排程）</summary>

## 1. 新電腦安裝

解壓縮後進入含 pipeline.py 的短路徑，例如 C:\gait。搬機 ZIP 已包含 [OpenGait](https://github.com/ShiqiYu/OpenGait) 4aa6d1eda876e6577aaa78bcd3d797ca8fba0fc3 所需原始碼與切分檔。若以 Git clone 取得，另外執行 `git submodule update --init`。不用搬舊 .venv。

Windows PowerShell，Python 3.10，單張 NVIDIA GPU。以下使用原環境的 CUDA 12.6 套件來源，請按新機顯卡和驅動選擇相容的 torch、torchvision 組合。原環境版本 2.14.1+cu126、0.29.1+cu126。Linux 可改用 python3.10 建環境，並用 .venv/bin/python 取代 $py。

```powershell
py -3.10 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install -r requirements.txt -c constraints.txt
& $py -m unittest -v test_pipeline
```

constraints.txt 記錄開發環境的直接依賴，若來源缺少該版本可先移除 -c constraints.txt 再跑測試。每次新開 PowerShell 需重新設定 $py。CPU 測試用暫存假資料，輸出的成績沒有研究意義。下一行才會用 GPU 跑 20 步假資料訓練與測試，請在新機執行。

```powershell
& $py pipeline.py smoke
```

## 2. 真實資料與基準

授權檔案請依使用條款自行在新機準備。ZIP 不含資料、密碼、模型、訓練結果或 Python 環境。只載入可信來源的 PKL、NPZ 和 checkpoint。

- 將 data/downloads/Scoliosis1K-sil-pkl.zip 用核准密碼解壓到 data/，接受 Scoliosis1K-sil-pkl-v2 或 Scoliosis1K-sil-pkl，若兩者皆有優先使用後者。結構為 ID/類別/000_180/000_180.pkl。pose ZIP 不需使用。
- 每個 PKL 預期為 [T,64,64] 或 [T,64,44]，0–255。OpenGait 將 64 寬裁為 44。check 檢查切分、路徑及一筆訓練樣本。可再用 scripts/check_dataset.py 加上解壓目錄路徑做抽樣檢查。

```powershell
& $py pipeline.py check E1
& $py pipeline.py prepare E1 E2 E3
& $py pipeline.py run E1 --seeds 0
& $py pipeline.py report
```

先確認 E1 是否落在計畫的 79–85% 範圍，再安排其他組。預設 train 後 test，可加 --phase train 或 --phase test。run 僅使用已 prepare 的組別，每 2,000 步存檔，總共 20,000 步。重下同一命令會從最新 checkpoint 回復並跳過已有結果。中途恢復不保證重現同一亂數序列。若 checkpoint 寫入時中斷，先移走損壞檔再續跑。若要重新訓練或更換資料，先封存舊 output。更動設定或切分後必須重新 prepare，執行器會檢查設定與切分摘要。不要在訓練時重建共用資料。

單卡預設第 0 張，可在啟動前指定 $env:CUDA_VISIBLE_DEVICES="1"。Windows 單卡直接採用 rank 0、world size 1，略過跨程序通訊。Linux 若通訊埠衝突可設定 $env:MASTER_PORT="29531"。評估 batch_size 固定為 1。

### RTX 4060 Ti 8 GB 實驗設定

在目前的 Windows 主機上，8×8 批次超出 5.2 GiB 測試配額，8×4 測得 PyTorch 已配置顯存峰值 4,481 MiB。2026-12-18 的 E1 改為每批 8 個 ID，每個 ID 抽 4 組各 30 幀。保留原學習率與步數，每步看到的片段總數減半。快取會將目前切分的 PKL 放進系統記憶體。正式比較請在每組 prepare 指令後都加上相同的 --batch 8 4 --cache，包含合成組。省略這些選項會沿用原始 YAML 的預設，請勿覆寫正在使用的設定。

```powershell
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
$env:OPENBLAS_NUM_THREADS="1"
& $py pipeline.py prepare E1 E2 E3 --batch 8 4 --cache
& $py pipeline.py run E1 --seeds 0
```

## 3. 合成資料

- 複製 data/aasce/ 下的 annotations_train、annotations_test 與 correction_*.csv。使用兩個目錄的可用標註作為曲線來源。
- 準備 data/smplx/SMPLX_NEUTRAL.npz，55 關節 SMPL-X。
- 在 data/amass/ 下只放已選好的直線行走 NPZ，可含子目錄。每檔需含 poses [T,至少66]、trans [T,3]、mocap_framerate 或 mocap_frame_rate，公尺、Z 軸朝上。預設每個視角取 45 幀、30 fps，使用前 22 個身體關節。程式排除原地與明顯折返片段，無法自動辨認活動種類。若某檔沒有可用片段，移出目錄後再檢查。

使用官方壓縮包時，可透過下列指令只抽取需要的檔案。CMU 走路片段候選清單依據 [USC-SIPI-425 附錄第 111 頁](https://sipi.usc.edu/reports/pdfs/Originals/USC-SIPI-425.pdf#page=111)。本次下載包符合名單與直線條件的有 40 段，共 5 位動作者。

```powershell
& $py scripts/import_assets.py smplx data/downloads/models_smplx_v1_1.zip
& $py scripts/import_assets.py cmu data/downloads/CMU.tar.bz2
```

2026-12-18 的 E4 採用正背各 45 幀。渲染後在輪廓加隨機擾動，再做高斯平滑與灰階重映射。以 118 訓練集抽樣與三段合成預覽校準。平均輪廓像素數從約 444 降至 380，真實抽樣約 379。此項是外觀檢查，沒有參與測試集評分。E7_clean 只移除隨機擾動，保留平滑和重映射。

```powershell
& $py pipeline.py check E4
& $py pipeline.py preview
& $py pipeline.py prepare E4 --batch 8 4 --cache
& $py scripts/verify_real.py E4 --data-only
& $py pipeline.py run E1 E2 E3 E4 --seeds 0 1 2
& $py pipeline.py report
```

先看 output/prepared/preview.png。由上而下為陰性、中性、陽性，每兩列依序是真實與合成。preview.json 記錄幾何與來源。prepare 以 CPU 逐筆生成並快取，重跑會接續。同一變體的小比例與大比例共用樣本。資料、每筆參數 JSON 和比較圖在 output/prepared/ 下，請以授權資料管理。正式合成不會自動退回玩具人體。

## 4. 實驗選單

定義在 configs/experiments.yaml。E1–E4、E6–E8 沿用官方 118，744 筆訓練、749 筆測試。以序列為單位，不能推論不同 ID 必定是不同人。各實驗的測試清單不加合成樣本。

| 名稱 | 定義 |
| --- | --- |
| E1 | 真實 74 陽性、74 中性、596 陰性 |
| E2 | 虛擬重複取樣至 298、298、596，批內 PID 互異以維持 triplet loss 語義 |
| E3 | 原訓練集，依各類頻率倒數加權交叉熵，保留標籤平滑 |
| E4 | 各補 224 筆陽性和中性，與 E2 總數對齊 |
| E5 | 官方 112、114、118、1116 各配對 real/mix，118 重用 E1/E4。112 補至 1:1:1，其餘補至約 1:1:2，依各切分實際陰性筆數計算 |
| E6 | 純合成 298、298、596，仍測真實序列 |
| E7 | sine 理想曲線、clean 無雜訊、front 單正面、twist 軸向扭轉、negative 額外 15% 陰性、threshold 陽性下限 20°。各自相對 E4 改一項 |
| E8 | real/mix 各加中性對其他的輔助分支，BCE 權重 0.5，推論沿用三類輸出 |
| E9 | 探索組，沿用 E7_negative 的資料，按 E2 的類別比例抽樣，每批 8 個 ID 中獨立隨機指定一個合成名額 |
| FT | 選做，使用同 seed 的 E6 最終權重，重設優化器與排程，以真實資料微調 |
| VAL | 只從 118 訓練部分依人分組留約 1/7，掃描 1:1:4、1:1:2、1:1:1 |

E5 各比例的官方測試名單不同，請比較同一切分內的成對增益。E7_negative 保留原有真實陰性，再加 89 筆合成陰性，會改變總數和比例。此版本用 E4 對齊提案表內的總數，另用這組評估加入陰性的影響。E7_front 每段僅 45 幀。E8 是依提案實作的輔助分支，未重現完整 TG-MILNet。

若要選比例，先提供 data/subjects.csv，欄名 id,subject，保留前導零，每個訓練 ID 一列，同一人共用匿名 subject。無對照表時不執行 VAL，可沿用事先指定的 E4。VAL 結果供選擇，程式不會自動改寫 E4。若依驗證結果另做實驗，請在 YAML 新增獨立名稱並指定 ratio，最後才使用官方測試集。

```powershell
& $py pipeline.py prepare VAL
& $py pipeline.py run VAL --seeds 0 1 2
& $py pipeline.py report
```

完整批次可依算力拆開。all 包含 E1–E8，排除 VAL、FT 與事後新增的 E9。下列每個 run 都是實際訓練，組數多，請按需要選用。

```powershell
& $py pipeline.py prepare all --batch 8 4 --cache
& $py pipeline.py run E5_112_real E5_112_mix E5_114_real E5_114_mix --seeds 0
& $py pipeline.py run E5_1116_real E5_1116_mix E6 E7 E8 --seeds 0 1 2
& $py pipeline.py prepare FT
& $py pipeline.py run FT --seeds 0
& $py pipeline.py features --seeds 0
& $py pipeline.py report
```

E4 出現偏向陰性的現象後，另做以下診斷與探索。診斷僅讀取訓練序列，輸出至模型目錄下獨立的 train_diagnostic 子目錄。E9 同時調整來源分配與類別抽樣，無法單獨歸因於其中一項。

```powershell
& $py scripts/run_opengait.py --cfgs output/prepared/E4.yaml --phase test --seed 0 --train-diagnostic full
& $py scripts/run_opengait.py --cfgs output/prepared/E4.yaml --phase test --seed 0 --train-diagnostic sample30
& $py pipeline.py prepare E7_negative E9 --batch 8 4 --cache
& $py pipeline.py run E7_negative E9 --seeds 0
& $py scripts/verify_real.py E7_negative
& $py scripts/verify_real.py E9
```

## 5. 輸出與限制

可用 `& $py scripts/verify_real.py E1 --seed 0` 重新比對 118 切分與預測結果。支援 E1 至 E4、E7_negative 和 E9，E1 檢查 79–85% 重現門檻。合成組另比對 1,493 份真實 PKL，檢查合成序列形狀、唯一性、角度與數量，預期為 224 筆中性和 224 筆陽性，E7_negative、E9 再加 89 筆陰性。這些檢查適用於本次固定設定。

- output/Scoliosis1K/模型/實驗_seedN/ 下有 checkpoints、logs、summary、eval_20000/metrics.json 和 predictions.csv。混淆矩陣列是真值，欄是預測，順序為 negative、neutral、positive。敏感度與特異度定義為 positive 對其餘兩類，與其他論文比較前需核對定義。
- output/runs.csv、summary.csv 提供逐次結果、平均與樣本標準差。單一 seed 的標準差留白。output/e5.png 顯示已完成的比例組。features 需先完成 E1 訓練和 E4 準備，用 E1 模型抽取 E4 訓練資料的特徵並輸出 features/tsne.png，完全不使用官方測試樣本。
- 人體使用隨機 SMPL-X 形狀參數，未校準青少年體型。以骨盆和頸部近似 L5、T1，依高度移動軀幹並施加有限傾斜。mesh_angle 依靜息網格位移回推冠狀中心線，扭轉組先排除旋轉項。肩高差與腰部中心偏移為幾何代理量，沒有臨床配對驗證。正背視角為同段動作的透視投影串接，距離 1.4–4.2 m，未模擬連續轉身。
- scripts/package.py 可重新建立 output/synth-scoliosis-gait-portable.zip。只封裝程式、說明與官方切分，請勿將 data 或 output 結果公開。

</details>
