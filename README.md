# synth-scoliosis-gait 搬機與實驗指南

AIMI 期末專案。從 AASCE 脊椎曲線、SMPL-X 人體和 AMASS 走路動作生成剪影，測試加入訓練集後，ScoNet-MT 的 macro F1 與中性 recall 是否提高。研究用途，合成標籤只表示指定的幾何角度範圍。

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

單卡預設第 0 張，可在啟動前指定 $env:CUDA_VISIBLE_DEVICES="1"。若通訊埠衝突可設定 $env:MASTER_PORT="29531"。若顯存不足，可在 configs/sconet/e1_real_118.yaml 將訓練 batch_size 從 [8,8] 降到 [4,4]，所有組套用相同設定並記錄差異。評估 batch_size 固定為 1。

## 3. 合成資料

- 複製 data/aasce/ 下的 annotations_train、annotations_test 與 correction_*.csv。使用兩個目錄的可用標註作為曲線來源。
- 準備 data/smplx/SMPLX_NEUTRAL.npz，55 關節 SMPL-X。
- 在 data/amass/ 下只放已選好的直線行走 NPZ，可含子目錄。每檔需含 poses [T,至少66]、trans [T,3]、mocap_framerate 或 mocap_frame_rate，公尺、Z 軸朝上。預設每個視角取 45 幀、30 fps，使用前 22 個身體關節。程式排除原地與明顯折返片段，無法自動辨認活動種類。若某檔沒有可用片段，移出目錄後再檢查。

```powershell
& $py pipeline.py check E4
& $py pipeline.py preview
& $py pipeline.py prepare E4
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
| FT | 選做，使用同 seed 的 E6 最終權重，重設優化器與排程，以真實資料微調 |
| VAL | 只從 118 訓練部分依人分組留約 1/7，掃描 1:1:4、1:1:2、1:1:1 |

E5 各比例的官方測試名單不同，請比較同一切分內的成對增益。E7_negative 保留原有真實陰性，再加 89 筆合成陰性，會改變總數和比例。此版本用 E4 對齊提案表內的總數，另用這組評估加入陰性的影響。E7_front 每段僅 45 幀。E8 是依提案實作的輔助分支，未重現完整 TG-MILNet。

若要選比例，先提供 data/subjects.csv，欄名 id,subject，保留前導零，每個訓練 ID 一列，同一人共用匿名 subject。無對照表時不執行 VAL，可沿用事先指定的 E4。VAL 結果供選擇，程式不會自動改寫 E4。若依驗證結果另做實驗，請在 YAML 新增獨立名稱並指定 ratio，最後才使用官方測試集。

```powershell
& $py pipeline.py prepare VAL
& $py pipeline.py run VAL --seeds 0 1 2
& $py pipeline.py report
```

完整批次可依算力拆開。all 包含 E1–E8，排除 VAL、FT。下列每個 run 都是實際訓練，組數多，請按需要選用。

```powershell
& $py pipeline.py prepare all
& $py pipeline.py run E5_112_real E5_112_mix E5_114_real E5_114_mix --seeds 0
& $py pipeline.py run E5_1116_real E5_1116_mix E6 E7 E8 --seeds 0 1 2
& $py pipeline.py prepare FT
& $py pipeline.py run FT --seeds 0
& $py pipeline.py features --seeds 0
& $py pipeline.py report
```

## 5. 輸出與限制

- output/Scoliosis1K/模型/實驗_seedN/ 下有 checkpoints、logs、summary、eval_20000/metrics.json 和 predictions.csv。混淆矩陣列是真值，欄是預測，順序為 negative、neutral、positive。敏感度與特異度定義為 positive 對其餘兩類，與其他論文比較前需核對定義。
- output/runs.csv、summary.csv 提供逐次結果、平均與樣本標準差。單一 seed 的標準差留白。output/e5.png 顯示已完成的比例組。features 需先完成 E1 訓練和 E4 準備，用 E1 模型抽取 E4 訓練資料的特徵並輸出 features/tsne.png，完全不使用官方測試樣本。
- 人體使用隨機 SMPL-X 形狀參數，未校準青少年體型。以骨盆和頸部近似 L5、T1，依高度移動軀幹並施加有限傾斜。mesh_angle 依靜息網格位移回推冠狀中心線，扭轉組先排除旋轉項。肩高差與腰部中心偏移為幾何代理量，沒有臨床配對驗證。正背視角為同段動作的透視投影串接，距離 1.4–4.2 m，未模擬連續轉身。
- scripts/package.py 可重新建立 output/synth-scoliosis-gait-portable.zip。只封裝程式、說明與官方切分，請勿將 data 或 output 結果公開。
