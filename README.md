# X 光引導的三維脊椎配準與合成步態驗證

**最新計畫（2026-12-19）**　E9 已完成 20,000 步與 749 筆驗證，其餘舊版訓練繼續暫緩。新版先驗證兩件事：能否從投影估出合理的三維姿態，以及模型能否從步態辨識彎曲程度。首輪 GPU 與 CPU 驗證已合併。[SYN-01](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/19) 已生成 537 段，另完成 267 段真實步態變形。E9 seed 1 已驗證（Macro F1 72.08%，seed 0 與 1 平均 69.07%）。E12 seed 0 已用[低顯存模式](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/31) 開始訓練。最新認領與審查狀態見[任務表](TASKS.md)。

[V3 計畫：留在真實資料空間](RESEARCH_PLAN_V3.md) · [完整研究計畫](RESEARCH_PLAN_3D.md) · [新舊方法比較、數據與重現指令](research/README.md) · [任務表](TASKS.md) · [雙機操作手冊](TEAM.md) · [提交規範](CONTRIBUTING.md)

[Agent 交接指南](HANDOFF.md) 包含本機工作樹、程序核對、接續指令與待整合 PR。交接前先讀取最新任務表。

## 最新驗證結果

[配對品質圖、來源與類別比較表](https://github.com/anthonyqwo/synth-scoliosis-gait/tree/27a51f7/reports/a/SRC-02) 取自訓練資料。E12 凍結 E1 來源辨識仍達 100%，指定彎曲三類的平衡準確率為 34.47%。真實步態搭配三維姿態的 HYB-01 分別為 68.70% 與 30.71%。兩大組的動作者與樣本不同。優先調查來源差異，維持固定規模驗證，不擴充合成量。

## 為什麼改方法

AIMI 期末專案想知道加入合成步態後，ScoNet-MT 在真實測試集的 Macro F1 和中性類召回率能否提升。第一版把 68 個角點平均成 17 個中心點，再依曲線改變人體外形。seed 0 的 E2 重複採樣得到 81.24% Macro F1，E4 加入合成資料後降到 14.44%，749 筆中有 748 筆被判成陰性。模型可能靠辨識資料來源來分類。E9 因此分開抽樣類別與來源，作為新版對照。

**E9 結果（seed 0）**　準確率 74.37%，Macro F1 66.07%，中性召回率 28.57%，陽性召回率 75.89%。來源平衡後的 Macro F1 高於 E4，仍低於 E2 的 81.24%。目前沒有證據支持擴大舊版合成訓練。

新版保留每節椎骨的四個角點，逐節調整三維模板的平移與旋轉，再投影回正面，檢查未參與擬合的角點。取得合適的 CT 模板與原始 X 光後，才進一步比對整張影像。單張投影可能對應多組三維姿態，所以會用已知答案的模擬分開評估投影誤差和三維誤差。最後把候選姿態轉移到人體，生成步態並與 E2、E3、E9 比較。

## E10–E17 進度

| 實驗 | 要驗證的問題 | 目前進度 |
|---|---|---|
| E10 真實剪影變形 | 保留真實外觀後，彎曲訊號是否可辨識？ | 已建立 267 組配對。凍結 E1 特徵的三類平衡準確率為 29.21%，未超過 33.33% 機率基準 |
| E11 冠狀面配準 | 角點能否改善中心線估計？ | 已有角點原型，隊友已提交 24 組基準。尚未完成全影像配準 |
| E12 三維姿態 | 相機偏航、深度與軸向旋轉如何影響誤差？ | 已有 CPU 基準與批次配準程式。Tesla T4 完成 36 組，CPU 偏航測試 72 組，0° 與原基準一致 |
| E13 胸廓與肩帶 | 骨架變化如何傳到體表？ | 已試做體表轉移，胸廓與肩帶連動待開發 |
| E14 成像與分割 | 視角、邊緣和轉身造成多少差異？ | 待固定 E13 幾何後逐項校準 |
| E15 預訓練與微調 | 相同更新次數下，合成預訓練有幫助嗎？ | 暫未排程，先檢查來源與彎曲訊號 |
| E16 來源辨識 | 模型能否分辨真實與合成資料？ | 凍結 E1 特徵的來源平衡準確率從 E9 的 100% 降至 E10 灰階匹配變形的 68.33%。後續各版需重測 |
| E17 曲線對照 | 配平條件下，真實 X 光配準曲線優於隨機曲線嗎？ | 待完成影像配準及配對設計 |

E16 衡量資料來源，E10 的三類測試衡量指定彎曲程度。來源較難辨識，仍不足以證明真實篩檢分類改善。合成標籤只代表指定的幾何角度範圍，後續測試比較屬探索性研究。

## 兩台電腦怎麼分工

以下是首輪安排，時間為台北時間。**開跑前先看 [main 的任務表](https://github.com/anthonyqwo/synth-scoliosis-gait/blob/main/TASKS.md)**，將帳號、狀態和時間寫入並合併後再跑。隊友的三項工作都可使用純模擬資料。

| 優先執行人 | 工作 | 認領截止 | 完成期限 |
|---|---|---|---|
| A 主機 GPU | E9-00 跑滿 20,000 步並核對 749 筆預測 | 已完成 | 12/19 09:00 |
| B 隊友 GPU | [GPU-01](TEAM.md#gpu-01) 跑 3 個偏航角、36 組條件 | 12/19 10:00 | 12/19 20:00 |
| B 隊友 CPU | [CPU-01](TEAM.md#cpu-01) 重現 24 組基準，可與 GPU 並行 | 12/19 10:00 | 12/19 18:00 |
| B 隊友 CPU | [CAM-01](TEAM.md#cam-01) 擴充為 72 組並驗證 0° 與基準一致 | 12/19 18:00 | 12/20 20:00 |

未認領或明確釋出的任務由 A 登記接手。執行中的任務若逾期，先確認程序是否已停。A 負責來源分析、主機代跑與結果整合。新增 GPU 實驗時，先在任務表列出資料需求、指令、驗收條件及兩個期限，讓 B 優先認領可獨立執行的工作。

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
