# 接手指南｜2026-12-19 01:18 台北時間

新 agent 接替主機 A。目標是完成新版三維步態、三種子訓練與驗證、基準比較、圖表和期末報告素材。每輪依結果規劃下一輪並更新 GitHub。以下是交接時的快照，啟動任何實驗前先查最新 [任務表](TASKS.md)、程序和產物。請勿重跑已執行或另一人認領的工作。

## 第一步，保護現有訓練

在原主機專案根目錄執行 PowerShell。以下指令只查狀態。

```powershell
git fetch origin main
git worktree list
git status -sb
git show origin/main:TASKS.md
Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match 'run_opengait|pipeline.py|e12-00|verify_real' } |
  Select-Object ProcessId,ParentProcessId,CreationDate,CommandLine | Format-List
Get-Content output/e12-00.log,output/e12-00.err -Tail 5
Get-Content output/Scoliosis1K/ScoNet/E12_spatial_seed0/logs/*.txt -Tail 2
nvidia-smi
```

- 01:13 已啟動 E12-00，01:18 確認第 400/20,000 步。外層 PID 19520，訓練 PID 43356。PID 可能消失或重用，需核對命令列。原本機 output/e12-00.py 是背景程序，會依序執行訓練、評估、verify_real 和 pipeline report，**只處理 seed 0**。不要再執行此腳本。訓練子程序結束後先等評估與外層程序退出。
- 每 100 步寫日誌、每 2,000 步存權重。E9 曾因顯存壓力約 40 分鐘才更新，後來正常完成。單次逾時不能判定停止。查程序、最近權重、日誌及 GPU。確認終止且缺結果，先排查錯誤，再用原設定與同一 seed 的 pipeline run 恢復。只有評估缺失時用 --phase test。記錄中斷步數，恢復不保證抽樣狀態相同。
- 若另一台機器接手，以上 PID、工作樹、output、私有資料和環境不會由 Git 搬過去。必須先核實原機狀態，沒有授權資料時勿宣稱可直接復現。協調人先確認只有一個 agent 負責 A 的排程。

## 版本與協作

原機根目錄目前為 codex/rep-01，交接時 HEAD 8ac85aa。這是完整可執行版本。main 在第二個工作樹 output/coordination。主程式目錄不要直接切到 main 或清除 output。若任務表與本地不同，以 origin/main 為準。先讀 [研究計畫](RESEARCH_PLAN_3D.md)、[分工](TEAM.md)、[提交規範](CONTRIBUTING.md) 及最新版程式分支的 research/README.md。

- 主機分支的草稿 PR 依序為 #19 三維生成 → #23 混合變形與結果 → #24 來源分析 → #31 低顯存 → #37 下游報告。尚未全部合入 main。合併前確認審查及基底，避免 squash 後後續 PR 混入前一份差異。跨機使用 git fetch origin 後從 origin/codex/rep-01 建立工作分支，另同步 OpenGait submodule。
- B 的 #12、#15、#18、#21、#26、#29、#33 仍待整合。#26 擴充 #18，#33 擴充 #29。多個 PR 修改 research/test_v2.py，需保留各自測試。#15 與 #18 已重寫移除逐案資訊，僅用最新遠端版本。CT-05 是共同密度目標的模擬試驗，跨模板旋轉誤差密度 10.04°、遮罩 22.94°。尚無真正配對臨床影像驗證。
- 原機在 output/coordination 用 git pull --ff-only origin main，再逐列更新並只提交相關檔案。認領與狀態需先同步 main。每四小時記進度。每項有認領截止、完成期限、接手人與驗收。未認領逾期或已釋出由 A 接手，逾期但仍在跑的先查證。第一輪自動接手排程已停，後續需主動同步。勿強推或覆寫隊友修改。只上傳審過的程式、文件和匿名彙總。不得提交原始或逐案資料、個案 ID、權重、密碼、憑證、私有路徑與未追蹤的 Proposal。

## 下一個 GPU 工作

最新已認領順序是 E12-00 → E12-01 → E12-02 → E9-02。每次只執行一項。A 的 E9 seed 0、1 均完成驗證，Macro F1 分別 66.07%、72.08%。B 在跑 E3 seed 1、2。E2 seed 1、2 目前 OPEN，12/19 12:00 台北時間再查認領情況。舊 results/ 快照與主機跑次不同，先核對協定，不能直接混算。

原機接手先核對 seed 0 是否完成。必須等上方原程序離開後再用以下驗證。每個種子單獨記錄，驗證失敗先修復。

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py scripts/verify_real.py E12 --seed 0
```

確認通過、沒有同一工作在執行、GPU 空閒、main 已記錄 A 認領，再使用下列範例。後續依序改成 E12 2、E9 2。新開終端需重設變數。長時間工作可用本機背景程序，保存 stdout、stderr 與 PID。

```powershell
$py = ".\.venv\Scripts\python.exe"
$env:GAIT_RECOMPUTE="1"
$env:OMP_NUM_THREADS="2"
$env:MKL_NUM_THREADS="2"
$env:OPENBLAS_NUM_THREADS="1"
$key="E12"
$seed=1
& $py -u pipeline.py run $key --seeds $seed
if ($LASTEXITCODE -ne 0) { throw "run failed" }
& $py scripts/verify_real.py $key --seed $seed
if ($LASTEXITCODE -ne 0) { throw "verification failed" }
& $py pipeline.py report
```

保留 8×4、30 幀與 20,000 步。MEM-01 在 RTX 4060 Ti 的 960 幀骨幹測試中，110 個張量一致，配置峰值由 5741.72 降至 2854.30 MiB。E9 前兩個種子未使用重算，E12-00 已使用。勿重新 prepare E9、清快取或更改現有切分。禁止啟動舊版 all 批次。

## 分析與交付

- 已生成 537 段 E12，檢查 445 條曲線與 40 段動作，3 條重擬合後通過。陽性中 119/224 降低了體表轉動增益。E12 來源辨識達 100%，三類凍結特徵平衡準確率僅 34.47%。HYB-01 已產生 267 段，對應結果 68.70% 和 30.71%。現有彙總在程式分支 reports/a/SRC-02 和 reports/a/GAP-01。這些是訓練集探測，不代表下游測試結果。
- 每次驗證後在完整程式分支執行 `python -m research.downstream`。輸出在 output/v2/downstream。接入隊友資料用 --peer PATH，僅納入協定核對過的 E2、E3 匿名混淆矩陣，詳見該分支 research/README.md。驗收同種子 0、1、2 的 E2、E3、E9、E12，另列 E1 基準。報告平均、樣本標準差、配對百分點差、三類召回、混淆矩陣、限制及負結果。勿用官方測試反覆選參。
- 接續 E13–E17 研究判斷與必要對照。記錄仍缺的原始正面 X 光、臨床配對真值及外部驗證，避免把矩形模型、遮罩極值點或模擬密度投影宣稱為真實影像配準。整理圖表與期末報告素材，更新 README、TASKS、計畫與重現說明，完成審查及 GitHub 同步後才結案。
