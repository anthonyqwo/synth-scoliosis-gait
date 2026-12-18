# 共用任務表

所有時間均為台北時間（UTC+8），格式 YYYY-MM-DD HH:mm。以 GitHub **main 上這份檔案**為準。建議執行人只是優先安排，認領人欄有名字才算接單。E9 seed 0 已完成。僅補新版成對比較必要的種子，其餘舊版不排程。執行與回傳方式見 [TEAM.md](TEAM.md)。

| ID | 工作與驗收 | 優先 | 認領人 | 狀態 | 認領截止 | 完成期限 | 接手 | 最後更新 | 證據或下一步 |
|---|---|---|---|---|---|---|---|---|---|
| E9-00 | 既有 seed 0 跑滿 20,000 步並驗證 749 筆 | A GPU | A | DONE | 2026-12-18 14:26 | 2026-12-19 09:00 | A | 2026-12-18 17:58 | [20,000 步、749 筆驗證通過，Macro F1 66.07%](RESEARCH_PLAN_3D.md) |
| SRC-01 | E16 凍結特徵及 E10 配對訊號 | A CPU | A | DONE | 2026-12-18 14:44 | 2026-12-18 18:00 | A | 2026-12-18 14:58 | [彙總](research/README.md#凍結特徵與訊號檢查) |
| GPU-01 | E12 已知偏航批次配準，36 列及環境檔 | B GPU | shiangyuhou | DONE | 2026-12-19 10:00 | 2026-12-19 20:00 | A | 2026-12-18 20:02 | 已合併 [PR #3](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/3)（`6cd517f`，Tesla T4，36 列，0 失敗，`reports/b/GPU-01-4d13567/`） |
| CPU-01 | E11／E12 幾何基準，24 列及環境檔 | B CPU | shiangyuhou | DONE | 2026-12-19 10:00 | 2026-12-19 18:00 | A | 2026-12-18 20:02 | 已合併 [PR #6](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/6)（`5e25097`，24 列，0 失敗，`reports/b/e11-19f9393/`） |
| CAM-01 | 擴充 CPU 偏航試驗，72 列，0° 回歸檢查 | B CPU | shiangyuhou | DONE | 2026-12-19 18:00 | 2026-12-20 20:00 | A | 2026-12-18 20:02 | 已合併 [PR #9](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/9)（`bbe4622`，72 列，0 失敗，11/11 測試通過，`reports/b/CAM-01-f818a54/`） |
| SKEL-01 | V2.0 SKEL v1.1 脊椎與胸廓控制力量化（零變形、單節／雙段彎曲、C/S 型曲線擬合上限與體表反應） | B CPU/GPU | shiangyuhou | REVIEW | 2026-12-19 12:00 | 2026-12-19 20:00 | A | 2026-12-18 20:53 | 9cec84c 已區分 v1.1 網格與雙段近似。 [PR #12](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/12)（33 列控制掃描 + 535 條 AASCE 彙總，0 失敗，12/12 測試通過，`reports/b/SKEL-01-b7e10b4/`）  A 分別載入三個分支測試通過，合併時注意保留 test_v2.py 各自新增的測試。 |
| GEO-01 | V2.1 VerSe 2020 真實 17 節（T1–L5）CT 模板清冊與幾何檢查（覆蓋、間距、骨長、自然側彎角與合格篩選） | B CPU | shiangyuhou | REVIEW | 2026-12-19 12:00 | 2026-12-19 20:00 | A | 2026-12-18 20:53 | cc66252 已改匿名分組統計。 [PR #15](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/15)（8 份全無骨折、8/8 完整 T1–L5、5/8 合格近正常模板，0 失敗，`reports/b/GEO-01-cfe75c3/`）  A 分別載入三個分支測試通過，合併時注意保留 test_v2.py 各自新增的測試。 |
| E9-01 | 新版三種子對照 E9 seed 1，20,000 步與 749 筆驗證 | A GPU | A | RUNNING | 2026-12-18 20:30 | 2026-12-19 04:00 | A | 2026-12-18 23:48 | e2d8ad3，20:30 已啟動，預計 00:30 完成。 python pipeline.py run E9 --seeds 1，完成後 verify_real  23:07 達 15,600 步，顯存壓力下程序仍在執行，原預計時間延後，待確認速度。 |
| SYN-01 | E12 逐節姿態轉移及動態剪影，三類、翻面與跨幀檢查 | A CPU | A | REVIEW | 2026-12-18 20:30 | 2026-12-19 09:00 | A | 2026-12-18 20:58 | [PR #19](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/19)，20:30 開始，已生成 537 段，交由 SRC-02 驗收。 |
| CT-02 | VerSe 已知姿態回復，保留獨立模板，至少 3 個 seed 與 3 個偏航角 | B GPU | shiangyuhou | REVIEW | 2026-12-19 10:00 | 2026-12-20 16:00 | A | 2026-12-18 20:53 | 2ff3269 已移除預設 ID 和個別長度。 [PR #18](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/18)（Tesla T4，36 列，0 失敗，同模板軸向誤差 0.34°、跨模板 3.11°，僅交匿名分組統計，`reports/b/CT-02-667784d/`）  A 分別載入三個分支測試通過，合併時注意保留 test_v2.py 各自新增的測試。 |
| REG-01 | E11 真實 AASCE 428/107 保留角點跨機基準（`python -m research.register`，僅回傳匿名 summary） | B CPU | shiangyuhou | REVIEW | 2026-12-19 12:00 | 2026-12-19 20:00 | A | 2026-12-18 20:53 | ca1635c 保留點兩項均與 A 相差小於 1e-8 百分點。 [PR #21](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/21)（Linux 跨機完全重現 428/107：center 0.810%、corner 0.812%、0 失敗，僅交匿名 `summary.json`，`reports/b/REG-01-142e951/`） |
| CT-03 | 比較 5 份合格模板的跨模板穩定性，估計模板不匹配影響 | B GPU | shiangyuhou | REVIEW | 2026-12-19 12:00 | 2026-12-20 22:00 | A | 2026-12-18 22:26 | A 已複核 7 項測試與 12 組分項均值，整合時保留 #18 和 #26 的相容介面。[PR #26](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/26)（Tesla T4，5 合格模板 5 同對+20 跨對共 450 組，0 失敗；同模板軸向 0.30°±0.28°、跨模板 4.81°±1.27°，7/7 測試通過，僅交匿名分組 `summary.csv` 與環境檔，`reports/b/CT-03-4f091dc/`） |
| SRC-02 | E12 對照 E9，E16 來源分類與幾何品質彙總 | A CPU | A | REVIEW | 2026-12-18 20:37 | 2026-12-19 09:00 | A | 2026-12-18 21:23 | [PR #23](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/23) 27a51f7，E12 共 537 段，凍結 E1 來源 100%，三類 34.47%。 |
| HYB-01 | E13/E14 以三維姿態引導真實步態變形，檢查來源及角度訊號 | A CPU | A | REVIEW | 2026-12-18 20:59 | 2026-12-19 12:00 | A | 2026-12-18 21:23 | [PR #23](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/23) 27a51f7，267 段，凍結 E1 來源 68.70%，三類 30.71%。 |
| E12-00 | E12 seed 0 下游來源平衡比較，20,000 步與 749 筆評估 | A GPU | A | CLAIMED | 2026-12-18 20:59 | 2026-12-19 08:00 | A | 2026-12-18 20:59 | E9-01 完成且 GPU 可用後 python pipeline.py run E12 --seeds 0，驗證後回報，維持 537 段不擴量 |
| GAP-01 | E14 來源差異定位，配平 E12 與真實訓練序列 | A CPU | A | REVIEW | 2026-12-18 21:23 | 2026-12-19 03:00 | A | 2026-12-18 21:25 | [PR #24](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/24)，兩組各 11 項。E12 統一外框後分帶來源平衡準確率 100% |
| CT-04 | V2.2 CT 密度投影與已知姿態回復，與遮罩投影比較 | B GPU | shiangyuhou | REVIEW | 2026-12-19 12:00 | 2026-12-21 20:00 | A | 2026-12-18 23:44 | [PR #29](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/29)（Tesla T4，36 組固定初始化比較，0 失敗，總耗時 80.9s；跨模板軸向誤差 DRR 4.32°±1.91° 優於遮罩 5.41°±2.76°，6/6 測試通過，僅交匿名分組 `summary.csv` 與環境檔，`reports/b/CT-04-0952cec/`） |
| MEM-01 | 保持 8×4 批次與 30 幀的低顯存模式 | A CPU/GPU | A | RUNNING | 2026-12-18 23:48 | 2026-12-19 06:00 | A | 2026-12-18 23:48 | 從 b32afb6 開發分段重算。比對損失、梯度、BN 狀態，GPU 空閒時比較峰值。預計 E12-00 前驗證 |
| CT-05 | 五模板配對重驗 CT 密度投影與遮罩 | B GPU | shiangyuhou | REVIEW | 2026-12-19 12:00 | 2026-12-21 23:00 | A | 2026-12-19 00:11 | [PR #33](https://github.com/anthonyqwo/synth-scoliosis-gait/pull/33)（Tesla T4，`ce709c8`，`dirty: false`，5 同模板+20 有序跨模板共 450 組，0 失敗，86.26s；固定目標密度影像且 2D 影像無真值洩漏初始化；同模板軸向 DRR 0.001° vs 遮罩 4.76°、跨模板旋轉 DRR 10.04°±2.91° vs 遮罩 22.94°±12.98°、跨模板軸向 DRR 5.56°±2.53° vs 遮罩 6.89°±3.75°；7/7 測試通過，僅交匿名 `summary.csv` 與環境檔，`reports/b/CT-05-ce709c8/`） |

## 認領與交接

1. 先 `git fetch origin main`，用 `git show origin/main:TASKS.md` 確認仍是 OPEN。從最新 main 開短分支，如 `b/claim-gpu-01`。只改自己的那一列，填 GitHub 帳號、CLAIMED、最後更新和預計開跑時間。提交 `docs(tasks): claim GPU-01` 並開 PR。純任務表 PR 可由有權限者直接合併。若尚無合併權，請 A 協助。兩人搶同一項時，先合併者取得任務。**合併前不跑，開跑前再核對一次 main**。
2. 開跑時改 RUNNING，附程式 commit、開始時間和預計完成時間。超過 4 小時的工作每 4 小時更新步數或最近 checkpoint。遇到問題改 BLOCKED，列原因及是否已停機。若確定不跑，確認程序已停止才標 RELEASED。狀態都要同步回 main，聊天訊息或本機修改不算。
3. 完成後改 REVIEW，附 PR 或匿名結果路徑與驗收數字。另一人重查行數、環境、失敗數及資料限制，合併後改 DONE。沒有產物不能直接標 DONE。只提交 [提交規範](CONTRIBUTING.md) 允許的內容。
4. 認領截止仍為 OPEN，或已 RELEASED，A 先在 main 確認沒有其他人成功認領，更新認領人與狀態，再在主機執行。已過截止的 OPEN 留給 A，B 不再自行啟動。A 若使用自己的主機代跑，註明「A 代跑」，不可聲稱已跨機重現。
5. CLAIMED 到完成期限仍未開跑，A 核對有無執行紀錄，再接手。RUNNING 逾期或缺進度時先查對方程序或請對方確認，未確認停止前不得重跑或終止。若主機 GPU 忙碌，先處理 CPU 工作，保留既有 E9。需要延期時保留原期限，在證據欄記錄原因與新時間。
6. 新工作依表格增列，不修改過去任務的意義。每個模型、seed 或不可並行的工作用獨立 ID；要有可執行的指令、必要資料與通過條件。不將未認領解讀為取消。
