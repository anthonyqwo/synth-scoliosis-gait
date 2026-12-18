# 提交與審查規範

先到 [任務表](TASKS.md) 認領，確認 main 已記錄你的名字再啟動工作。指派建議不算認領。每個新任務必須填認領截止、完成期限、接手人及驗收方式。提交與 PR 請帶任務 ID，例如 `results(e12): GPU-01 compare three yaw angles`。一個分支對應一個問題。A 管整合與來源驗證，B 管幾何與模擬。共用設定、資料格式與依賴若需改動，先在 PR 說明相容性。

## Git 流程

1. 開始前確認 `git status --short`，保留自己的未提交修改。在乾淨工作目錄執行 `git switch main`、`git pull --ff-only`、`git switch -c b/e12-camera`。A 用 `a/任務名`，B 用 `b/任務名`。
2. 明列檔案路徑加入暫存區。檢查 `git diff --cached --name-status`、`git diff --cached` 和 `git diff --cached --check`。程式與結果走 PR。A 可直接同步只改 TASKS.md 的狀態提交，若推送衝突應重新核對認領人。禁止強推共享分支或用 `git add -f` 繞過忽略規則。
3. 訊息格式為 `類型(實驗): 任務ID 動作與目的`。類型用 feat、fix、test、results、docs 或 chore。例如 `test(e12): CAM-01 verify zero yaw against baseline`。實作與實驗結果分成不同 commit。
4. `git push -u origin HEAD` 後建立 draft PR。附重現指令、版本、驗收結果與限制，請另一人審查。確認沒有資料外洩、測試通過且討論已解決，再 squash merge。以上為團隊約定，不代表 GitHub 已啟用分支保護。

## 實驗與測試

- 報告記錄程式 commit、作業系統、套件版本、seed、資料切分、樣本數、單位、失敗次數、相同條件的基準及變更。保留原結果，跨版本使用新目錄。環境紀錄若顯示 dirty，先說明未提交的變更或在乾淨版本重跑。
- B 純 CPU 分支先跑 `python -m research.bench_geometry --quick` 和完整版。A 合併前在完整環境跑 `python -m unittest -v test_pipeline research.test_v2`。修改幾何需確認保留點未參與擬合，修改剪影需確認零變形與原片逐像素一致。
- 只能提交程式、文件、設定及檢查過的匿名彙總。純數學模擬可提交 TEAM.md 指定的 CSV 與環境檔。禁止上傳授權模型、醫療影像、剪影、姿態、個案 ID、逐案預測、特徵、權重、含個資的紀錄、帳密與 token。PR、Issue 和附件也適用。
- 測試集不作調參。既有結果曾用於發現問題，後續官方測試比較標為探索性。若少跑條件、切分變動或只有單一種子，明列限制。
