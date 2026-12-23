# 期末簡報大綱（已確認）

- 題目：**Can Real Spine Curves Improve Gait-Based Scoliosis Screening?**
- 報告人：Yu-An Tang、Shiang-Yu Hou，National Yang Ming Chiao Tung University，December 2026
- 對象：AIMI 課程師生；原訂 15 分鐘（不含問答），後來改為以內容為主，不必精確
- 主簡報 19 頁（含封面、Outline、AI 使用說明），附錄 5 頁；投影片用英文
- 主簡報不使用 E 編號，改用描述性名稱；編號與名稱的對照在附錄第 20 頁
- 圖表以單一圖片放入投影片，避免不同軟體開啟時跑版
- 全場只要記住一句話：保留真實步態的合成資料有潛力，但優勢會隨評估方式改變，還不能歸功於脊椎形變

Outline 頁上方的兩個標籤改為「What we did and found」（前四段）與「What is still open」（Discussion）。

## 主簡報

| 頁 | 段落 | 投影片標題 | 內容 | 圖表與資料來源 |
|---:|---|---|---|---|
| 1 | – | Can Real Spine Curves Improve Gait-Based Scoliosis Screening? | 封面 | – |
| 2 | – | Outline | 五個段落 | – |
| 3 | Introduction | Screening Gets Worse When Patients Are Rare | 研究問題：能否用真實 X 光曲線合成少見類別的步態？文獻準確率 95.2% → 49.5%；我們的基準 E1 中性召回 24.1% ± 1.8% | 文獻兩個數字的長條圖，加 E1 三類召回（3 個種子） |
| 4 | Method | Two Ways to Turn a Spine Curve into a Gait Silhouette | 做法 A：完全合成人體；做法 B（HYB-02）：把同一個變形套到真實陰性受試者的剪影 | 自畫流程圖，標明示意 |
| 5 | Method | How HYB-02 Warps a Real Silhouette | 四個步驟：真實陰性影片 → 目標角度的脊椎曲線 → 逐高度位移 → 依角度給新標籤；Zero warp 與 Sine warp 兩個對照的意義 | 示意圖 |
| 6 | Method | The Warp Moves the Body by Only a Few Pixels | 變形前後對照；位移只有幾個像素，且已放大 1.65 倍，沒有臨床依據 | 畫出來的人體套用實際變形程式（`make_warp_example.py`，不是受試者）；長條圖（`data_extra.json`，537 段，誤差線為 SD） |
| 7 | Method | What We Planned and What We Changed | 原計畫（11 月 Proposal）與實際做法對照：主要方法、脊椎模型、對照組、測試方式、測試集、未完成的實驗。原目標（合成人體贏過重複真實資料）沒有達成 | 對照表（Proposal、`RESEARCH_PLAN_3D.md`、`RESEARCH_PLAN_V3.md`） |
| 8 | Method | The Geometry Improved, but Only in Simulation | CT 密度投影讓旋轉誤差 22.9° → 10.0°；胸廓連動讓陽性樣本保留完整變形的比例 46.9% → 74.1% | 兩張長條圖：CT-05（每組 180 次模擬、5 份模板，誤差線為 SD）；E13（224 個陽性網格） |
| 9 | Experiments | Experimental Setting: Each Control Rules Out One Explanation | Scoliosis1K 官方 118 切分，訓練 744、測試 749；同一模型、20,000 步、3 個種子。每個對照排除什麼解釋：E2、零形變、正弦曲線 | 對照表 |
| 10 | Experiments | How Much of the Training Data Is Synthetic? | 744 段真實加 537 段合成，合成占 42%（陰性 13%、中性與陽性各 75%）；每批 8 段固定 1 段合成（12.5%），類別依 1:1:2 抽樣 | 堆疊長條圖與批次示意圖（訓練設定檔） |
| 11 | Experiments | Naive Mixing Taught the Model to Spot Fakes | **失敗結果**：E4 把 749 筆中的 748 筆判為陰性，Macro F1 14.4% | E4 與 E1 的混淆矩陣（E4 只有 1 個種子） |
| 12 | Experiments | Fully Synthetic Bodies Never Beat Repeating Real Data | **沒有達到預期**：E9 68.4%、E12 68.0%、E14 70.9%，都低於 E2 82.2%；來源仍可 100% 辨識 | 逐種子散點加平均（誤差線為 3 個種子的 SD；E14 只有 1 個種子） |
| 13 | Experiments | Keeping Real Gait Makes the Source Harder to Spot | 同一組 E1 特徵：來源辨識 100% → 76.0%，角度探測 34.5% → 52.4%。來源仍可部分辨識 | 散點圖（`probes.csv`、`hyb02_summary.json`） |
| 14 | Experiments | Whole-Sequence Test: HYB-02 Wins in All Three Seeds | Macro F1 88.2% ± 1.3% 對 82.2% ± 1.2%；中性召回 59.8% → 73.5%，但種子間差異大 | 逐種子散點（`runs.csv`，誤差線為 SD） |
| 15 | Experiments | **30-Frame Test: the Advantage Is No Longer Clear** | **全場重點。** 權重不變，只改評估。對 E2：+5.95 → +1.91（−6.99 到 +10.82）；對零形變：+3.23 → −1.03 | 森林圖（`contrasts.csv`，誤差線為 95% t 區間，n = 3 個種子） |
| 16 | Conclusion | Conclusion: Promising, but Not Yet Proven | 完全合成人體沒有幫助；真實步態加變形有潛力；形變的獨立效果與真實曲線的優勢都未證實 | – |
| 17 | Discussion | Which Test Should We Trust? | 訓練看 30 幀，測試看約 300 幀。姿態模型的方向相反（13 個權重全部上升）。內部驗證集上 E2 也上升，所以不能歸因於輸入類型 | 示意圖加斜線圖；標明暫定 |
| 18 | Discussion | What These Results Cannot Show, and What Comes Next | 沒有配對的 X 光與步態；切分不是受試者獨立；測試集已多次查看；只有 3 個種子。下一步：完成 EVAL-04 與缺少的 seed 0、受試者獨立切分、新的測試資料 | 限制對應下一步的表格 |
| 19 | – | How AI Was Used in This Project | Claude Code、Codex 與 Antigravity（Gemini）參與了程式、實驗執行、分析、報告與簡報；兩人的部分另列 | 表格 |

## 附錄（問答用）

| 頁 | 投影片標題 | 內容 |
|---:|---|---|
| 20 | Appendix: All 14 Configurations | 完整成績表，標明種子數，含失敗與單一種子的實驗 |
| 21 | Appendix: Paired Differences Under Both Tests | 五組成對差值，逐種子列出 |
| 22 | Appendix: Pose Models Do Not Beat Silhouettes Yet | P0–P6 兩種評估；標明缺少的種子 |
| 23 | Appendix: Real Curves Vary More Than Sine Curves | 三種曲線的幾何變異，n = 537；下游優勢未證實 |
| 24 | Appendix: HYB-02 Mainly Removes Missed Neutral Cases | E2、零形變、HYB-02 的平均混淆矩陣（整段評估） |

## 時間分配

使用者於 2026-12-23 表示時間不必精確，以內容為主，因此加入變形步驟與計畫對照兩頁。2026-12-23 依 issue 81 的意見再加入第 6、10 頁，並改寫名稱與說明。

## 刻意不放進主簡報的內容

- MEM-01 顯存最佳化、SKEL-01、E15／E18／E19：和主要問題的關係較遠，E15／E18／E19 的成績放在附錄第 20 頁。
- 「跨機突破」「因果分解」「形變有效」這類說法：目前的證據不支持。
