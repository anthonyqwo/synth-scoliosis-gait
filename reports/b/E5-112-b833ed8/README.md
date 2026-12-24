# E5-112 真實 1:1:2 對照（seed 0 比較待補）

B 主機，2026-12-24。`E5_112_real`（表中的 `REAL112`）只用真實資料訓練，陽／中／陰為 186／186／373 段。三個種子都跑滿 20,000 步，失敗 0。官方分數先前已看過，本結果屬探索性。

**目前沒有正式結論。** 判讀規則需要三個種子，還缺 A 主機上 HYB-02 與 E2 的 seed 0。

## 比較方式

HYB-02 與 E2 用官方 118 切分，`REAL112` 用官方 112 切分，兩邊的測試影片不同。這裡只比較兩邊測試集共有、三個模型都沒訓練過的 378 段（陽 259、陰 110、中 9）。中性只有 9 段，因此不報中性召回率與 Macro F1。

判讀規則在開跑前寫入 [TASKS.md](../../../TASKS.md)，看 `HYB02 − REAL112` 的三種子成對 95% t 區間：

- 整體準確率與陽性召回率的下限都高於 −5 個百分點：接近。
- 任一指標的上限低於 0：真實患者較好。
- 其他情況：無法判斷。

## 目前結果（seed 1、2，378 段）

差值單位為百分點，依序為 seed 1、2：

| 評估 | 指標 | HYB02 − REAL112 | REAL112 − E2 | HYB02 − E2 |
|---|---|---|---|---|
| 整段 | 整體準確率 | +0.26 / +0.53 | +0.79 / +2.65 | +1.06 / +3.17 |
| 整段 | 陽性召回率 | 0.00 / −0.77 | +3.47 / +6.18 | +3.47 / +5.41 |
| 30 幀 | 整體準確率 | −6.88 / −7.94 | +9.52 / +7.14 | +2.65 / −0.79 |
| 30 幀 | 陽性召回率 | −10.81 / −13.51 | +14.67 / +12.36 | +3.86 / −1.16 |

只有兩個種子，不計算區間。目前整段評估兩者相近，30 幀評估 HYB-02 較差，兩種評估的方向不一致。

`REAL112` 在自己的官方 112 測試集（748 筆）上，seed 0、1、2 的整體準確率：

- 整段：92.25%、93.45%、92.38%
- 30 幀：95.19%、94.92%、94.12%

## 請 A 補 seed 0

在有 seed 0 預測的主機上執行，路徑請換成實際的資料夾。每個資料夾需要有 `eval_20000/predictions.csv` 與 `eval_20000_clip30/predictions.csv`：

```bash
python -m research.common_compare matrix --out seed0.csv \
  HYB02:0=output/Scoliosis1K/ScoNet/HYB02_biomech_seed0 \
  E2:0=output/Scoliosis1K/ScoNet/E2_repeat_seed0
```

`seed0.csv` 只有彙總的混淆矩陣，沒有個案 ID，可以提交。接著重算比較表：

```bash
python -m research.common_compare compare reports/b/E5-112-b833ed8/matrices.csv seed0.csv \
  --out reports/b/E5-112-b833ed8/comparison.csv
```

請使用 REP-01 採用的 seed 0。nycugpu 上另有一份 E2 seed 0，是不同的訓練，本次沒有採用。

## 限制

- 兩種訓練方式除了真實患者人數，陰性段數與抽樣方式也不同，差距不能全部歸因於合成資料。
- 種子分散在不同主機。`HYB02 − REAL112` 的 seed 1 都在 lab、seed 2 都在 nycugpu；`REAL112 − E2` 與 `HYB02 − E2` 的 seed 1 則跨主機。
- 三種子的 t 區間只有 2 個自由度，未做多重比較校正。

## 檔案

[matrices.csv](matrices.csv) 是混淆矩陣（列為真實類別，欄為預測類別，順序為陰、中、陽），[comparison.csv](comparison.csv) 是差值，[environment.json](environment.json) 是兩台主機的環境。逐筆預測只留在主機上。

訓練重現：

```bash
python pipeline.py prepare E5_112_real --batch 8 4 --cache
python pipeline.py run E5_112_real --seeds 0 1 2
# 30 幀評估使用 fb3a050
python scripts/run_opengait.py --cfgs output/prepared/E5_112_real.yaml --phase test --seed 0 --clip-frames 30
```