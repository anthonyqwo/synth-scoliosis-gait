# data/

這個資料夾不進版控（只有本檔例外）。預期放法：

```
data/
├── Scoliosis1K-sil-pkl/     # 真實剪影，<ID>/<類別>/<視角>/<視角>.pkl
├── Scoliosis1K-pose-pkl/    # 選用：2D 姿態（DRF 用）
├── aasce/                   # AASCE（SpineWeb Dataset 16）脊椎角點標註
├── amass/                   # AMASS 走路動作
├── smplx/                   # SMPL-X 模型檔
└── synthetic/               # 合成剪影輸出，格式同 Scoliosis1K-sil-pkl
```

下載與解壓方式見專案根目錄的 README。
