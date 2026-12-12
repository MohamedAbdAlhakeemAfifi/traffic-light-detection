# Experiment log
Every training run, including the bad ones.

| # | Date | Model | imgsz | epochs | Other changes | mAP@50 | mAP@50-95 | Notes |
|---|------|-------|-------|--------|---------------|--------|-----------|-------|
| 1 | 2026-12-11 | YOLO11n | 640 | 1 | defaults | 0.700 | 0.434 | sanity check only |
| 2 | 2026-12-11 | YOLO11n | 640 | 50 (patience 15) | seed 42 | 0.944 (val) / 0.916 (test) | 0.673 (val) / 0.632 (test) | all 50 epochs ran, 1.44 h on T4; final model `model/best.pt` |
