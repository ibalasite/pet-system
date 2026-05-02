# Pet System — AI 寵物模型蒸餾專案

## 專案目標
利用 Claude CLI + /loop 批次生成寵物對話訓練資料，再用 Unsloth + QLoRA 蒸餾出輕量寵物 AI 模型。

## 目錄結構
- `data/` — 訓練資料（JSONL 格式）
- `skills/` — 參考用 skill 文件
- `models/` — 蒸餾後模型輸出
- `scripts/` — 工具腳本
- `training/` — Unsloth 訓練設定

## 可用 Skill
- `/generate-pet-data` — 生成一筆寵物對話訓練資料並寫入 data/dataset.jsonl

## 使用方式

### 單次生成
```
/generate-pet-data
```

### 批次自動生成（Loop）
```
/loop 60s /generate-pet-data
```

## 訓練資料格式
```json
{"role": "角色名", "species": "物種", "scenario": "情境", "prompt": "主人行為", "response": "寵物回應"}
```

## GPU 環境
- RTX 5090 Laptop / 24GB VRAM
- CUDA 13.2
- 建議訓練框架：Unsloth + QLoRA
- 目標模型大小：1.5B ~ 3B
