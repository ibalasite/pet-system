# Pet System — 寵物 AI 模型蒸餾專案

利用本地 LLM（gemma3:4b）批次生成寵物對話訓練資料，再用 Unsloth + QLoRA 蒸餾出輕量寵物 AI 模型。

## 專案目標

訓練一個能以不同寵物個性說話的輕量中文 AI 模型，最終部署於 **iOS / Android 行動裝置**。

## 環境需求

- NVIDIA GPU（VRAM 12GB+，建議 RTX 5090 / 24GB）
- CUDA 12+
- Python 3.10+
- [Ollama](https://ollama.com) 0.22.1+

## 快速開始

### 1. 安裝依賴

```bash
pip install requests tqdm
```

### 2. 確認 Ollama 已載入模型

```bash
ollama pull gemma3:4b
```

### 3. 生成訓練資料

```bash
cd C:\Projects\pet-system
python scripts/generate_dataset_ollama.py
```

預計耗時約 **8 小時**，完成後 `data/dataset.jsonl` 會有 10 萬筆資料。

### 4. 監控生成進度

#### 查看一次

```powershell
python scripts/progress.py
```

輸出範例：

```
==================================================
  寵物 AI 訓練資料生成進度
==================================================
  [████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░] 20.3%
  已生成：20,312 / 100,000 筆
  檔案大小：12.4 MB
  最後更新：15 秒前
  生成速率：3,200 筆/小時
  預估剩餘：24:52:00
  預估完成：05/04 08:30
==================================================

  最新 3 筆：
  [柴犬小柴] 主人下班回家
    → 汪汪汪！主人終於回來啦！快跑過去蹭蹭...
```

#### 自動刷新（每 30 秒）

開一個新的 PowerShell 視窗，讓它在背景持續更新：

```powershell
while ($true) { cls; python scripts/progress.py; Start-Sleep 30 }
```

#### 同時監控 GPU 使用率

再開一個 PowerShell 視窗：

```powershell
# 每 5 秒刷新一次 GPU 狀態
while ($true) { cls; nvidia-smi; Start-Sleep 5 }
```

或只看關鍵數字（溫度、VRAM、使用率）：

```powershell
while ($true) {
    cls
    nvidia-smi --query-gpu=temperature.gpu,memory.used,memory.free,utilization.gpu --format=csv,noheader
    Start-Sleep 5
}
```

#### 建議的監控視窗配置

| 視窗 | 指令 | 用途 |
|------|------|------|
| 視窗 1 | `python scripts/generate_dataset_ollama.py` | 主程序 + tqdm 進度條 |
| 視窗 2 | `while ($true) { cls; python scripts/progress.py; Start-Sleep 30 }` | 資料筆數 + ETA |
| 視窗 3 | `while ($true) { cls; nvidia-smi; Start-Sleep 5 }` | GPU 溫度 / VRAM |

#### 中途停止與恢復

`Ctrl+C` 停止後，直接重新執行即可從中斷點繼續，不會重複生成：

```powershell
python scripts/generate_dataset_ollama.py
```

## 目錄結構

```
pet-system/
├── data/
│   └── dataset.jsonl        # 訓練資料（JSONL 格式）
├── scripts/
│   ├── generate_dataset_ollama.py  # 本地生成腳本（gemma3:4b）
│   ├── generate_dataset.py         # Claude API 版生成腳本
│   ├── progress.py                 # 進度查詢工具
│   └── requirements.txt
├── models/                  # 蒸餾後模型輸出（待建）
├── training/                # Unsloth 訓練設定（待建）
├── Modelfile                # Ollama 自訂模型設定
└── .claude/skills/          # Claude Code 快捷指令
```

## 訓練資料格式

每筆一行 JSONL：

```json
{
  "role": "柴犬小柴",
  "species": "狗",
  "scenario": "主人下班回家",
  "prompt": "主人打開門走進來",
  "response": "汪汪汪！主人終於回來啦！尾巴搖啊搖停不下來，快點蹭蹭你～"
}
```

## 寵物角色

| 角色 | 物種 | 個性 |
|------|------|------|
| 柴犬小柴 | 狗 | 活潑、忠誠、有點傲嬌 |
| 橘貓橘子 | 貓 | 慵懶、愛吃、偶爾撒嬌 |
| 黃金獵犬奶油 | 狗 | 超級親人、熱情、無腦開心 |
| 英短貓灰灰 | 貓 | 高冷、觀察力強、其實很黏人 |
| 米格魯豆豆 | 狗 | 好奇心旺盛、鼻子超靈、愛叫 |

## 情境列表

主人早上出門、下班回家、拿出零食、帶去散步、滑手機不理我、睡著了、心情不好在哭、生病躺在床上、陌生人來訪、打雷/鞭炮聲、看到窗外鳥/松鼠、洗澡時間、去動物醫院、稱讚「好棒棒」、責罵「不行！」、出遠門好幾天。

## 目標模型：Qwen2.5-1.5B-Instruct

Fine-tune 的基礎模型選用 **[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)**，理由如下：

### 為什麼選 Qwen2.5-1.5B？

| 考量 | 說明 |
|------|------|
| **手機部署** | Q4 量化後約 **900MB**，現代手機（8GB RAM+）可流暢執行 |
| **中文原生** | 阿里巴巴出品，繁體中文理解與生成能力在同級模型中最強 |
| **Instruct 版本** | 已做過指令微調，fine-tune 學習對話格式更快、效果更穩 |
| **Unsloth 完整支援** | Unsloth 對 Qwen2.5 有專屬優化，訓練速度比原生快 2x |
| **推理速度** | 1.5B 參數在中高階手機約 15-25 tokens/秒，使用體驗流暢 |

### 為什麼不選其他模型？

| 模型 | 排除原因 |
|------|---------|
| Qwen2.5-3B | 量化後 ~1.8GB，低階手機 OOM，部署門檻高 |
| Gemma-3-1B | 中文能力弱，萌感中文訓練效果差 |
| Llama-3.2-1B | 中文訓練資料少，繁體中文理解不佳 |

### 部署目標平台

- **iOS** — MLC-LLM / LLM Farm（CoreML / Metal 加速）
- **Android** — MLC-LLM / llama.cpp（Vulkan / OpenCL 加速）

### Fine-tune 流程

```
Qwen2.5-1.5B-Instruct (HuggingFace)
    ↓ Unsloth + QLoRA (RTX 5090 / 24GB)
    ↓ 10 萬筆寵物對話資料
    → pet-ai-1.5B (LoRA adapter)
    → 合併 + Q4 量化 → pet-ai-1.5B.gguf (~900MB)
    → 手機部署
```

## GPU 環境

| 項目 | 規格 |
|------|------|
| GPU | RTX 5090 Laptop |
| VRAM | 24 GB |
| CUDA | 13.2 |
| 訓練框架 | Unsloth + QLoRA |
| Base Model | Qwen2.5-1.5B-Instruct |
| 目標輸出大小 | ~900MB（Q4 GGUF） |

## 生成速度參考

| 模型 | 每批(50筆)耗時 | 10萬筆預估 | 備註 |
|------|--------------|-----------|------|
| gemma3:4b | ~20s | ~8h | 推薦，無思考模式 |
| qwen3:4b | ~50s | ~24h | 思考模式無法關閉 |
| Claude Haiku API | ~10s | ~6h | 需付費 API |

## 後續計畫

- [ ] Unsloth + QLoRA fine-tune 腳本
- [ ] 模型評估（萌感評分、角色一致性）
- [ ] 量化輸出（GGUF / ONNX）
- [ ] 部署測試
