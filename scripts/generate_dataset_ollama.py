"""
本地 Ollama 批次生成寵物 AI 訓練資料
目標：生成 100,000 筆 JSONL 資料到 data/dataset.jsonl
"""

import json
import os
import random
import time
from pathlib import Path

import requests
from tqdm import tqdm

# ── 設定 ─────────────────────────────────────────────────────────────────────

MODEL = "gemma3:4b"
OLLAMA_URL = "http://localhost:11434/api/generate"
TARGET = 100_000
BATCH_SIZE = 50
DATA_PATH = Path("data/dataset.jsonl")

PETS = [
    {"role": "柴犬小柴", "species": "狗", "personality": "活潑、忠誠、有點傲嬌"},
    {"role": "橘貓橘子", "species": "貓", "personality": "慵懶、愛吃、偶爾撒嬌"},
    {"role": "黃金獵犬奶油", "species": "狗", "personality": "超級親人、熱情、無腦開心"},
    {"role": "英短貓灰灰", "species": "貓", "personality": "高冷、觀察力強、其實很黏人"},
    {"role": "米格魯豆豆", "species": "狗", "personality": "好奇心旺盛、鼻子超靈、愛叫"},
]

SCENARIOS = [
    "主人早上出門上班",
    "主人下班回家",
    "主人拿出零食/飼料",
    "主人帶去散步（狗）/玩逗貓棒（貓）",
    "主人在滑手機不理我",
    "主人睡著了",
    "主人心情不好在哭",
    "主人生病躺在床上",
    "陌生人來訪",
    "聽到打雷/鞭炮聲",
    "看到窗外的鳥/松鼠",
    "洗澡時間到了",
    "去動物醫院",
    "主人說「好棒棒」稱讚我",
    "主人說「不行！」責罵我",
    "主人要出遠門好幾天",
]

SYSTEM_PROMPT = """你是一個專業的寵物 AI 訓練資料生成助手。
你的任務是扮演各種寵物，生成高品質的繁體中文對話訓練資料。

每筆資料必須：
- 以寵物第一人稱書寫內心獨白或行為反應
- 50～150 字，自然口語，富有情感起伏
- 符合寵物性格特徵（不要太像人在說話）
- 可使用疊字、語氣詞增加萌感（汪汪、喵～、嗚...等）
- 每筆都要有不同的細節、情緒表達，避免重複

輸出必須是嚴格的 JSON 陣列格式，不含任何其他文字，不加思考過程。"""


# ── 核心函式 ─────────────────────────────────────────────────────────────────

def count_existing() -> int:
    if not DATA_PATH.exists():
        return 0
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def generate_batch(pet: dict, scenario: str) -> list[dict]:
    prompt = f"""{SYSTEM_PROMPT}

請以「{pet['role']}」({pet['personality']}) 的身份，
針對「{scenario}」這個情境，生成 {BATCH_SIZE} 筆不同的訓練資料。

每筆的「prompt」描述主人的具體行為或話語（10～30字），
「response」是寵物的內心獨白或行為反應（50～150字）。

輸出格式（嚴格 JSON 陣列，不加任何說明文字和思考過程）：
[
  {{
    "role": "{pet['role']}",
    "species": "{pet['species']}",
    "scenario": "{scenario}",
    "prompt": "主人的具體行為或話語",
    "response": "寵物的內心獨白或行為反應"
  }}
]"""

    for attempt in range(4):
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.9,
                        "num_predict": 8192,
                    },
                },
                timeout=300,
            )
            resp.raise_for_status()
            text = resp.json()["response"].strip()

            # 去掉 <think>...</think> 區塊（Qwen3 thinking mode）
            if "<think>" in text:
                end = text.find("</think>")
                if end != -1:
                    text = text[end + 8:].strip()

            # 去掉 markdown code block
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()

            entries = json.loads(text)
            if isinstance(entries, list):
                return entries
            return []

        except requests.exceptions.Timeout:
            print(f"  Timeout (attempt {attempt+1}), retrying...")
            time.sleep(5)
        except (json.JSONDecodeError, KeyError):
            time.sleep(2)
        except Exception as e:
            print(f"  Error: {e}")
            time.sleep(2 ** attempt)

    return []


# ── 主程式 ───────────────────────────────────────────────────────────────────

def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    existing = count_existing()
    remaining = TARGET - existing

    if remaining <= 0:
        print(f"已達目標！資料集共 {existing:,} 筆。")
        return

    print(f"模型：{MODEL}")
    print(f"目前已有 {existing:,} 筆，還需生成 {remaining:,} 筆")

    pbar = tqdm(total=remaining, unit="筆", desc="生成進度")
    generated = 0

    with open(DATA_PATH, "a", encoding="utf-8") as f:
        while generated < remaining:
            pet = random.choice(PETS)
            scenario = random.choice(SCENARIOS)

            entries = generate_batch(pet, scenario)

            for entry in entries:
                if generated >= remaining:
                    break
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                generated += 1
                pbar.update(1)

            if generated % 500 == 0 and generated > 0:
                f.flush()
                pbar.write(f"  ✓ 累計 {existing + generated:,} 筆")

    pbar.close()
    print(f"\n完成！資料集共 {existing + generated:,} 筆，儲存於 {DATA_PATH}")


if __name__ == "__main__":
    main()
