"""
查看 dataset.jsonl 目前生成進度
"""

import json
import time
from pathlib import Path
from datetime import datetime, timedelta

DATA_PATH = Path("data/dataset.jsonl")
TARGET = 100_000


def main():
    if not DATA_PATH.exists():
        print("尚未開始生成，data/dataset.jsonl 不存在。")
        return

    # 計算筆數與檔案大小
    count = sum(1 for line in DATA_PATH.open(encoding="utf-8") if line.strip())
    size_mb = DATA_PATH.stat().st_size / 1024 / 1024
    pct = count / TARGET * 100

    # 進度條
    bar_len = 40
    filled = int(bar_len * count / TARGET)
    bar = "█" * filled + "░" * (bar_len - filled)

    print(f"\n{'='*50}")
    print(f"  寵物 AI 訓練資料生成進度")
    print(f"{'='*50}")
    print(f"  [{bar}] {pct:.1f}%")
    print(f"  已生成：{count:,} / {TARGET:,} 筆")
    print(f"  檔案大小：{size_mb:.1f} MB")

    # 估算剩餘時間（根據檔案修改時間推算速度）
    mtime = DATA_PATH.stat().st_mtime
    age_sec = time.time() - mtime
    if age_sec < 3600 and count > 0:
        # 取最後 500 筆估速（看最後一段時間的速度）
        lines = DATA_PATH.read_text(encoding="utf-8").splitlines()
        sample_size = min(500, len(lines))
        # 用整體平均估算
        print(f"  最後更新：{int(age_sec)} 秒前")

    # 用整體進度估算（需要知道開始時間，這裡用檔案 ctime 近似）
    ctime = DATA_PATH.stat().st_ctime
    elapsed_sec = time.time() - ctime
    if elapsed_sec > 0 and count > 0:
        rate = count / elapsed_sec          # 筆/秒
        remaining = TARGET - count
        eta_sec = remaining / rate if rate > 0 else 0
        eta = timedelta(seconds=int(eta_sec))
        finish_time = datetime.now() + timedelta(seconds=eta_sec)

        print(f"  生成速率：{rate * 3600:.0f} 筆/小時")
        print(f"  預估剩餘：{eta}")
        print(f"  預估完成：{finish_time.strftime('%m/%d %H:%M')}")

    print(f"{'='*50}\n")

    # 顯示最後 3 筆範例
    lines = DATA_PATH.read_text(encoding="utf-8").splitlines()
    last_lines = [l for l in lines[-5:] if l.strip()][-3:]
    if last_lines:
        print("  最新 3 筆：")
        for line in last_lines:
            try:
                entry = json.loads(line)
                print(f"  [{entry.get('role','')}] {entry.get('scenario','')}")
                print(f"    → {entry.get('response','')[:60]}...")
            except Exception:
                pass
        print()


if __name__ == "__main__":
    main()
