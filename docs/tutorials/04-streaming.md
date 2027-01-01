# 第 4 步：即時字幕

這一步的目標：一邊播放（或一邊錄音），一邊出字。

## 原理（一段話）

聲學編碼器每次只處理 640 毫秒，而且完全不看未來。所以「聽到一半」時算出的特徵，和整段錄完再算是一樣的。
每過 640 毫秒，模型寫一次「到目前為止聽到的內容」。
相鄰兩次結果開頭相同的文字就**確定**下來，之後不再改；還不確定的部分會隨時更新。比對時不看標點、空白與全半形，所以前面的逗號換成句號，也不會讓字幕停住。
錄音結束時，再用一般轉寫把整段重新寫一次，當作最終結果。它可能和已確定的字略有不同，例如多了標點，或改正了一個字。

## 1. 從檔案模擬即時字幕

```bash
python scripts/transcribe.py --stream lecture.wav
```

```python
for event in asr.stream("lecture.wav"):
    if event["final"] is not None:
        print("完成：", event["final"])
    else:
        print("確定：", event["committed"], "｜暫定：", event["partial"])
```

每個事件有三個欄位：

| 欄位 | 意思 |
|---|---|
| `committed` | 已確定的文字，錄音進行中不會再改 |
| `partial` | 這一刻模型的完整猜測（可能會變） |
| `final` | 只在最後一個事件出現：整段重新辨識的最終結果 |

畫面上的建議呈現：確定的字用正常顏色，暫定的部分用淺色。

## 2. 接麥克風

`stream()` 也可以吃一個「一直送來的聲音塊」：每塊是 16 kHz、int16 的陣列，大小不限。

```python
import queue, numpy as np, sounddevice as sd   # pip install sounddevice

q = queue.Queue()
def callback(indata, frames, time, status):
    q.put((indata[:, 0] * 32767).astype(np.int16))

def chunks():
    with sd.InputStream(samplerate=16000, channels=1, dtype="float32", callback=callback, blocksize=1600):
        while True:                 # 按 Ctrl+C 結束
            yield q.get()

for event in asr.stream(None, chunks=chunks()):
    print("\r" + event["committed"] + "｜" + event["partial"], end="", flush=True)
```

## 3. 效果與成本

在 Common Voice zh-TW dev 的 100 段錄音上：

| 講完再辨識 | 即時字幕 | 確定的字平均延遲 |
|---:|---:|---:|
| 3.64 % | 6.52 % | 1.28 秒 |

即時字幕的錯誤率比較高，因為模型在句子還沒講完時就要下筆。

**成本：** 每 640 毫秒的聲音只編碼一次。聲學編碼器不看未來，所以可以保留前面算好的狀態，只處理新進來的那一段（#22）。
暫定結果也從已確定的文字接著寫，只生成還沒確定的部分。因此編碼的時間不會隨錄音變長而增加。
解碼器也保留聽過的聲音的狀態（#35）：每一步只讀新進來的聲音，再從這份狀態分出一支來寫暫定結果，寫完就丟。仍會隨長度增加的，主要剩下每一步要在聲音後面重讀一次的已確定文字。

- 用 `python scripts/bench_stream.py lecture.wav` 可以在自己的電腦上量每一步的耗時，並和舊做法比較。
- `stream(..., incremental=False)` 會改回舊做法：每一步把到目前為止的整段聲音重新編碼，再從頭寫整段暫定結果。
- `stream(..., decoder_cache=False)` 只關掉解碼器的狀態快取，讓解碼器每一步重讀全部的聲音。
- 上面表格的錯誤率與延遲是用舊做法量的。
- `encoder="mlx"`（Apple Silicon）目前仍用舊做法；`decoder="mlx"` 還沒有解碼器狀態快取，每一步仍重讀全部的聲音。
- 需要 GPU 才比較容易做到真正即時；CPU 通常跟不上。

**很短的錄音：** 錄音只有一兩秒、還沒聽到幾個字時，暫定字幕偶爾會冒出英文。`stream()` 在 `language` 是 `zh`、`nan` 或 `hak` 時，會把完全沒有漢字的暫定結果當成空白，不讓它被確定下來。夾英文的句子只要裡面還有漢字，就不受影響。

下一步：[第 5 步：用自己的資料微調](05-finetune.md)
