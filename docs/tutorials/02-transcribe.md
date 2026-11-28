# 第 2 步：轉寫第一段錄音

這一步的目標：把一段國語錄音和一段臺語錄音轉成文字。

## 1. 準備錄音

任何常見格式都可以（wav、flac、mp3 需要系統有 libsndfile 支援 mp3）。取樣率不限，程式會自動轉成 16 kHz 單聲道。
**一段建議不超過 30 秒。** 模型是用 30 秒以內的片段訓練的，更長的錄音請先切段（見文末）。

## 2. 用指令列

```bash
python scripts/transcribe.py meeting.wav                  # 臺灣國語
python scripts/transcribe.py --language nan drama.wav     # 臺語 → 中文字幕
python scripts/transcribe.py a.wav b.wav c.wav            # 多個檔案，每行輸出一個 JSON
```

## 3. 用 Python

```python
from blackbear_ice.api import BlackBearASR

asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")

print(asr.transcribe("meeting.wav"))                    # 國語，含標點
print(asr.transcribe("drama.wav", language="nan"))      # 臺語 → 中文字幕
print(asr.transcribe("unknown.wav", language="auto"))   # 不確定是國語還是臺語
```

也可以直接傳入陣列（例如從麥克風或其他程式來的資料），但要告訴它取樣率：

```python
import soundfile as sf
wave, sr = sf.read("meeting.wav")
print(asr.transcribe(wave, sample_rate=sr))
```

## 4. `language` 要選哪一個

| 值 | 什麼時候用 | 輸出 |
|---|---|---|
| `zh`（預設） | 臺灣國語，可以夾英文詞 | 國語逐字稿 |
| `nan` | 臺語 | 中文字幕（華語文字，不是臺語漢字） |
| `auto` | 不確定、或國臺語混說 | 模型自己判斷 |
| `hak`、`en`、`ja` | 實驗功能 | 準確度低，見模型卡的「限制」 |

為什麼要指定語言：指定後，模型知道要用哪一種寫法輸出。不指定也可以，但準確度通常略低。

## 5. 沒有人聲時

如果錄音裡沒有人說話（例如只有冷氣聲、車聲），模型會回答 `（沒有語音）`。
這是刻意訓練的行為：寧可說「沒有」，也不要編出一段話。

## 6. 長錄音怎麼辦

模型一次看 30 秒最穩定。長錄音可以在靜音處切段，再逐段轉寫：

```python
import numpy as np, soundfile as sf
from blackbear_ice.api import load_audio

wave = load_audio("lecture.wav")            # int16，16 kHz
step = 25 * 16000                           # 每段 25 秒
texts = [asr.transcribe(wave[i:i + step], sample_rate=16000) for i in range(0, len(wave), step)]
print("".join(t for t in texts if t != "（沒有語音）"))
```

固定長度切段可能切在一個字的中間。準確度要求高時，建議先用語音活動偵測（VAD）在停頓處切。

下一步：[第 3 步：用指令控制輸出](03-instructions.md)
