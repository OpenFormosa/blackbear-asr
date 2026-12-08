# 第 2 步：轉寫第一段錄音

這一步的目標：把一段國語錄音和一段臺語錄音轉成文字。

## 1. 準備錄音

任何常見格式都可以（wav、flac、mp3 需要系統有 libsndfile 支援 mp3）。取樣率不限，程式會自動轉成 16 kHz 單聲道。
模型是用 30 秒以內的片段訓練的。超過 30 秒的錄音，程式會自動在停頓處切成 25 秒以內的段落再轉寫（見文末）。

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

直接交給 `transcribe()` 就好。超過 30 秒時，程式會在停頓處切成 25 秒以內的段落，逐段轉寫後接起來；沒有人聲的段落會略過。

```python
print(asr.transcribe("lecture.wav"))                    # 整場的文字
for s in asr.segments("lecture.wav"):                   # 每一段和它的時間
    print(f"{s['start']:.1f}–{s['end']:.1f} 秒：{s['text']}")
```

怎麼切：在每段的第 10 到 25 秒之間，找最安靜的 300 毫秒切開，兩邊各多留 0.2 秒，避免切到字。
這個做法不需要另外安裝語音活動偵測（VAD）。想要更細的控制（例如只轉寫有人聲的部分），可以自己用 VAD 切好，再逐段交給 `transcribe()`。

## 7. 小聲、遠距離的錄音

手機放在座位上錄課，這類錄音音量很小，雜音相對大。可以先做音量正規化（需要安裝 [ffmpeg](https://ffmpeg.org)）：

```python
asr.transcribe("class.wav", normalize=True)
```

```bash
python scripts/transcribe.py --normalize --segments class.wav
```

一位使用者在 26 分鐘的課堂錄音上比較了幾種前處理：只做音量正規化最好。再加一道降噪反而略差（可能把遠處的子音一起削掉）；人聲分離（Demucs）沒有更好，重複的段落反而最多。
近距離收音的錄音不需要這一步，發布時的數字也都沒有用它，所以預設是關閉的。

真正影響最大的是錄音端：手機放講台或靠近說話的人，問答時請發問的人靠近麥克風。

下一步：[第 3 步：用指令控制輸出](03-instructions.md)
