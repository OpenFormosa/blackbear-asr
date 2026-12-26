# 第 8 步：聯合解碼，沒把握時再問另一個辨識器

這一步的目標：用比較長的時間，換比較少的錯字。這兩個選項預設都是關閉的。

```python
from blackbear_ice.api import BlackBearASR
from blackbear_ice.joint import Qwen3ASRHelper

asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")

asr.transcribe("a.wav", joint=True)          # 只用 BlackBear-ASR 自己
helper = Qwen3ASRHelper.from_pretrained()     # 另外下載 Qwen3-ASR-1.7B（約 4 GB，Apache 2.0）
asr.transcribe("a.wav", helper=helper)       # 沒把握的句子才問它
```

```bash
python scripts/transcribe.py --joint a.wav
python scripts/transcribe.py --helper a.wav
```

## 為什麼有用

**`joint=True`**：BlackBear-ASR 裡有兩個會寫字的部分。語言模型 Barbet 會讀整句的意思，CTC 頭只看聲音。
平常只用 Barbet 一個字一個字往下寫。聯合解碼讓 Barbet 先寫出幾種可能的句子，再由兩邊一起打分，選總分最高的一句。

**`helper=`**：有些錄音 Barbet 會整句聽錯。它和 CTC 頭共用同一個編碼器，所以兩邊會一起聽錯，再怎麼重新打分也救不回來。
但 Barbet 通常知道自己沒聽清楚：這時它給最好那一句的分數也很低。程式只在這種時候去問另一個辨識器。

為什麼不每句都問？因為 Barbet 有把握的句子，另一個辨識器常常比較差，會把對的改成錯的。

## 效果

錯誤率是每 100 個字錯幾個，越低越好。

| 錄音 | 平常 | `joint=True` | `helper=` | 只用 Qwen3-ASR-1.7B |
|---|---:|---:|---:|---:|
| 朗讀國語（Common Voice 22 zh-TW 測試集，1,500 段） | 8.94 | 6.68 | **3.51** | 3.96 |
| 大學課程，國語夾英文（ML2021 開發集，189 段） | 6.98 | **4.82** | 5.30 | 9.03 |

- 朗讀國語有 15 % 的句子去問了 Qwen3-ASR。
- **國語夾英文的課堂或會議，請用 `joint=True`，不要加 `helper`。** Qwen3-ASR 在這種錄音上比較差，所以 Barbet 寫出英文字母時，程式要更沒把握才會去問。這個門檻是看過這兩組錄音才定的。
- 沒有人說話的錄音不受影響。模型平常會回答 `（沒有語音）` 的錄音，這兩個選項都直接沿用這個答案，不重新打分，也不問別人。
- 計分權重是在 Common Voice 22 zh-TW 的開發集上選的，和上表的錄音不重疊。

## 知道哪幾段是別人寫的

```python
for s in asr.segments("lecture.wav", helper=helper):
    print(s["text"], s["doubt"], s["helped"])
```

- `doubt`：Barbet 對這一段有多沒把握。大於 0.2 就算沒把握，適合優先人工檢查。
- `helped`：這一段是不是另一個辨識器寫的。

## 換成別的辨識器

`helper` 可以是任何函式。它收一段 16 kHz、int16 的聲音，回傳文字：

```python
def my_helper(wave):
    return other_recognizer(wave, 16000)

asr.transcribe("a.wav", helper=my_helper)
```

它的編碼器要和 BlackBear-ASR 不同才有用。

## 限制

- 只支援臺灣國語（`language="zh"`），也不能和熱詞、草稿、JSON、自訂指令或即時字幕一起用。
- 比平常慢。實測 CPU 上 `joint=True` 的時間約是平常的 3 倍；`helper=` 還要加上第二個模型的時間和記憶體。
- 目前不支援 MLX 解碼器（`decoder="mlx"`）。
- 長錄音沒有單獨量過。程式會先切成 25 秒以內的段落，再逐段處理。
