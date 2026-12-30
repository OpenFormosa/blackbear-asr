# 第 7 步：醫療熱詞評測範例

這一步示範如何用一小組**全新合成的文字案例**，分別量測醫療熱詞的
「寫對比例」與「沒說卻被寫出來的比例」。範例不含錄音、真實病患資料
或任何機構的內部詞表，只用來檢查評測流程與輸出格式。

> 醫療場景需要高度準確。熱詞能幫助專有名詞拼寫，但不能取代人工校對；
> 劑量、次數、日期等數字尤其應另外核對，不要只靠熱詞清單。

## 案例格式

範例在 [`examples/medical_hotwords/synthetic_cases.jsonl`](../../examples/medical_hotwords/synthetic_cases.jsonl)，
每一行是一筆 JSON：

```json
{"id": "med-001", "reference": "這次先安排胃鏡檢查，檢查前需要空腹。", "hotwords": ["胃鏡"], "distractor_hotwords": ["大腸鏡"]}
```

- `reference`：合成的參考句。
- `hotwords`：參考句中真的出現、希望模型寫對的詞。
- `distractor_hotwords`：參考句中沒有出現的干擾詞；如果預測寫出它，
  就計為一次誤插（false insertion）。

干擾詞建議選發音或語意相近、但本段沒有說的詞，例如「胃鏡／大腸鏡」
「血壓／血糖」。只量測熱詞寫對比例，會看不見清單造成的誤插。

## 產生預測

先準備自己的錄音與參考文字，再用同一批錄音跑兩組設定：

```python
from blackbear_ice.api import BlackBearASR

asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")

without_hotwords = asr.transcribe("clinic-example.wav")
with_hotwords = asr.transcribe(
    "clinic-example.wav",
    hotwords=["胃鏡"],
)
```

建議遵守[第 3 步](03-instructions.md)的熱詞建議：

- 一段只給該段可能出現的 1 到 7 個詞，不要整場共用一份長清單。
- 不要把劑量、年齡、金額或日期放進熱詞清單。
- 中文與英文寫法都可能出現時，分別評估，不要假設兩者等價。
- 有熱詞與沒熱詞的結果衝突時，保留兩份輸出供人工判讀。

把每筆預測寫成 JSONL：

```json
{"id": "med-001", "prediction": "這次先安排胃鏡檢查，檢查前需要空腹。"}
```

## 計算指標

```bash
python scripts/evaluate_hotwords.py \
  examples/medical_hotwords/synthetic_cases.jsonl \
  predictions.jsonl
```

腳本只讀文字、不跑模型，輸出：

- `hotword_recall`：真的出現的熱詞中，被預測寫出的比例。
- `false_insertion_rate`：干擾詞中，被預測寫出的比例。
- `details`：逐筆列出寫對、漏掉與誤插的詞，方便人工檢查。

比對規則與 [`scripts/hotword_report.py`](../../scripts/hotword_report.py) 相同（都用 `count()`）：
簡繁、全半形、大小寫、「臺／台」的差異不影響比對；英文或數字開頭、結尾的詞要有字界，
例如 `ROE` 不算進 `PROBE`。中文沒有字界，所以「甲狀腺」會算進「副甲狀腺」。
每個詞只看有沒有寫出，不計次數；要抓「說一次、寫兩次」，請用
[`hotword_report.py`](../../examples/hotword_report/README.md)。

兩個指標要一起看。清單變長可能提高 `hotword_recall`，同時也可能提高
`false_insertion_rate`；只報告其中一個，會低估整場共用清單的風險
（見 [issue #11](https://github.com/OpenFormosa/blackbear-asr/issues/11)）。

## 建議的對照表

| 設定 | 熱詞清單 | hotword_recall | false_insertion_rate | 備註 |
| --- | --- | ---: | ---: | --- |
| A | 不給熱詞 |  |  | 基準 |
| B | 每段 1–3 個真詞 |  |  |  |
| C | 每段真詞＋相近干擾詞 |  |  | 檢查誤插 |
| D | 整場共用一份清單 |  |  | 檢查長清單風險 |

報告結果時，請同時寫明錄音來源與授權、切段方式、模型版本、語言設定、
熱詞清單長度，以及參考文字如何產生。不要上傳含個資或未取得同意的錄音；
依 [CONTRIBUTING.md](../../CONTRIBUTING.md)，回報錯誤時以文字描述為主。
