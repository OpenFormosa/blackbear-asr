# 熱詞報告：整場共用清單時，哪些段落寫出了沒說的詞

[English below](#hotword-report-english)

`scripts/hotword_report.py` 只讀文字，不跑模型、不讀音檔。給它每段的輸出和一份熱詞清單，它會算：

- **召回**：清單裡的詞，說了幾次、寫對幾次。
- **誤插**：清單裡的詞，寫出來的次數比說的多幾次；有誤插的段落有幾段、是哪幾段。

計算的是「次數」而不是「有沒有出現」，所以「說了一次、寫成兩次」也會算到（#11 裡「石腦油也好」那種情況）。

這裡的三個檔都是合成的句子，可以直接跑：

```bash
python scripts/hotword_report.py examples/hotword_report/segments.jsonl --hotwords examples/hotword_report/hotwords.json --markdown report.md
python scripts/hotword_report.py examples/hotword_report/segments_no_reference.jsonl --hotwords examples/hotword_report/hotwords.json
python scripts/hotword_report.py --check examples/hotword_report/hotwords.json
```

## 輸入

`segments.jsonl` 每行一段：

| 欄位 | 說明 |
| --- | --- |
| `id` | 段落代號 |
| `hypothesis` | 給了熱詞之後的輸出 |
| `reference` | 人工聽打的標準答案（有的話） |
| `comparisons` | 沒有標準答案時，用其他輸出對照，例如 `{"no_hotwords": "...", "other_asr": "..."}` |
| `hotwords` | （選填）這一段自己的清單，會蓋過 `--hotwords` |

`hotwords.json` 可以是整場共用一份（`["國喬", "QoQ"]`），也可以每段一份（`{"0001": [...], "0002": [...]}`，和 `BlackBearASR.segments(hotwords=...)` 接受的格式相同）。

## 比對規則

兩邊都先做 NFKC（全形轉半形）、簡轉繁（OpenCC s2tw）、「臺」視同「台」、英文不分大小寫。
英文或數字開頭／結尾的詞要有字界：`ROE` 不會算進 `PROBE`、`15` 不會算進 `150`、`QA` 不會算進 `Q&A`。
中文沒有字界，所以 `胃鏡` 會算進 `胃鏡檢查`；`--check` 會提醒這種一個詞包含另一個詞的清單。

## 沒有標準答案時

用 `comparisons` 代替標準答案時，某個詞「說了幾次」取所有對照裡寫最多的那一份。這時的標記意思是「沒有任何對照寫出這個詞」，**不等於沒說**：熱詞幫忙寫對、而對照全都寫錯的段落也會被標記（範例裡的 `s02`）。標記出來的段落要逐段讀過，才能算成誤插。

## 可以貼到 issue

報告只有段落代號、清單裡的詞和次數，不含任何段落文字，可以直接貼到 issue。請不要附上音檔或逐字稿（見 [CONTRIBUTING](../../CONTRIBUTING.md)）。

---

## Hotword report (English)

`scripts/hotword_report.py` reads text only. Given each segment's output and a hotword list, it reports recall (listed words said and written) and insertions (listed words written more often than said), and which segments have an insertion. It counts occurrences, not presence, so a word said once and written twice is caught.

Input rows hold `id`, `hypothesis`, and either `reference` or `comparisons` (outputs of other systems, or of the same system without hotwords). Both sides are normalized with NFKC, OpenCC s2tw, '臺' as '台', and lower case; Latin and digit terms need a word boundary. Without a reference, a flag means "no comparison wrote this word here", not "it was not said": read every flagged segment before counting it. The report holds segment ids, listed words and counts only, never segment text, so it can be pasted into an issue.
