# Common Voice zh-TW 評測

[English below](#common-voice-zh-tw-english)

用公開、CC0 授權的 Common Voice zh-TW 測試集，重跑 README「朗讀國語」那一列（Common Voice 22 zh-TW，1,000 句）。
挑句子、計分都和 README 的數字用同一套程式。

## 步驟

1. **下載** Common Voice 的 zh-TW 語料（建議用 22.0，和 README 相同），解壓縮。要用的是裡面的 `zh-TW` 資料夾，
   有 `test.tsv`、`clips/`，新版還有 `clip_durations.tsv`。下載要在 Common Voice 官方頁面同意使用條款。
   **音檔與句子都不要提交到 repo。**

2. **挑句子，寫出 manifest**（不會複製音檔，manifest 直接指向 `clips/`）：

   ```bash
   python eval/common_voice/prepare.py --cv-dir <下載位置>/cv-corpus-22.0-.../zh-TW --out runs/cv-test-1000.jsonl
   ```

   規則（`select_clips()`，和 README 相同）：把 `test.tsv` 的 `path` 欄依 `sha256("11" + path)` 排序，取前 1,000 句；
   再去掉句子是空的、找不到音檔、長度不在 0.3 到 32.5 秒的。去掉的句子會依原因列出數量。
   `--limit 0` 用整個測試集。

3. **轉寫並計分**：

   ```bash
   pip install -e ".[eval]"
   python scripts/evaluate.py --model OpenFormosa/blackbear-asr --manifest runs/cv-test-1000.jsonl --out runs/cv-test-1000.out.jsonl
   ```

4. **（選用）重新計分、看錯最多的句子**，不用再跑模型；其他辨識系統的輸出整理成同樣格式，也能用同一套規則計分：

   ```bash
   python eval/common_voice/score.py runs/cv-test-1000.out.jsonl --worst 20
   ```

## 文字正規化

計分前，標準答案與辨識結果都經過 [`scoring.py`](../../src/blackbear_ice/evaluation/scoring.py) 的 `units()`：

| 步驟 | 例子 |
| --- | --- |
| Unicode NFKC：全形轉半形 | `ＡＢＣ１２` → `ABC12` |
| 英文字母和數字之間的連字號改成空白 | `GPT-4` → `GPT 4`（不是負四） |
| 阿拉伯數字讀成中文（cn2an） | `23` → `二十三` |
| 簡轉繁（OpenCC s2tw） | `这里` → `這裡` |
| 英文轉小寫 | `iPhone` → `iphone` |
| 去掉標點、符號、空白；中文逐字、其他文字整個詞算一個單位 | `我用iPhone 15。` → `我 用 iphone 十 五` |

錯誤率＝所有句子的編輯距離總和 ÷ 標準答案的單位總數。辨識結果先經過重複迴圈保護（`collapse()`：同一段內容不間斷地重複很多次只留一次），README 的數字都有套用；`score.py` 也會印出不套用時的數字。

## 回報結果

請在 PR 或 issue 寫上：Common Voice 版本、`prepare.py` 印出的句數與時數、commit、模型版本、硬體與套件版本、錯誤率。
只貼數字與錯最多的句子編號，不要貼音檔。

---

## Common Voice zh-TW (English)

Re-runs the README "read Mandarin" row (Common Voice 22 zh-TW test split, 1,000 clips) with the same clip selection and scoring as the reported number.

1. Download the zh-TW folder of a Common Voice release (CC0; accept the terms on the official Common Voice page). Do not commit audio or sentences.
2. `python eval/common_voice/prepare.py --cv-dir <release>/zh-TW --out runs/cv-test-1000.jsonl` picks clips with `select_clips()` (sha256 order with seed 11, first 1,000), then drops empty sentences, missing files and clips outside 0.3–32.5 s, and reports each drop by reason. `--limit 0` keeps the whole test split.
3. `python scripts/evaluate.py --model OpenFormosa/blackbear-asr --manifest runs/cv-test-1000.jsonl --out runs/cv-test-1000.out.jsonl`
4. Optional: `python eval/common_voice/score.py runs/cv-test-1000.out.jsonl --worst 20` re-scores saved hypotheses (from any system) without the model.

Normalization is `units()` in `scoring.py`: NFKC, letter-hyphen-digit split, numbers read out in Chinese, OpenCC s2tw, lower case, punctuation dropped; Han characters count one by one, other words whole. The loop guard (`collapse()`) is applied as in the README numbers; `score.py` also prints the rate without it.
