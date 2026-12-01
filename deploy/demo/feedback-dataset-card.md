---
pretty_name: BlackBear-ASR 使用者修正
language:
  - zh
  - nan
task_categories:
  - automatic-speech-recognition
---

# BlackBear-ASR 使用者修正（私有）

這個資料集收集 [線上試用](https://asr.openformosa.com/) 的使用者修正。使用者覺得辨識結果不對時，可以改好文字送出，也可以自己勾選附上那段錄音。我們用它找出模型常錯的地方，並用來訓練和評估下一版 BlackBear-ASR。

**這個資料集不公開，也不會把原始錄音公開。** 只有 OpenFormosa 的維護者能讀取。

## 內容

每筆修正是 `data/年-月/代碼.json`。使用者勾選附上錄音時，同一個資料夾還有 `代碼.wav`（16 kHz、單聲道、16-bit）。

| 欄位 | 內容 |
| --- | --- |
| `id` | 回報代碼，例如 `5842-C55B` |
| `time` | 送出時間（UTC，只到分鐘） |
| `model` | 產生結果的模型 |
| `language` | 使用者選的語言：`zh`（國語）、`nan`（臺語）、`auto`（不確定） |
| `hotwords` | 使用者先給的專有名詞 |
| `model_text` | 模型的辨識結果 |
| `corrected_text` | 使用者改好的文字 |
| `audio` | 錄音檔名；沒附錄音時是 `null` |
| `audio_seconds` | 錄音長度（秒） |
| `consent` | 使用者勾選時看到的同意文字版本（日期）；沒附錄音時是 `null` |

紀錄裡沒有 IP、帳號、裝置或任何能找到使用者的欄位。

## 同意文字（版本 2026-12-01）

送出前，網頁上寫著：

> 會送出：原本的辨識結果、你改好的文字、語言和專有名詞設定。不記錄 IP。請先刪掉電話、地址這類個資。
>
> ☐ 也附上這段錄音，讓模型學得更快
>
> 勾選代表這是你的聲音，或錄音裡說話的人都同意提供。錄音只用來訓練和評估 BlackBear-ASR，不會公開原始音檔。不勾選就只送文字。

## 使用規則

- 只能用來訓練、評估和分析 BlackBear-ASR 系列模型。
- 不得公開或轉給第三方原始錄音，也不得把整份資料集公開。
- 統計數字和錯誤類型可以寫進技術報告；引用單筆文字前，先確認裡面沒有個資。
- 看到個資或明顯不是自願提供的內容（例如偷錄的私人對話），直接刪除。

## 撤回

使用者把回報代碼寄到 hello@openformosa.com。處理方式：

```python
from huggingface_hub import HfApi
api = HfApi()
repo = "OpenFormosa/blackbear-asr-feedback"
for f in api.list_repo_files(repo, repo_type="dataset"):
    if "/5842-C55B." in f:          # 換成使用者的代碼
        api.delete_file(f, repo, repo_type="dataset", commit_message="Withdraw 5842-C55B")
api.super_squash_history(repo, repo_type="dataset")   # 清掉 git 歷史，才算真的刪除
```

刪除後回信告知使用者。
