<p align="center"><img src="assets/banner.png" alt="BlackBear-ASR 黑熊" width="100%"></p>

# BlackBear-ASR

BlackBear-ASR 是聽得懂臺灣國語和臺語的開源語音辨識模型，可以一邊聽一邊出字，也能照文字指示調整輸出。在 12 個系統的同場比較中，它是唯一國語、臺語都排進前三的模型。

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-0b6b50?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="https://huggingface.co/OpenFormosa/blackbear-asr"><img src="https://img.shields.io/badge/Hugging%20Face-model-154f83?style=flat-square" alt="Hugging Face"></a>
  <a href="https://huggingface.co/spaces/voidful/blackbear-asr-demo"><img src="https://img.shields.io/badge/demo-try%20it-c64332?style=flat-square" alt="Demo"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-64584c?style=flat-square" alt="Python 3.12 or later">
  <a href="https://discord.gg/N4YnrjjcW7"><img src="https://img.shields.io/badge/Discord-join-17120d?style=flat-square" alt="Discord"></a>
</p>

<p align="center"><b>繁體中文</b> · <a href="README.en.md">English</a></p>

<p align="center">
  <a href="https://huggingface.co/spaces/voidful/blackbear-asr-demo">線上試用</a> · <a href="https://huggingface.co/OpenFormosa/blackbear-asr">模型</a> · <a href="docs/">文件</a> · <a href="https://openformosa.com/community/">社群</a>
</p>

## 為什麼做這個

臺灣人講話常把國語、臺語和英文混在同一句，例如「這个 project 明仔載就愛交」。國語很強的模型多半聽不懂臺語，臺語專用的模型換到國語或夾英文又容易出錯。BlackBear-ASR 用一個模型處理兩種語言，並讓語言模型負責照指示寫字，所以加專有名詞、改稿、問問題都不需要另外訓練模型。黑熊是臺灣特有種，胸前的 V 字白毛是它的記號。

## 快速開始

1. 安裝：

   ```bash
   git clone https://github.com/OpenFormosa/blackbear-asr && cd blackbear-asr
   pip install -e .
   ```

2. 辨識一段錄音。第一次執行會從 Hugging Face 下載權重，需要先在模型頁填寫申請表，送出後自動核准：

   ```python
   from blackbear_ice.api import BlackBearASR
   asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")
   print(asr.transcribe("audio.wav"))
   ```

3. 畫面會印出含標點的逐字稿。如果錄音裡沒有人說話，會印出「（沒有語音）」。

## 安裝

| 項目 | 需求 |
| --- | --- |
| Python | 3.12 以上 |
| 作業系統 | Linux、macOS |
| 硬體 | NVIDIA GPU（建議），顯示卡記憶體 8 GB 以上即可。單段 30 秒內的錄音，推論峰值約 5.4 GB（bf16，批次 1 實測）；CPU 也能執行，但比較慢。微調需要更多，見[微調教學](docs/tutorials/05-finetune.md) |
| 磁碟 | 權重約 5.4 GB |

詳細步驟、離線安裝與常見問題見[安裝教學](docs/tutorials/01-install.md)。

## 使用範例

### 臺語寫成中文字幕

錄音是臺語時，指定 `language="nan"`。輸出是中文字幕，不是臺語漢字或臺羅。

```python
asr.transcribe("taigi.wav", language="nan")
```

### 先給專有名詞

會議、課堂或新聞常有人名和公司名。先給一份清單，罕見詞會寫得更對。

```python
asr.transcribe("news.wav", hotwords=["台積電", "輝達"])
```

### 幫別的辨識器改稿

已經有其他工具產生的逐字稿時，交給 BlackBear-ASR 對照聲音再修正一次。

```python
asr.transcribe("meeting.wav", draft="其他辨識器的輸出")
```

### 即時字幕

每 0.64 秒更新一次。`committed` 是已確定的文字，錄音進行中不會再改；錄音結束時，`final` 是整段重新辨識的結果。

```python
for event in asr.stream("talk.wav"):
    print(event["committed"], "|", event["partial"])
```

### 多花一點時間，換更少的錯字

`joint=True` 讓語言模型和 CTC 頭一起選句子。`helper` 會在模型沒把握時，再問另一個開源辨識器 Qwen3-ASR。兩個都預設關閉，做法、數字和限制見[聯合解碼教學](docs/tutorials/08-joint-decoding.md)。

```python
asr.transcribe("a.wav", joint=True)
```

### 問錄音一個問題

```python
asr.ask("class.wav", "這段音訊有沒有提到「老師」？")
```

也可以要求不加標點（`punctuation=False`）或輸出 JSON（`json_output=True`）。完整說明見[指令教學](docs/tutorials/03-instructions.md)。

## 效果

<p align="center"><img src="assets/results-zh.png" alt="國語與臺語錯誤率比較" width="100%"></p>

| 測試 | 條件 | BlackBear-ASR ↓ | 12 個系統中 |
| --- | --- | ---: | --- |
| 臺灣國語 | 自建測試集，1,000 句 | **5.28** | 第 3 |
| 臺語寫成中文 | 自建測試集，1,000 句 | **15.62** | 第 3 |
| 大學課程，國語夾英文 | ML2021，1,000 句 | **8.82** | 第 2 |
| 臺語夾英文 | 429 句 | **19.16** | 第 1（第 2 名 44.01） |
| 沒有人說話時不寫字（↑） | 480 段環境音 | **100 %** | 第 1（第 2 名 83.1 %） |
| 朗讀國語 | Common Voice zh-TW，1,000 句 | 9.17 | 第 8 |
| 朗讀國語 | FormosaSpeech，178 句 | 11.85 | 第 9 |

**怎麼讀這些數字：** 錯誤率是每 100 個字錯幾個。臺灣國語 5.28 的意思是，每 100 個字大約錯 5 個。

所有系統用同一批錄音和同一套計分方式比較。自建測試集的錄音沒有出現在訓練資料中，它的參考答案經其他辨識器交叉核對，對參與核對的系統（Qwen3-ASR、Breeze-ASR）較有利。更多結果見[模型卡](https://huggingface.co/OpenFormosa/blackbear-asr)與[使用報告](docs/USAGE_REPORT.md)。

## 文件

- [1. 安裝](docs/tutorials/01-install.md)
- [2. 轉寫國語與臺語](docs/tutorials/02-transcribe.md)
- [3. 用指令控制輸出](docs/tutorials/03-instructions.md)
- [4. 即時字幕與批次處理](docs/tutorials/04-streaming.md)
- [5. 用自己的錄音微調（準備資料、訓練、評測，附實測）](docs/tutorials/05-finetune.md)
- [6. 在 Apple Silicon Mac 上加速（MLX）](docs/tutorials/06-apple-silicon.md)
- [8. 聯合解碼：沒把握時再問另一個辨識器](docs/tutorials/08-joint-decoding.md)
- [使用報告：給一般讀者的說明](docs/USAGE_REPORT.md)

## 限制

- 很吵的環境：噪音和人聲一樣大時，錯誤率從 5.20 升到 14.31（自建國語，300 句），退步比所有對照系統都多。
- 朗讀式國語不如目前最好的系統，差距約 5 到 6。
- 整句英語、日語（錯誤率 49.03、44.42）與客語（55.91）目前不能用。
- 兩人同時講話時，第二位的錯誤明顯較多。
- 臺語的輸出是中文字幕，需要臺語漢字或臺羅時請另外轉換。
- 醫療、法律、新聞等需要高度準確的場合，一定要人工校對。

## 參與貢獻

OpenFormosa 是社群專案，每個人都可以是貢獻者。

- 討論與提問：[Discord](https://discord.gg/N4YnrjjcW7) 或 [社群頁](https://openformosa.com/community/)
- 回報問題或提議功能：[Issues](../../issues)。回報辨識錯誤時，請描述錄音類型和期望輸出，不要上傳含個資的錄音。
- 送出修改：請先讀 [CONTRIBUTING.md](CONTRIBUTING.md)
- 一般聯絡：<hello@openformosa.com>
- 安全問題：<security@openformosa.com>（請不要公開發 issue）
- 行為準則：[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)，回報請寄 <conduct@openformosa.com>

## 授權

本 repository 的程式碼與文件以 [Apache License 2.0](LICENSE) 釋出，© 2026 OpenFormosa contributors。

模型權重同樣以 Apache License 2.0 釋出。

`third_party/mamba_ssm_triton` 的程式碼不在此授權範圍內，依其原始條款（Apache License 2.0）使用，詳見 [NOTICE](NOTICE)。

## 致謝

致謝請見 [OpenFormosa 官網致謝區](https://openformosa.com/community/#thanks)。

## 引用

```bibtex
@misc{openformosablackbearasr2026,
  title  = {{BlackBear-ASR}: Streaming Speech Recognition for Taiwanese Mandarin and Taiwanese},
  author = {{OpenFormosa contributors}},
  year   = {2026},
  url    = {https://github.com/OpenFormosa/blackbear-asr}
}
```
