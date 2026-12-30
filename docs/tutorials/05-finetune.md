# 第 5 步：用自己的錄音微調

這一步的目標：用你自己的「錄音＋逐字稿」，讓模型更適應你的領域，例如某種口音、某支麥克風、某類專有名詞。
整個流程是三支指令：**準備資料 → 訓練 → 評測**。每一支都在下面的實測裡跑過（LoRA 那一節除外）。

> 英文版：[05-finetune.en.md](05-finetune.en.md)

## 先看結果：一次實測

我們用公開的 Common Voice 臺灣華語（CC0）train 的 3,000 段（約 2.5 小時），只訓練聲學部分 2 個 epoch：

| | 微調前 | 微調後 |
|---|---:|---:|
| 同一批講者以外的開發集（229 段） | 5.21% | **4.66%** |
| README 用的 Common Voice 測試子集（前 200 段，沒有拿來訓練） | 8.45% | **7.16%** |
| 5 秒靜音 | （沒有語音） | （沒有語音） |

- 數字是錯誤率，越低越好；計分方式和 README 相同（`src/blackbear_ice/evaluation/scoring.py`）。
- 訓練加評測共約 7 分鐘，GPU 記憶體峰值 14.8 GB。
- 一般資料沒有退步，但這裡的訓練資料和測試資料是同一種錄音情境。換到別的領域，請一定要自己做「沒有退步」的檢查（第 6 節）。

## 你需要什麼

| 項目 | 需求 |
|---|---|
| GPU | NVIDIA GPU。只訓練聲學部分：16 GB 以上（12 GB 可加 `--max-batch-seconds 60`）；連語言模型一起訓練：32 GB 以上（見第 4 節的實測表） |
| 資料 | 至少幾百段、合計 1 小時以上的「錄音＋正確逐字稿」；每段 1 到 30 秒 |
| 環境 | 照[第 1 步](01-install.md)裝好，再加裝微調和評測需要的套件：`pip install -e ".[finetune,eval]"` |
| 硬碟 | 輸出資料夾約 5 GB |

Mac 目前不能訓練：訓練程式只在 NVIDIA GPU 上測過。微調好的模型可以拿到 Mac 上用（第 5 節）。

## 0. 先確認你真的需要微調

先試熱詞（[第 3 步](03-instructions.md)）。如果只是專有名詞寫錯，熱詞通常就夠了，不需要訓練。
下面這些情況才建議微調：

- 錄音環境很特別：電話、對講機、很吵的工廠。
- 口音或用詞和一般日常說話差很多。
- 你有至少一小時、品質好的「錄音＋逐字稿」。

## 1. 準備資料

`scripts/finetune.py` 讀的是 jsonl 檔，每行一段錄音：

```json
{"audio": "/data/clips/0001.wav", "text": "請幫我轉接到客服中心。", "language": "zh"}
{"audio": "/data/clips/0002.wav", "text": "今仔日天氣真好。", "language": "nan"}
```

- `audio`：音檔路徑。可以是絕對路徑，或相對於 jsonl 所在資料夾的路徑。wav、flac、mp3 都可以，取樣率不限（會自動轉成 16 kHz）。
- `text`：你希望模型輸出的樣子。要標點就加標點；臺語請寫成你要的字幕寫法（模型預設輸出中文字幕）。
- `language`：`zh`、`nan`、`auto`、`hak`、`en`、`ja`。
- `instruction`（可省略）：想讓這一筆用特定指令訓練時才填。

你不用手寫這個檔。`scripts/prepare_manifest.py` 會幫你產生，並先把會讓訓練中途停下的問題擋掉。它支援兩種輸入。

**A. 一個資料夾，每個音檔旁邊有同名的 .txt 逐字稿**

```text
my_clips/
  0001.wav   0001.txt
  0002.wav   0002.txt
```

```bash
python scripts/prepare_manifest.py --folder my_clips/ --language zh --out data/
```

如果子資料夾名稱就是講者（`my_clips/講者A/0001.wav`），加上 `--speaker-from-folder`。

**B. 一張表格（TSV 或 CSV），每列一段**

以 Common Voice 為例。從 [commonvoice.mozilla.org](https://commonvoice.mozilla.org/zh-TW/datasets) 下載臺灣華語（zh-TW），解壓後有 `train.tsv` 和 `clips/`：

```bash
python scripts/prepare_manifest.py --table cv/zh-TW/train.tsv --audio-root cv/zh-TW/clips \
    --audio-col path --text-col sentence --speaker-col client_id \
    --language zh --out data/ --limit 3000
```

實測輸出：

```text
train.jsonl: 2771 clips, 2.55 h
dev.jsonl:   229 clips, 0.19 h  (held out by speaker)
wrote data/train.jsonl and data/dev.jsonl
```

這支腳本做了什麼：

- **檢查每一段**：音檔存在且讀得到、長度 1 到 30 秒、逐字稿不是空的、沒有重複列出。被丟掉的段會依原因統計，印在 `dropped:` 那一行。
- **依講者切出開發集**（`dev.jsonl`）：同一位講者不會同時出現在訓練和開發集。為什麼要這樣做：同一個人的聲音模型已經聽過，開發集分數會看起來比實際好。沒有講者資訊時，改成隨機抽。
- 開發集預設占 5%，最多 200 段（`--dev-fraction`、`--max-dev`）。上面實測時是舊版切法，所以有 229 段；現在的版本不會超過上限。
- `--limit 3000`：只取 3,000 段，適合第一次先跑小規模。

**資料檢查清單：**

- 逐字稿真的和錄音一致。錯的逐字稿會把模型教壞，這是微調失敗最常見的原因。
- 你有權使用這些錄音來訓練。
- 超過 30 秒的錄音請先切段。自動切段還在進行中，見 [issue #5](https://github.com/OpenFormosa/blackbear-asr/issues/5)。

## 2. 先量微調前的分數

微調前先記下原模型在你的開發集上的錯誤率。之後才知道微調有沒有用。

```bash
python scripts/evaluate.py --model OpenFormosa/blackbear-asr --manifest data/dev.jsonl --out runs/dev-before.jsonl
```

```text
zh: error rate 5.21% on 229 clips
```

`--out` 會把每一段的參考答案和模型輸出寫下來，方便你逐句看模型錯在哪裡。

## 3. 開始訓練

建議先跑 30 步，確認環境、記憶體都沒問題（約 1 分鐘）：

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/smoke \
    --max-steps 30 --max-dev 50
```

沒問題就正式訓練：

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/my-blackbear-asr \
    --train-part acoustic --epochs 2 --eval-every 100
```

實測 log（2,771 段、2.5 小時）：

```text
{'encoder': 198330182, 'new': 32316980, 'lm': 0} trainable parameters
2771 clips, 2.54 h; 79 steps per epoch, 158 steps
step 0: dev error rate 4.72% (200 clips, before fine-tuning)
step 20/158 loss 1.0344 ctc 0.8332 ar 0.1536 93s
...
step 100: dev error rate 4.03% (200 clips)
  best so far, saved to runs/my-blackbear-asr
step 158: dev error rate 4.17% (200 clips)
peak GPU memory 14.8 GB
done: 158 steps in 392s; best dev error rate 4.03% (before fine-tuning 4.72%), model in runs/my-blackbear-asr
```

怎麼讀這份 log：

- `step 0`：訓練前先評一次開發集，當作比較基準。
- `ar`：語言模型寫出正確答案的損失。`ctc`：聲學編碼器自己認字的損失。兩者都應該往下走。
- `dev error rate`：每 `--eval-every` 步評一次開發集。**只有分數創新低時才存檔**，所以輸出資料夾裡永遠是最好的那一版。上面的例子在第 100 步最好，第 158 步變差，留下的是第 100 步。
- 訓練時開發集只評前 `--max-dev` 段（預設 200），所以這裡的 4.72% 和第 2 節 `evaluate.py` 評全部 229 段的 5.21% 不是同一組資料。比較前後請用同一支 `evaluate.py`。

損失的組成和原本訓練最後一個階段相同：語言模型的交叉熵＋0.3 倍 CTC＋0.1 倍錨點 CTC。

## 4. 選擇要訓練哪些部分、怎麼調參數

**訓練哪些部分（`--train-part`）**

| `--train-part` | 訓練什麼 | 可訓練參數 | GPU 記憶體峰值（實測） | 適合 |
|---|---|---:|---:|---|
| `acoustic`（預設） | 聲學編碼器、橋接層、聲學頭；語言模型凍結 | 2.3 億 | 14.8 GB（`--max-batch-seconds 60` 時 11.0 GB） | 新口音、新麥克風、噪音 |
| `all` | 再加上語言模型全部權重 | 13.5 億 | 27.6 GB | 新的用詞、新的輸出格式 |
| `lora` | 只訓練加在線性層旁邊的小矩陣（LoRA），原本的權重全部凍結 | 1,885 萬（預設設定） | 尚未實測 | 想要很小的輸出檔、同一個模型配多組微調 |

- 記憶體是用 Common Voice（每段多為 3 到 6 秒）測的。你的錄音越長，峰值會略高一些。
- 為什麼預設只訓練聲學部分：模型的弱點主要在「聽」（噪音、口音），不在「寫」。凍結語言模型也比較不會忘記原本的能力，例如加標點、照指令回答。
- 只訓練聲學部分時，輸出資料夾裡的語言模型權重直接複製原檔，不會改變。

**常用參數**

| 參數 | 預設 | 什麼時候改 |
|---|---|---|
| `--epochs` | 3 | 資料少於 1 小時可以用 3 到 5；資料多於 10 小時用 1 就夠。開發集分數開始上升代表過度擬合，就該少跑一點 |
| `--max-batch-seconds` | 120 | 每一步處理的錄音總秒數。記憶體不足就調小（60 約省 4 GB） |
| `--lr-encoder` | 1.5e-5 | 聲學編碼器學習率。分數完全不動可以加倍；分數變差先減半 |
| `--lr-new` | 5e-5 | 橋接層與聲學頭的學習率 |
| `--lr-lm` | 2.5e-6 | 語言模型學習率，只在 `--train-part all` 時用到。刻意設得很小，避免忘記原本的能力 |
| `--eval-every` | 200 | 每幾步評一次開發集。資料少時調小，才不會錯過最好的那一版 |
| `--max-dev` | 200 | 每次評幾段開發集。200 段約需 1 分鐘 |
| `--max-steps` | 無 | 只跑幾步就停，用來先確認環境 |
| `--check-pairs` | 20 | 訓練前用原模型轉寫幾段訓練資料；大部分對不上逐字稿就停下（常見原因是清單和音檔錯位）。原模型完全不會的語言用 `0` 關掉 |
| `--workers` | 1 | 用幾個行程讀音檔、轉取樣率。資料有幾萬段時建議 8 以上 |
| `--wave-cache` | 無 | 把讀好的音檔存在這個資料夾，下次直接讀（同一份清單才會用） |
| `--save-every` | 0 | 每幾步把目前狀態存到 `輸出資料夾/last`；中斷後加 `--resume` 從那裡接續 |
| `--max-skip-rate` | 0.05 | 最近 500 批裡被跳過的比例超過這個值就停下，不要白跑 |

預設學習率就是原本最後幾輪訓練用的值，學習率會先暖身 3%，再逐步降到 10%。

### 用 LoRA 微調

```bash
python scripts/finetune.py --model OpenFormosa/blackbear-asr \
    --train data/train.jsonl --dev data/dev.jsonl --out runs/my-lora \
    --train-part lora --lora-rank 16 --lora-alpha 32 --epochs 2 --eval-every 100
```

輸出資料夾只有兩個檔：`lora.safetensors`（預設設定約 75 MB）和 `lora_config.json`。後者記著基礎模型的位置，載入時程式會讀基礎模型，再把 LoRA 加進權重，所以轉寫速度和原模型一樣。`transcribe.py` 和 `evaluate.py` 直接給這個資料夾就能用：

```bash
python scripts/transcribe.py --model runs/my-lora test.wav
python scripts/evaluate.py --model runs/my-lora --manifest data/dev.jsonl
```

| 參數 | 預設 | 說明 |
|---|---|---|
| `--lora-rank` | 16 | 小矩陣的大小。越大能學的越多，參數量等比例增加 |
| `--lora-alpha` | 32 | 更新量會乘上 alpha ÷ rank |
| `--lora-targets` | `encoder,bridge,lm-attention,lm-mlp` | 要套用的層，用逗號分開：聲學編碼器、橋接層、語言模型的注意力、語言模型的 MLP。只想適應口音或麥克風，可以先試 `encoder,bridge` |
| `--lora-dropout` | 0.05 | 只在訓練時作用 |
| `--lr-lora` | 1e-4 | 常見的起始值，還沒有在這個模型上調過 |

- 語言模型的 Mamba 層和 CTC 頭不套用 LoRA。
- 這一節的指令不在本頁的 GPU 實測裡，目前只在 CPU 上用正式版權重確認流程能跑（訓練 1 步、存檔、載回、轉寫、評測）；合併只用極小的測試模型跑過。記憶體用量和錯誤率還沒有 GPU 實測。省下的主要是梯度和優化器狀態；聲音越長、批次越大，中間結果占的記憶體不會因為 LoRA 變少。
- 基礎模型是本機資料夾時，`lora_config.json` 會記下它的絕對路徑。搬動基礎模型或分享 LoRA 之前，請改 `base_model` 這一欄。
- 只載入你信任的 LoRA：`lora_config.json` 決定要載入哪個基礎模型，而基礎模型資料夾裡的程式碼會被執行。

需要完整的模型資料夾時（不想另外帶基礎模型、要在 Mac 上用 `--decoder mlx`，或要從這一版繼續微調），先合併：

```bash
python scripts/merge_lora.py runs/my-lora --out runs/my-lora-merged
```

## 5. 使用微調後的模型

輸出資料夾的格式和正式版相同（LoRA 的輸出見上一節），用法完全一樣：

```python
from blackbear_ice.api import BlackBearASR

asr = BlackBearASR.from_pretrained("runs/my-blackbear-asr")
print(asr.transcribe("test.wav"))
```

```bash
python scripts/transcribe.py --model runs/my-blackbear-asr test.wav
```

把資料夾複製到 Apple Silicon Mac 上，也可以用 MLX 加速（[第 6 步](06-apple-silicon.md)）：

```python
asr = BlackBearASR.from_pretrained("runs/my-blackbear-asr", decoder="mlx")
```

## 6. 確認沒有退步

微調可能讓模型在你的資料上變好，卻在其他地方變差。所以要兩邊都看：

```bash
# 你的資料：應該變好
python scripts/evaluate.py --model runs/my-blackbear-asr --manifest data/dev.jsonl
# 一般資料：不應該變差（例如另外準備一份 Common Voice 的 jsonl）
python scripts/evaluate.py --model OpenFormosa/blackbear-asr --manifest data/general.jsonl
python scripts/evaluate.py --model runs/my-blackbear-asr   --manifest data/general.jsonl
# 沒有人聲：應該仍然回答（沒有語音）
python -c "import numpy, soundfile; soundfile.write('silence.wav', numpy.zeros(80000), 16000)"
python scripts/transcribe.py --model runs/my-blackbear-asr silence.wav
```

如果一般資料變差很多：減少 `--epochs`、降低學習率，或在訓練資料裡混入一部分一般資料。

## 常見問題

- **記憶體不足**：先調小 `--max-batch-seconds`（例如 60），或改回 `--train-part acoustic`。程式遇到記憶體不足會先把那一批切成兩半重試（梯度相加，結果等同原本那一步），切到單段還放不下才跳過；log 會顯示切了幾批、跳過幾批。
- **錯誤率完全不降**：先確認逐字稿和錄音對得上，再確認 `language` 填對。也可以打開 `evaluate.py --out` 寫出的檔，逐句看錯在哪裡。
- **開發集分數先降後升**：過度擬合。程式已經自動保留最好的那一版；下次可以少跑幾個 epoch。
- **想用多張 GPU**：這支腳本只用一張 GPU。多張 GPU 訓練請參考原始訓練程式 `src/blackbear_ice/training/twtrain.py`。
- **想用 LoRA**：加 `--train-part lora`，見[第 4 節](#用-lora-微調)。
- **想分享微調好的模型**：模型以 Apache 2.0 授權，可以上傳到 Hugging Face。請在模型卡寫清楚用了什麼資料，並確認你有權分享。

## 沒有合適的 GPU？

只訓練聲學部分需要 16 GB 以上記憶體的 NVIDIA GPU，連語言模型一起訓練要 32 GB 以上。手邊沒有，或想把微調好的模型做成服務，可以找 [造序科技](https://zaoseq.com/) 合作。造序科技免費提供 BlackBear-ASR 線上試用的 GPU，也提供 GPU 算力與微調、部署的合作。合作方式與費用請直接洽詢造序科技。

回到 [README](../../README.md)
