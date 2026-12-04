# 第 6 步：在 Apple Silicon Mac 上加速（MLX）

這一步的目標：在 M 系列晶片的 Mac 上，把 BlackBear-ASR 跑到每句不到半秒。

## 為什麼要另外處理

BlackBear-ASR 的時間幾乎都花在 Barbet 語言模型逐字寫出文字：聲學編碼器（2.2 億參數）只要幾十毫秒，Barbet（11 億參數）每寫一個 token 都要整個跑一次。
PyTorch 在 Mac 上可以用 MPS（Apple GPU），但逐 token 解碼的額外開銷大。
`decoder="mlx"` 改用 Apple 的 [MLX](https://github.com/ml-explore/mlx) 執行 Barbet，聲學編碼器仍然用 PyTorch（預設放在 MPS）。
長時間常駐的程序（伺服器）若連編碼器也要離開 PyTorch MPS，見[第 5 節](#5-編碼器也用-mlx長時間常駐伺服器)。

## 1. 安裝 MLX

照[第 1 步](01-install.md)裝好環境後，再加裝 MLX：

```bash
pip install -e ".[mlx]"        # 或 pip install mlx
```

MLX 只支援 Apple Silicon（M1 以後）的 macOS。

## 2. 使用

```python
from blackbear_ice.api import BlackBearASR

asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr", decoder="mlx")
print(asr.transcribe("meeting.wav"))
```

指令列：

```bash
python scripts/transcribe.py --decoder mlx meeting.wav
```

`transcribe`、`ask`、`stream` 的用法都不變，只是解碼改在 MLX 上執行。

## 3. 選精度

| 參數 | 說明 |
|---|---|
| `mlx_quantize=8`（預設） | 線性層用 8 位元量化，激活值用 bfloat16。在下面的測試裡輸出跟 PyTorch 完全相同 |
| `mlx_quantize=None` | 不量化，權重與激活值都用 bfloat16 |
| `mlx_quantize=4` | 4 位元量化，最快、最省記憶體，但偶爾會有用字差異（例如「三點」寫成「3點」） |
| `mlx_dtype="float32"` | 權重與激活值用 float32，最接近 PyTorch 參考實作，記憶體用量約兩倍 |

```python
asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr", decoder="mlx", mlx_quantize=None)
```

改用 MLX 解碼時，PyTorch 那份 Barbet 的解碼層會被釋放（只保留編碼器需要的詞向量表），所以記憶體不會多一份。

## 4. 實測

用 macOS 內建的臺灣中文語音（`say`）合成 10 句、每句約 4.6 秒的國語，以 `scripts/bench_mlx.py` 量測（每句中位數）。

**Mac mini（M4，16 GB）：**

| 解碼器 | 編碼器 | 解碼 | 與 PyTorch 輸出相同 |
|---|---:|---:|---:|
| PyTorch fp32（MPS） | 100 ms | 971 ms | 參考 |
| MLX bfloat16 | 65 ms | 492 ms | 10／10 |
| MLX bfloat16＋int8（預設） | 51 ms | 361 ms | 10／10 |
| MLX bfloat16＋int4 | 49 ms | 383 ms | 8／10 |

**Mac Studio（M5 Max，128 GB）：**

| 解碼器 | 編碼器 | 解碼 | 與 PyTorch 輸出相同 |
|---|---:|---:|---:|
| PyTorch fp32（MPS） | 98 ms | 319 ms | 參考 |
| MLX bfloat16 | 35 ms | 125 ms | 10／10 |
| MLX bfloat16＋int8（預設） | 36 ms | 105 ms | 10／10 |
| MLX bfloat16＋int4 | 32 ms | 90 ms | 8／10 |

```bash
python scripts/bench_mlx.py a.wav b.wav c.wav     # 用你自己的錄音重跑
```

數字會因機器、錄音長度與內容而不同；用字差異請以你自己的資料確認。

## 5. 編碼器也用 MLX（長時間常駐／伺服器）

第 1–4 節只換了解碼器，聲學編碼器仍在 PyTorch 的 MPS 上跑。MPS 有一個問題：**每遇到一種沒看過的音訊長度，就多保留一份 GPU 記憶體，而且不會釋放**（`torch.mps.empty_cache()` 也收不回來）。
一次只轉寫幾個檔案的指令列不受影響；但長時間常駐的程式（例如伺服器，每段錄音長度都不同）會一路長大。下面是隨機長度（1.5～27 秒）連續辨識 120 次的實測：每次多約 100 MB，120 次後程序從 6.6 GB 長到 20.7 GB。

MPS 遇到沒看過的長度時也明顯變慢。實際使用時每段錄音的長度幾乎都不同，正好是這種情況。

`encoder="mlx"` 把編碼器也搬到 MLX，這條路徑完全不碰 PyTorch MPS，帶來兩個好處（實測數字見下方「實測」）：

- **記憶體不再增長：** 同樣連續辨識 120 次，維持在約 4 GB（MPS 編碼器長到 20.7 GB）。
- **新長度時更快：** 編碼器 160 → 34 ms（約 4.7 倍），`transcribe()` 整體 667 → 432 ms（約 1.5 倍）。同一長度重複出現時兩者差不多（27 秒固定長度時 MLX 略慢，64 對 61 ms）。

```python
asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr", decoder="mlx", encoder="mlx")
print(asr.transcribe("meeting.wav"))
```

```bash
python scripts/transcribe.py --decoder mlx --encoder mlx meeting.wav
```

`transcribe`（含 `language`、`hotwords`、`draft`）、`ask`、`stream` 的用法都不變。

### 它怎麼做

- 對數梅爾頻譜（重取樣、FFT、mel、正規化）仍用 PyTorch，在 CPU 上算，用的就是 `training/batched.py` 的 `BatchedFrontend`，所以特徵與 PyTorch CPU 編碼器位元相同；27 秒的錄音約 4 ms。
- 編碼器網路與 bridge 用 MLX 執行，全程 float32，與 PyTorch CPU float32 的相對誤差約 1e-6。
- 指令條件器（InstructionConditioner）仍由 PyTorch 計算，每種任務在載入時算一次、快取起來。
- `encoder="mlx"` 時 PyTorch 那一側留在 CPU，不放上 MPS；載入後 PyTorch 的編碼器與 Barbet 詞向量表會釋放。載入並辨識一次之後，程序約 3.5 GB（預設的 MPS 編碼器是 5.4 GB）。
- 每次編碼結束會呼叫 `mx.clear_cache()`。MLX 會把釋放的緩衝區留著重用，長度總是不同時它們幾乎都用不上，快取會一直長大（下面不設上限的對照實驗，120 次後 13.6 GB）；每次編碼後歸還就不會累積。

### 需要 `decoder="mlx"`

`encoder="mlx"` 必須搭配 `decoder="mlx"`，否則會丟出 `ValueError`。MLX 編碼器只在 Apple Silicon 上有意義；那裡 PyTorch 解碼器比 MLX 慢好幾倍，沒有理由這樣搭配。同樣地，`encoder="mlx"` 不能指定 `device="mps"`／`"cuda"`（留空或 `"cpu"`）。

### 什麼時候該用

| 情況 | 建議 |
|---|---|
| 長時間常駐、輸入長度各異（伺服器、背景服務、`stream()` 反覆重編碼） | `encoder="mlx"` |
| 偶爾跑一次的指令列／腳本 | 預設就好，不用換 |
| 需要 PyTorch 的編碼器本身（微調、取 CTC 輸出、`asr.core.encode()`） | 預設（`encoder="torch"`） |

### 實測

以下在 Mac（M4 Max，64 GB），macOS 27，PyTorch 2.11.0、MLX 0.32.5 上量測，解碼器都是 MLX（bfloat16＋int8）。

**記憶體**（`python scripts/bench_mlx_memory.py`：用 `say` 合成約 50 秒的國語，隨機切出 1.5～27 秒的片段連續辨識 120 次，120 種不同長度；MLX 緩衝區快取上限 2 GiB。數字是程序的 `phys_footprint`，即活動監視器的「記憶體」，單位 MB）：

| 已辨識次數 | PyTorch MPS 編碼器 | MLX 編碼器 |
|---:|---:|---:|
| 載入後 | 6,599 | 5,520 |
| 20 | 10,258 | 4,013 |
| 40 | 12,286 | 3,713 |
| 60 | 14,703 | 4,058 |
| 80 | 16,522 | 3,724 |
| 100 | 18,528 | 4,106 |
| 120 | 20,676 | 4,071 |
| 趨勢（第 40 次起） | +103 MB／次 | 持平 |

- MLX 編碼器連續辨識 400 次（399 種長度）：3.8～4.1 GB，趨勢 -1 MB／次。
- 對照：同一段 6 秒長度連續辨識 120 次（`--fixed-seconds 6`），PyTorch MPS 編碼器也持平在 6,735 MB。增長來自「新的長度」，不是辨識次數。
- 不設 MLX 快取上限（`--mlx-cache-gb 0`）時，PyTorch MPS 編碼器 120 次後是 32.2 GB（其中 MLX 緩衝區 13.6 GB，`decoder="mlx"` 本身就會這樣；PyTorch 編碼器的路徑上要自己用 `mx.set_cache_limit()` 限制），MLX 編碼器仍是 4.1 GB。

**速度**（中位數，毫秒；「新長度」是 40 段隨機 1.5～27 秒、每段都是程序沒見過的長度；「固定」是同一段重複）：

| 項目 | PyTorch MPS | MLX |
|---|---:|---:|
| 編碼器，新長度 | 160 | 34 |
| `transcribe()` 整體，新長度 | 667 | 432 |
| 編碼器，固定 0.8 秒 | 28 | 16 |
| 編碼器，固定 4 秒 | 40 | 21 |
| 編碼器，固定 27 秒 | 61 | 64 |
| `transcribe()`，固定 4 秒 | 145 | 141 |
| `transcribe()`，固定 27 秒 | 883 | 911 |

PyTorch MPS 遇到沒見過的長度時明顯變慢（編碼器 160 ms，同一長度重複時 4 秒的錄音只要 40 ms）；長度重複出現時兩者差不多，27 秒的錄音 MLX 並沒有比較快。

用 `scripts/bench_mlx.py` 對 20 句 Meijia 語音（每句約 4.4 秒）的結果：

| 解碼器／編碼器 | 編碼器 | 解碼 | 與 PyTorch 輸出相同 |
|---|---:|---:|---:|
| PyTorch fp32（MPS） | 133 ms | 556 ms | 參考 |
| MLX int8 解碼器＋PyTorch MPS 編碼器 | 39 ms | 124 ms | 19／20 |
| MLX int8 解碼器＋MLX 編碼器 | 24 ms | 124 ms | 19／20 |

每一列各有一句不同：MPS 編碼器那列是句尾的句號（「走一萬步」），MLX 編碼器那列是「二十六度」與「26度」的寫法。這裡的參考本身用的就是 PyTorch MPS 編碼器，所以 MPS 編碼器天然較接近它（不量化的 bfloat16 解碼器：MPS 編碼器 20／20，MLX 編碼器 19／20，差在「五月」與「5月」）；與 PyTorch CPU 編碼器比較的結果見下面「文字」。

**數值**（MLX 編碼器 vs PyTorch CPU float32；絕對誤差＝最大絕對差，相對誤差＝絕對誤差除以參考值的最大絕對值；括號內是 PyTorch MPS 對 CPU 的差距，作為「同一個模型換一種 float32 實作」的自然量級）：

| 長度 | h12 絕對 | h12 相對 | bridge 輸出相對 |
|---|---:|---:|---:|
| 0.3 秒 | 9.5e-6 | 8.3e-7（MPS 2.4e-4） | 7.1e-7（MPS 2.5e-4） |
| 0.9 秒 | 8.6e-6 | 7.7e-7（MPS 3.4e-4） | 7.2e-7（MPS 1.8e-4） |
| 4 秒 | 1.1e-5 | 8.8e-7（MPS 1.2e-3） | 1.3e-6（MPS 1.6e-3） |
| 27 秒 | 1.6e-5 | 1.3e-6（MPS 1.5e-3） | 6.1e-6（MPS 3.5e-3） |
| 60 秒 | 2.0e-5 | 1.8e-6（MPS 1.4e-3） | 2.6e-6（MPS 1.9e-3） |
| 120 秒 | 2.1e-4 | 1.9e-5（MPS 1.6e-2） | 1.0e-5（MPS 8.2e-3） |

12 種任務（`asr_zh`、`asr_nan`、`describe` ……）在 4 秒音訊上的 bridge 輸出相對誤差都在 1e-6 以下。`tests/test_mlx_encoder.py` 用隨機權重的小模型檢查同樣的對齊（不需要下載權重）。

**文字**（解碼器都是 MLX，只換編碼器；括號是與 PyTorch CPU 編碼器輸出逐字相同的句數）：

| 測試 | PyTorch MPS | MLX |
|---|---:|---:|
| 20 句 Meijia 語音，一般轉寫 | 18／20 | 20／20 |
| 同上，11 種用法（`language` 六種、`hotwords`、`draft`、不加標點＋JSON、兩種 `ask`）共 220 次 | 216／220 | 217／220 |
| 10 句其他語音（Flo、Eddy、Sandy ……），一般轉寫 | 10／10 | 10／10 |
| 同上，11 種用法共 110 次 | 92／110 | 90／110 |
| 把上面 10 句其他語音串接後，隨機切 60 段（2～15 秒，常切在字中間） | 38／60 | 42／60 |

不同的地方都是模型在兩種寫法之間猶豫的情況（「26度」或「二十六度」、句尾有沒有句號、聽不清楚的字），兩種編碼器各有高低，沒有哪一邊比較準。原因是解碼器會把 embedding 轉成 bfloat16，編碼器輸出的極小差異偶爾會改變一個字。MLX 編碼器在數值上比 MPS 更接近 PyTorch CPU（1e-6 對 1e-3），但文字上不保證逐字相同。其他語音（Flo、Eddy 等）念的國語，模型大多聽不出原句（8 句裡幾乎沒有一句對），這組只用來壓力測試。

重現：

```bash
python scripts/bench_mlx_memory.py                               # 記憶體，兩種編碼器各跑一次（約 8 分鐘）
python scripts/bench_mlx_memory.py --encoder mlx --runs 400      # 只跑 MLX
python scripts/bench_mlx_memory.py --encoder torch --fixed-seconds 6   # 對照：固定長度
python scripts/bench_mlx.py m*.aiff                              # 速度與逐字比對，音檔用下面的方式合成
python -m pytest tests/test_mlx_encoder.py                       # 數值對齊（隨機權重的小模型）
```

測試語音用 macOS 內建的臺灣中文語音合成，不需要任何錄音檔：

```bash
say -v Meijia -o m01.aiff "明天早上的高鐵票已經訂好了，記得提早出門。"
```

### 限制

- 只實作這個模型用的 `query_gated` 條件化與 12.5 Hz 音訊速率（`encoder_config.yaml` 已是如此）；其他設定會丟出 `NotImplementedError`。
- 載入後 PyTorch 的編碼器已釋放，`asr.core.encode()` 不能再用；要用就改回 `encoder="torch"`。
- 數值是 float32，與 PyTorch CPU 約 1e-6（120 秒的錄音約 2e-5），不是位元相同；與 MPS 也不相同。
- 空錄音（0 個取樣點）回傳「（沒有語音）」，PyTorch 路徑會丟 `RuntimeError`。
- `stream()` 每 640 毫秒重新編碼整段錄音；MLX 編碼器的注意力是分塊計算，只看每塊查詢看得到的那段 key，記憶體與運算量不隨錄音長度平方成長。
- 只在 MLX 0.32.5、PyTorch 2.11.0（`pyproject.toml` 釘住的版本）、Apple M4 Max 上量測過。

## 常見問題

**`ModuleNotFoundError: No module named 'mlx'`**：還沒裝 MLX，或不是在 Apple Silicon 上。

**想讓 MLX 的 float32 結果更接近 PyTorch**：新款 Apple GPU 上，MLX 的 float32 矩陣乘法預設使用 TF32（較低精度）。設定環境變數 `MLX_ENABLE_TF32=0` 可以改用完整 float32，速度會慢一些。
