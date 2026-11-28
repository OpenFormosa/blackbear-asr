# 第 6 步：在 Apple Silicon Mac 上加速（MLX）

這一步的目標：在 M 系列晶片的 Mac 上，把 BlackBear-ASR 跑到每句不到半秒。

## 為什麼要另外處理

BlackBear-ASR 的時間幾乎都花在 Barbet 語言模型逐字寫出文字：聲學編碼器（2.2 億參數）只要幾十毫秒，Barbet（11 億參數）每寫一個 token 都要整個跑一次。
PyTorch 在 Mac 上可以用 MPS（Apple GPU），但逐 token 解碼的額外開銷大。
`decoder="mlx"` 改用 Apple 的 [MLX](https://github.com/ml-explore/mlx) 執行 Barbet，聲學編碼器仍然用 PyTorch（預設放在 MPS）。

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

## 常見問題

**`ModuleNotFoundError: No module named 'mlx'`**：還沒裝 MLX，或不是在 Apple Silicon 上。

**想讓 MLX 的 float32 結果更接近 PyTorch**：新款 Apple GPU 上，MLX 的 float32 矩陣乘法預設使用 TF32（較低精度）。設定環境變數 `MLX_ENABLE_TF32=0` 可以改用完整 float32，速度會慢一些。
