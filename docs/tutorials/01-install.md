# 第 1 步：安裝

這一步的目標：在你的電腦或伺服器上裝好 BlackBear-ASR，並確認模型能載入。大約 15 分鐘（不含下載時間）。

## 你需要什麼

| 項目 | 建議 | 最低 |
|---|---|---|
| 作業系統 | Linux | macOS／Windows（WSL2）也可以；Apple Silicon Mac 可用 MLX 加速（見[第 6 步](06-apple-silicon.md)），其他情況只能用 CPU，速度很慢 |
| Python | 3.12 | 3.12 |
| GPU | NVIDIA，8 GB 以上記憶體（推論實測峰值約 5.4 GB） | 沒有 GPU 也能跑，一段 10 秒錄音可能要幾十秒 |
| 硬碟 | 15 GB 可用空間 | 權重約 5.4 GB |

為什麼建議 GPU：語言模型有 11 億參數，每寫一個字都要算一次。GPU 上一段 10 秒的錄音通常一兩秒內完成。
（以上時間是估計值，會因機器而不同。）

記憶體數字怎麼來的：單段 30 秒內的錄音、bf16、一次一段，PyTorch 記錄的峰值約 5.4 GB。另一位使用者在 12 GB 的筆電顯示卡上也量到相同的值。
微調需要更多記憶體（只訓練聲學部分要 16 GB 以上），見[第 5 步](05-finetune.md)。

## 1. 下載程式碼

```bash
git clone https://github.com/OpenFormosa/blackbear-asr.git
cd blackbear-asr
```

## 2. 建立獨立的 Python 環境

獨立環境可以避免和你電腦上其他專案的套件版本衝突。

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows（WSL2）相同
pip install --upgrade pip
pip install -e .
```

`pip install -e .` 會依照 `pyproject.toml` 安裝固定版本的 PyTorch、transformers 等套件。版本是固定的，因為所有評測數字都是在這些版本下測出來的。

## 3.（GPU 才需要）確認 CUDA 可用

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

看到 `True` 就代表 GPU 可以用。看到 `False` 時，程式仍可在 CPU 上執行。

## 4. 載入模型

```bash
python - <<'EOF'
from blackbear_ice.api import BlackBearASR
asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")
print("載入成功，使用裝置：", asr.device)
EOF
```

第一次執行會從 Hugging Face 下載權重，之後會使用快取。
想放在固定資料夾，可以先下載再指定路徑：

```bash
hf download OpenFormosa/blackbear-asr --local-dir models/blackbear-asr
python -c "from blackbear_ice.api import BlackBearASR; BlackBearASR.from_pretrained('models/blackbear-asr')"
```

## 常見問題

- **`mamba_ssm selective-scan kernel is unavailable`**：GPU 上需要 Triton 核心。請確認是在 Linux＋NVIDIA GPU 上執行，並且 `third_party/mamba_ssm_triton` 有被安裝（`pip install -e .` 會處理）。
- **記憶體不足（CUDA out of memory）**：先試較短的錄音（30 秒以內）。仍不足時改用 CPU：`BlackBearASR.from_pretrained(..., device="cpu")`。
- **下載很慢**：可以設定 `HF_HUB_ENABLE_HF_TRANSFER=1` 並安裝 `hf_transfer`。
- **下載時出現 Xet 雜湊解析錯誤**：新版 `huggingface_hub` 預設用 Xet 傳輸。遇到雜湊或解析錯誤時，設定 `HF_HUB_DISABLE_XET=1` 改用一般下載，例如 `HF_HUB_DISABLE_XET=1 hf download OpenFormosa/blackbear-asr --local-dir models/blackbear-asr`。
- **`401` 或 `403`**：模型需要先在[模型頁](https://huggingface.co/OpenFormosa/blackbear-asr)申請存取（自動核准），再用 `hf auth login` 登入。

下一步：[第 2 步：轉寫第一段錄音](02-transcribe.md)
