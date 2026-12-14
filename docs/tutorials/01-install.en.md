# Step 1: Install BlackBear-ASR

**Goal:** Install BlackBear-ASR on your computer or server and make sure the model loads. Allow about 15 minutes, not including downloads.

## What you need

| Item | Recommended | Minimum |
|---|---|---|
| Operating system | Linux | macOS and Windows (WSL2) also work. Apple Silicon Macs can use MLX acceleration (see [Step 6](06-apple-silicon.md), in Traditional Chinese); otherwise, use the CPU, which is much slower. |
| Python | 3.12 | 3.12 |
| GPU | NVIDIA with at least 8 GB of memory (measured peak during inference: about 5.4 GB) | You can run without a GPU, but a 10-second recording may take tens of seconds. |
| Storage | 15 GB of free space | The weights take up about 5.4 GB. |

**Why a GPU is recommended:** The language model has 1.1 billion parameters and runs a computation for each character it generates. On a GPU, a 10-second recording usually takes only one or two seconds to transcribe. These are estimates; timing varies by machine.

**How memory was measured:** PyTorch recorded a peak of about 5.4 GB in bf16, processing one clip of up to 30 seconds at a time. Another user measured the same peak on a laptop GPU with 12 GB of memory. Fine-tuning needs more memory: plan for at least 16 GB even if you train only the acoustic component. See [Step 5](05-finetune.en.md).

## 1. Download the code

```bash
git clone https://github.com/OpenFormosa/blackbear-asr.git
cd blackbear-asr
```

## 2. Create a separate Python environment

A separate environment prevents package version conflicts with other projects on your machine.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows（WSL2）相同
pip install --upgrade pip
pip install -e .
```

The same activation command works on Windows with WSL2. `pip install -e .` installs the versions of PyTorch, transformers, and other dependencies pinned in `pyproject.toml`. The versions are pinned because all reported evaluation results were obtained with them.

## 3. Check that CUDA is available (GPU only)

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`True` means the GPU is available. If you see `False`, you can still run on the CPU.

## 4. Load the model

```bash
python - <<'EOF'
from blackbear_ice.api import BlackBearASR
asr = BlackBearASR.from_pretrained("OpenFormosa/blackbear-asr")
print("載入成功，使用裝置：", asr.device)
EOF
```

The snippet prints the device after the model loads. On the first run, it downloads the weights from Hugging Face. Later runs use the cached weights.

To keep the weights in a specific directory, download them first and pass the directory path:

```bash
hf download OpenFormosa/blackbear-asr --local-dir models/blackbear-asr
python -c "from blackbear_ice.api import BlackBearASR; BlackBearASR.from_pretrained('models/blackbear-asr')"
```

## Troubleshooting

- **`mamba_ssm selective-scan kernel is unavailable`:** GPU inference requires the Triton kernel. Make sure you're on Linux with an NVIDIA GPU and that `third_party/mamba_ssm_triton` is installed (`pip install -e .` handles this).
- **CUDA out of memory:** Try a shorter recording (30 seconds or less). If you're still out of memory, switch to the CPU: `BlackBearASR.from_pretrained(..., device="cpu")`.
- **Slow downloads:** You can set `HF_HUB_ENABLE_HF_TRANSFER=1` and install `hf_transfer`.
- **Xet hash or parsing error while downloading:** Recent `huggingface_hub` versions download through Xet by default. If you see a hash or parsing error, set `HF_HUB_DISABLE_XET=1` to use a plain download, for example `HF_HUB_DISABLE_XET=1 hf download OpenFormosa/blackbear-asr --local-dir models/blackbear-asr`.
- **`401` or `403`:** Request access on the [model page](https://huggingface.co/OpenFormosa/blackbear-asr) first (approved automatically), then log in with `hf auth login`.

Next: [Step 2: Transcribe your first recording](02-transcribe.en.md)
