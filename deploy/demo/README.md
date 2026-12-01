# BlackBear-ASR 線上試用（自架 GPU 版）

一張 GPU，讓很多人同時用手機試 BlackBear-ASR。人太多時自動排隊，並用 Cloudflare 擋掉攻擊與濫用。

目前的主機是 [造序科技](https://zaoseq.com/) 免費提供的一張 RTX 3090。

## 架構

```
手機瀏覽器 ── HTTPS / WebSocket ──> Cloudflare（WAF、限流、Turnstile）
                                       │  Cloudflare Tunnel（主機主動連出，不開任何 port）
                                       ▼
                         GPU 主機 127.0.0.1:8000  server.py
                           ├─ 公平排隊（記憶體內，先到先服務）
                           ├─ 每位訪客同時 1 件、每小時 30 件
                           └─ 3 個模型行程共用一張 GPU（BB_WORKERS）
```

為什麼這樣設計：

- **為什麼是多個模型行程，不是批次推論。** 模型一次解碼一句，單一請求用不滿 GPU。開 3 個行程，三個人可以同時被服務。每個行程峰值約 5.4 GB，24 GB 的卡放得下 3 個。
- **為什麼在瀏覽器把聲音轉成 16 kHz。** 手機錄音格式很多（iPhone 是 m4a，Android 是 webm）。瀏覽器先解碼、降到 16 kHz 單聲道再上傳，60 秒只有 1.9 MB，伺服器也不用裝 ffmpeg。
- **為什麼用 WebSocket 推排隊位置。** 使用者看得到「前面還有幾人」。伺服器每 20 秒送一次 ping，因為 Cloudflare 會切斷閒置約 100 秒的 WebSocket。連線斷了，網頁自動改成每 2 秒查一次。
- **為什麼聲音不落地。** 聲音只放在記憶體，辨識完就丟掉，結果 10 分鐘後刪除。

## 部署（換主機時照做一次即可）

主機上的檔案不保證保留，所以整個部署都由 `install.sh` 重建。

1. 在主機建立設定檔，填入金鑰：

   ```bash
   sudo curl -fsSL -o /etc/blackbear-demo.env https://raw.githubusercontent.com/OpenFormosa/blackbear-asr/main/deploy/demo/demo.env.example
   sudo chmod 600 /etc/blackbear-demo.env && sudo nano /etc/blackbear-demo.env
   ```

2. 安裝並啟動（可重複執行）：

   ```bash
   curl -fsSL https://raw.githubusercontent.com/OpenFormosa/blackbear-asr/main/deploy/demo/install.sh | sudo bash
   ```

   它會安裝 Python 3.12、PyTorch（CUDA 13）、下載權重、建立 `blackbear-demo` 服務，並用 `CF_TUNNEL_TOKEN` 接上 Cloudflare Tunnel。開機會自動啟動。

3. 檢查：`curl localhost:8000/api/status`、`journalctl -u blackbear-demo -f`。

## Cloudflare 設定（只要做一次）

| 項目 | 位置 | 設定 |
| --- | --- | --- |
| Tunnel | Zero Trust → Networks → Tunnels | 建立 tunnel，Public hostname `asr.openformosa.com` → `http://localhost:8000`。安裝指令裡的 token 填進 `CF_TUNNEL_TOKEN` |
| Turnstile | Turnstile → Add widget | 模式選 Managed，網域加 `asr.openformosa.com`、`voidful-blackbear-asr-demo.static.hf.space`。Site key 與 Secret 填進設定檔 |
| 限流 | Security → WAF → Rate limiting rules | 路徑 `/api/jobs`、方法 POST，同一 IP 10 秒超過 5 次就封鎖 10 秒 |
| 機器人 | Security → Bots | 開啟 Bot Fight Mode |
| 被攻擊時 | Overview | 暫時開 Under Attack Mode |

## 調整

| 想要 | 改 `/etc/blackbear-demo.env` | 然後 |
| --- | --- | --- |
| 同時服務更多人 | `BB_WORKERS=4`（先看 `nvidia-smi` 的記憶體） | `sudo systemctl restart blackbear-demo` |
| 讓多個行程真的同時用 GPU | `BB_MPS=1` | 重跑 `install.sh` |
| 排隊上限、每人次數 | `BB_QUEUE_MAX`、`BB_IP_ACTIVE`、`BB_IP_PER_HOUR` | 重啟服務 |

## 在沒有 GPU 的電腦上測試

`BB_FAKE=1` 會用假模型取代真模型，排隊、限流與網頁都能測：

```bash
pip install fastapi "uvicorn[standard]" httpx python-multipart websockets pytest numpy
BB_FAKE=1 BB_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
BB_DEMO_URL=http://127.0.0.1:8765 pytest deploy/demo/tests
```

打開 `http://127.0.0.1:8765/` 就是手機版試用頁。

## Hugging Face Space

`hf-space/` 是同一個網頁的靜態版，API 指向 `https://asr.openformosa.com`。用 `hf-space/build.sh` 產生要上傳的檔案。
