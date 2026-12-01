# BlackBear-ASR 線上試用（自架 GPU 版）

一張 GPU，讓很多人同時用手機試 BlackBear-ASR。人太多時自動排隊，並用 Cloudflare 擋掉攻擊與濫用。

目前的 GPU 主機由 [造序科技](https://zaoseq.com/) 免費提供。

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
- **為什麼錄音不落地，也不用表單上傳。** 瀏覽器把設定和聲音包成一段原始資料送出（4 bytes 長度、JSON 設定、16 kHz PCM），伺服器邊讀邊檢查大小，全部放在記憶體，超過上限就立刻中斷。不用 multipart 表單，是因為 Starlette 會把超過 1 MB（約 33 秒）的上傳檔先寫進暫存檔。錄音交給模型行程後，伺服器這端的副本就丟掉；模型行程辨識完也不留。
- **辨識結果和錄音分開處理。** 錄音用完即丟。辨識結果（和使用者輸入的問題）在記憶體多留 10 分鐘，讓人切到別的 App 回來還看得到，之後自動刪除。限流用的 IP 計數在記憶體留 1 小時。服務重啟時全部清空。
- **log 不寫 IP。** uvicorn 預設會把每個請求和每個 WebSocket 的來源 IP 寫進 log，而 keep.sh 把 log 存在磁碟上。`server.py` 關掉存取紀錄、只留警告以上的訊息，`start.sh` 也加了 `--no-access-log --no-proxy-headers --log-level warning`。`tests/no_disk_writes.py` 會檢查 log 沒收到測試送的 IP。
- **為什麼機器人驗證交給 Cloudflare（Turnstile 預先通關）。** 瀏覽器通過 Turnstile 後會拿到 Cloudflare 的通關 cookie。防火牆規則只放行有 cookie 的送件，所以機器人在 Cloudflare 那一端就被擋下，碰不到 GPU。主機只開 127.0.0.1，外面只能經 Tunnel 進來，繞不過這條規則。主機上也不用放 Turnstile 的密鑰。
- **為什麼試用頁只放在 openformosa.com 底下。** 通關 cookie 屬於 openformosa.com。Safari 等瀏覽器不會從別的網站送出這個 cookie，所以 Hugging Face Space 改成入口頁，連到 asr.openformosa.com；openformosa.com 的文章可以直接嵌入（同一個網站）。

## 部署（換主機時照做一次即可）

主機上的檔案不保證保留，所以整個部署都由腳本重建。整個過程不需要把任何金鑰複製貼上。

1. 在主機建立設定檔。唯一要填的是 Turnstile 的 site key，它是公開的：

   ```bash
   sudo curl -fsSL -o /etc/blackbear-demo.env https://raw.githubusercontent.com/OpenFormosa/blackbear-asr/main/deploy/demo/demo.env.example
   sudo chmod 600 /etc/blackbear-demo.env && sudo nano /etc/blackbear-demo.env
   ```

2. 安裝（可重複執行）：

   ```bash
   curl -fsSL https://raw.githubusercontent.com/OpenFormosa/blackbear-asr/main/deploy/demo/install.sh | sudo bash
   ```

   它會安裝 Python 3.12、PyTorch（CUDA 13），建立 `blackbear-demo` 服務，開機會自動啟動。最後會列出還缺什麼。

   **主機是容器、沒有 systemd 時**（例如 PID 1 不是 init），腳本會自動改用 `start.sh`：用 `keep.sh` 在背景執行服務和 tunnel，程式結束 5 秒後自動重開，記錄在 `/opt/blackbear-demo/run/`。容器重新啟動之後怎麼辦，見下面的「容器重開之後」。

3. 放模型權重，二選一：

   - 在設定檔填 `HF_TOKEN`，重跑步驟 2。
   - 或在一台已登入 Hugging Face 的電腦下載，再傳上去：

     ```bash
     hf download OpenFormosa/blackbear-asr --local-dir blackbear-asr
     rsync -a -e "ssh -p <port>" blackbear-asr/ <user>@<host>:bb-model/
     ssh -p <port> <user>@<host> 'sudo rsync -a --delete ~/bb-model/ /opt/blackbear-demo/model/ && rm -rf ~/bb-model'
     ```

     然後重跑步驟 2。

4. 接上 Cloudflare Tunnel：

   ```bash
   sudo bash /opt/blackbear-demo/src/deploy/demo/tunnel.sh
   ```

   它會印出一個連結。用登入 Cloudflare 的瀏覽器打開，選 `openformosa.com`，按 Authorize。換主機時沿用同一條 tunnel，DNS 不用改。授權用的帳號憑證用完就刪掉，主機上只留這條 tunnel 自己的憑證。

5. 檢查：`curl localhost:8000/api/status`、`journalctl -u blackbear-demo -f`，再用手機打開 https://asr.openformosa.com/ 。

6. 確認錄音不落盤（需要 `strace`）。它會盯著服務的每個行程，跑完整上傳、排隊中取消、上傳到一半中斷三種情況，只要有任何行程打開檔案來寫，就會列出來並回報失敗：

   ```bash
   sudo apt-get install -y strace
   sudo python3 /opt/blackbear-demo/src/deploy/demo/tests/no_disk_writes.py --pid "$(systemctl show -p MainPID --value blackbear-demo)"
   # 沒有 systemd 的主機：
   sudo python3 /opt/blackbear-demo/src/deploy/demo/tests/no_disk_writes.py --pid auto
   ```

   它也會確認 strace 真的有盯到伺服器（看得到連線進來），盯不到就直接判失敗，不會誤報通過。

   GPU 在執行時編譯的 kernel 預設會快取成檔案（`~/.nv/ComputeCache`、`~/.cache/torch/kernels`）。這些檔案沒有聲音，但會讓這項檢查失敗，所以 `server.py` 一開始就設定 `CUDA_CACHE_DISABLE=1` 和 `USE_PYTORCH_KERNEL_CACHE=0`，編譯結果只留在記憶體。代價是每次重啟後第一批請求會慢一點。

## 容器重開之後

有 systemd 的主機不用管：服務開機就會啟動。

沒有 systemd 的容器（例如造序的主機）裡，sshd 是平台從容器外面啟動的，沒有 entrypoint、rc.local、cron 這類可以掛開機腳本的地方。所以：

- **重新叫起來**：`sudo bash /opt/blackbear-demo/src/deploy/demo/start.sh all ensure`。`ensure` 只啟動沒在跑的部分，已經在跑的不會被重啟，重複執行也安全。
- **發現它掛了**：`.github/workflows/demo-uptime.yml` 每 15 分鐘檢查一次 `https://asr.openformosa.com/healthz`。連不上就開一個標籤為 `demo-down` 的 issue，恢復後自動關掉。
- **自動重新啟動（選用）**：產生一把專用金鑰，公鑰放進 `deploy/demo/restart-key.pub`，私鑰存成 GitHub secret `DEMO_SSH_KEY`，再設定 repo 變數 `DEMO_SSH_TARGET`、`DEMO_SSH_PORT`、`DEMO_SSH_KNOWN_HOSTS`。`install.sh` 會把這把公鑰加進主機，並限制它只能執行上面那行 `start.sh all ensure`，不能開 shell，也不能轉送連線。之後上線檢查發現連不上時，會先自動重新叫起來。
- **換了新主機**：檔案不會保留，照「部署」重跑一次。

## 使用者修正（選用）

辨識結果下方有「結果不對？幫忙修正」。使用者改好文字送出；也可以自己勾選附上這段錄音（預設不勾）。要同時設定 `BB_FEEDBACK=1`、`BB_FEEDBACK_REPO`、`BB_FEEDBACK_TOKEN` 才會開啟，只貼 token 不會打開。沒開啟時，這個按鈕不出現，網頁只連到 GitHub issue。

為什麼這樣設計：

- **錄音照樣用完即丟。** 伺服器辨識完就不留錄音。使用者勾選附上錄音時，由瀏覽器把同一段錄音再送一次。伺服器在收件時記下錄音的指紋（SHA-256，只放記憶體），比對相同才收，所以不能拿別段錄音配這筆結果。
- **防濫用。** 只收「轉成文字」的結果，10 分鐘內、每筆結果一次，同一 IP 每小時 20 次（`BB_FEEDBACK_PER_HOUR`）。要知道工作編號才能送，而編號只有送件的瀏覽器知道。
- **主機上不落地。** 修正先放記憶體，每 30 秒（`BB_FEEDBACK_FLUSH`）合成一個 commit，傳到私有的 Hugging Face 資料集。檔案都在記憶體裡組好，以 `BytesIO` 交給 `huggingface_hub`，它就走一般 HTTP 上傳；如果給 bytes 或路徑，它會改走 Xet，而 Xet 會在本機留快取。上傳失敗就留在記憶體下次再試（最多 64 MB）。`tests/no_disk_writes.py --with-correction` 會驗證這一段也不寫檔。
- **每個檔案都存成 LFS 物件，撤回才刪得乾淨。** Hub 可以永久刪除 LFS 物件，刪掉後所有舊 commit 都拿不到內容。一般的 git 檔案做不到：清掉歷史之後，Hub 仍會用舊 commit 編號提供它，直到 Hub 自己回收，我們無法觸發。12/1 實測過兩種情況。所以資料集的 `.gitattributes` 要有 `data/** filter=lfs diff=lfs merge=lfs -text`。上傳前，`feedback_store.py` 會先問 Hub 每個檔案會怎麼存；只要有一筆會變成一般 git 檔案，整批都不上傳，留在記憶體並記一次上傳錯誤。
- **只存使用者確認過的文字。** 不存模型原本的辨識結果，也不存專有名詞。原因：使用者在修正欄刪掉的電話號碼，仍然會留在原本的辨識結果裡；專有名詞也常是人名。紀錄裡也沒有 IP。每筆修正存成 `data/年-月/代碼.json`，附錄音時多一個同名 `.wav`（16 kHz 單聲道）。錄音會原樣保存，裡面說到的內容也在內，勾選處有寫明。

| 欄位 | 內容 |
| --- | --- |
| `id` | 回報代碼，例如 `5842-C55B`，使用者撤回時用 |
| `time` | 送出時間（UTC，只到分鐘） |
| `model` | 模型（Hub 上的名稱） |
| `language` | 使用者選的語言 |
| `corrected_text` | 使用者改好、確認送出的文字 |
| `audio`、`audio_seconds`、`consent` | 錄音檔名、長度、同意文字的版本；沒附錄音時都是 `null` |

**撤回**：使用者把代碼寄到 hello@openformosa.com。在有資料集寫入權限的電腦上執行 `python deploy/demo/withdraw.py 代碼 --yes`。只刪檔案不夠：舊的 commit 還留著這兩個檔案。所以腳本會刪檔、永久刪除它們的 LFS 物件、清掉 git 歷史，最後檢查現在的檔案、每個 commit、儲存物件都沒有它們，而且撤回前的版本實際下載不到內容（只問檔案資訊不算，Hub 刪掉內容後仍會回答大小和雜湊）。有一項沒過，或有檔案不是 LFS 物件，就回報 FAIL。Hub 的下載伺服器可能還留著最近被下載過的副本，刪掉儲存物件後仍會給一陣子（12/1 實測：先下載過的錄音，刪除 4 分鐘後還拿得到；沒下載過的立刻 403）。所以腳本刪除前不下載任何內容，刪除後也先等 5 分鐘才下載檢查（刪除傳到儲存端的時間不一定，12/1 實測有時立刻生效，有時 60 秒後還沒；這段時間內下載會讓快取多存一份）；只剩舊版本還拿得到內容時回報 WAIT，並印出稍後重查的 `--recheck` 指令。看到 PASS 才回信告知使用者。收到撤回時，也要刪掉維護者電腦上下載過的副本。

**設定**（一次）：

1. 在 Hugging Face 建立**私有**資料集 `OpenFormosa/blackbear-asr-feedback`，把 `feedback-dataset-card.md` 放成它的 README，並在 `.gitattributes` 加一行 `data/** filter=lfs diff=lfs merge=lfs -text`。
2. 建立 fine-grained token，只給這個資料集寫入權限，其他全部不勾。
3. 用測試資料驗證撤回：在有寫入權限的電腦上執行 `python deploy/demo/tests/withdraw_roundtrip.py --yes`。它用伺服器同一段程式上傳兩筆假的修正（一筆含錄音），確認都存成 LFS，撤回第一筆、確認第二筆沒被動到，再撤回第二筆。過程中不下載任何內容；遇到 WAIT 會每 5 分鐘重查。最後要看到 PASS。
4. 主機上：在 `/etc/blackbear-demo.env` 加 `BB_FEEDBACK_REPO=OpenFormosa/blackbear-asr-feedback`，用下面的指令貼上 token（畫面不顯示、不進 shell 歷史）：
   ```bash
   ssh -t 使用者@主機 sudo bash /opt/blackbear-demo/src/deploy/demo/set-secret.sh BB_FEEDBACK_TOKEN
   ```
5. 確定要開放時，才加 `BB_FEEDBACK=1` 並重啟 demo。`curl -s localhost:8000/api/config` 應該看到 `"feedback":true`；`/metrics` 的 `blackbear_demo_correction_upload_errors_total` 應該維持 0。網站的隱私權政策要同時更新。

## Cloudflare 設定（只要做一次）

| 項目 | 位置 | 設定 |
| --- | --- | --- |
| Tunnel | 由 `tunnel.sh` 建立 | `asr.openformosa.com` → `http://localhost:8000` |
| Turnstile | Turnstile → Add widget | 網域 `asr.openformosa.com`，模式 Managed，**Pre-clearance 開啟，等級 Managed**。Site key 填進 `BB_TURNSTILE_SITEKEY`，Secret 不用填 |
| 擋機器人 | Security → WAF → Custom rules | 條件 `(http.host eq "asr.openformosa.com" and http.request.uri.path eq "/api/jobs" and http.request.method eq "POST")`，動作 Managed Challenge。通過 Turnstile 的瀏覽器有通關 cookie，不會被擋 |
| 限流 | Security → WAF → Rate limiting rules | 同上條件，同一 IP 10 秒超過 5 次就封鎖 10 秒 |
| 被攻擊時 | Overview | 暫時開 Under Attack Mode |

我們沒有開 Bot Fight Mode。它作用在整個網域，也會影響主站，而且無法對單一路徑例外。上面兩條規則只管 `/api/jobs`，已經擋得住送件的機器人。

## 調整

| 想要 | 改 `/etc/blackbear-demo.env` | 然後 |
| --- | --- | --- |
| 同時服務更多人 | `BB_WORKERS=4`（先看 `nvidia-smi` 的記憶體） | `sudo systemctl restart blackbear-demo` |
| 讓多個行程真的同時用 GPU | `BB_MPS=1` | 重跑 `install.sh` |
| 排隊上限、每人次數 | `BB_QUEUE_MAX`、`BB_IP_ACTIVE`、`BB_IP_PER_HOUR` | 重啟服務 |

## 在沒有 GPU 的電腦上測試

`BB_FAKE=1` 會用假模型取代真模型，排隊、限流與網頁都能測：

```bash
pip install fastapi "uvicorn[standard]" httpx websockets pytest numpy
BB_FAKE=1 BB_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
BB_DEMO_URL=http://127.0.0.1:8765 pytest deploy/demo/tests
```

打開 `http://127.0.0.1:8765/` 就是手機版試用頁。

測使用者修正時，用 `tests/mock_hub.py` 假裝成 Hugging Face，不需要 token：

```bash
python3 deploy/demo/tests/mock_hub.py 8790 &
HF_ENDPOINT=http://127.0.0.1:8790 BB_FEEDBACK=1 BB_FEEDBACK_REPO=OpenFormosa/test BB_FEEDBACK_TOKEN=x BB_FEEDBACK_FLUSH=1 \
  BB_FAKE=1 BB_WORKERS=2 python -m uvicorn server:app --app-dir deploy/demo --port 8765 &
BB_DEMO_URL=http://127.0.0.1:8765 BB_MOCK_HUB_URL=http://127.0.0.1:8790 pytest deploy/demo/tests
python3 deploy/demo/tests/no_disk_writes.py --start      # 也包含附錄音的修正，上傳到假的 Hub
```

## Hugging Face Space

`hf-space/` 是靜態入口頁：一顆「開始試用」按鈕和給電腦訪客掃的 QR code，都連到 `https://asr.openformosa.com/`。用 `hf-space/build.sh` 產生要上傳的檔案。
