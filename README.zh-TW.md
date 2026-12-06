[English](README.md) | **繁體中文**

# LIFEHACK：在 Colab 上用 vLLM 執行任何你想要的 LLM，並從你的電腦使用

本指南帶你從一個全新的 Colab Pro G4 工作階段（RTX PRO 6000 Blackwell，96 GB），一路設定到你自己的 Ubuntu 電腦上的任何 harness agent（我用的是 Hermes Agent），並連接任何 LLM 與其預設的上下文長度。我自己使用的是 Qwen4-35B-A3B，上下文長度 1M，並支援工具呼叫（tool calling）。

> **注意：** 以下所有步驟都來自個人的反覆試錯。如果遇到任何問題，請寄信到 `kelvin277orlin@gmail.com` 告訴我。

## 總覽

vLLM 在 Colab 的 GPU 上執行。cloudflared 通道把 SSH 從 Colab 接到你的電腦，再透過 SSH 連接埠轉發，讓伺服器在你的電腦上顯示為 `localhost:8000`。

1. Colab（G4 GPU）：`vllm serve` 監聽 8000 埠。
2. Colab：sshd 監聽 127.0.0.1:2222，cloudflared 把它發布成一個 `*.trycloudflare.com` 主機名稱。
3. 你的電腦：`ssh -L 8000:localhost:8000` 透過 `cloudflared access ssh` 開啟通道。
4. 你的電腦：Hermes Agent 與各種腳本像使用任何相容 OpenAI 的 API 一樣，使用 `http://localhost:8000/v1`。

此設定的重點：

- 模型以 bf16 計約 106 GiB，因此以 `--quantization fp8_per_tensor` 線上量化為 FP8，GPU 上的權重約剩 34 GiB。
- KV cache 同樣使用 FP8。在 1,048,576 tokens 的上下文長度下，可容納約 4.4M tokens，大約相當於 4.2 個同時進行的完整長度請求。
- Colab 的驅動程式（580.82.07）支援 CUDA 13.0，而 vLLM nightly 是針對 13.2 建置的，所以視覺編碼器無法執行，伺服器只能以純文字模式運作。
- Colab Pro G4 每小時約消耗 12 個運算單位。用完請停止執行階段。

## 讓 Colab 工作階段保持運作

**絕對不要刪除或關閉工作階段。** 不要使用「執行階段 > 中斷連線並刪除執行階段」，也不要從 Colab 選單關閉執行階段。刪除執行階段會移除已安裝的 vLLM、下載好的 106 GiB 模型、SSH 伺服器與通道，你就得從頭重做每一個步驟。

如果執行階段顯示已中斷連線，或是分頁被關閉，**只要重新連線即可**：在 Colab 開啟筆記本並按下 **連線**。接著用 `!nvidia-smi` 和 `!tail -n 5 /content/vllm.log` 檢查哪些東西還在。如果 vLLM 伺服器與通道都不見了，只需重新執行啟動伺服器的儲存格與通道儲存格，並在你的電腦上使用新的通道主機名稱。

## 每個步驟在哪裡執行

這裡涉及三個地方，搞混它們是最常見的錯誤。

- **Colab 筆記本儲存格：** 瀏覽器筆記本中的程式碼儲存格。Shell 指令需要加上 `!` 前綴；Python 程式碼則不用。
- **透過 SSH 連上的 Colab 機器：** 在 Colab 伺服器上的終端機（VS Code 終端機或 `ssh`）。在這裡輸入 shell 指令時**不要**加 `!`。它與筆記本是同一台機器，所以像 `/content/vllm.log` 這樣的檔案是共用的。
- **你的電腦：** 你自己的 Ubuntu 終端機，除了通道之外與 Colab 沒有任何連線。

請依照以下順序執行各步驟：

| # | 步驟 | 在哪裡執行 | 指令或動作 |
| --- | --- | --- | --- |
| 1 | 選擇 G4 GPU | Colab 瀏覽器 | 執行階段 > 變更執行階段類型 > G4 GPU |
| 2 | 安裝 vLLM | Colab 筆記本儲存格 | `!pip install -U vllm --pre ...`（第 1 部分） |
| 3 | 重新啟動工作階段 | Colab 瀏覽器 | 執行階段 > 重新啟動工作階段 |
| 4 | 安裝 sshd | Colab 筆記本儲存格 | `launch_ssh_cloudflared(...)`（第 2 部分，儲存格 A） |
| 5 | 授權你的金鑰 | Colab 筆記本儲存格 | 寫入 `authorized_keys` 的 Python 程式（儲存格 B）。公開金鑰來自你的電腦：在電腦上執行 `cat ~/.ssh/id_ed25519.pub` 並貼上輸出內容 |
| 6 | 啟動通道 | Colab 筆記本儲存格 | cloudflared 腳本（儲存格 C）。複製它印出的主機名稱 |
| 7 | 安裝 cloudflared | 你的電腦 | 從 cloudflared 的 GitHub releases 安裝 `.deb`；用 `cloudflared --version` 確認 |
| 8 | 編輯 SSH 設定 | 你的電腦 | 把 `Host` 區塊加入 `~/.ssh/config`（第 2 部分） |
| 9 | 連線 | 你的電腦 | `ssh -L 8000:localhost:8000 <hostname>` 或 VS Code Remote-SSH，然後在 Ports 分頁轉發 8000 埠 |
| 10 | 啟動 vLLM 伺服器 | 透過 SSH 連上的 Colab 機器（或使用 `!` 的筆記本儲存格） | `nohup vllm serve ...` 指令（第 3 部分） |
| 11 | 觀察載入狀況 | 透過 SSH 連上的 Colab 機器 | `tail -f /content/vllm.log`，直到出現 `Application startup complete` |
| 12 | 測試伺服器 | 你的電腦（8000 埠已轉發後） | `curl -s localhost:8000/v1/models` |
| 13 | 設定 Hermes Agent | 你的電腦 | 端點 `http://localhost:8000/v1`，模型 `Qwen/Qwen4-35B-A3B`（第 4 部分） |
| 14 | 執行基準測試 | 透過 SSH 連上的 Colab 機器 | `vllm bench serve ...`（第 4 部分）；它直接連到伺服器，不經過通道 |
| 15 | 關閉 | 先在 Colab 機器，再到 Colab 瀏覽器 | `pkill -f "vllm serve"; pkill cloudflared`，然後讓執行階段保持連線（完全用完才刪除） |

關於步驟 12 的兩個細節：同樣的 `curl` 也可以在 Colab 機器上執行，那裡的 `localhost:8000` 就是伺服器本身。在你的電腦上，它只有在 SSH 轉發開啟時才有效，所以那裡失敗代表轉發中斷了，而不是 vLLM 有問題。下圖說明每個位址分別屬於哪一側。

```
Your PC                                   Colab machine
localhost:8000  <--- SSH forward --->     localhost:8000  (vLLM)
Hermes, curl, scripts                     sshd on 127.0.0.1:2222 <-- cloudflared (*.trycloudflare.com)
```

## 第 1 部分：Colab 設定與安裝 vLLM

1. 在 Colab 選擇 執行階段 > 變更執行階段類型 > **G4 GPU**（Colab Pro）。
2. 執行 `!nvidia-smi`，確認它顯示 RTX PRO 6000 Blackwell，記憶體約 97 GB。
3. 安裝 vLLM nightly：

```bash
!pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly --extra-index-url https://download.pytorch.org/whl/cu132
```

4. Pip 會印出紅色的相依性解析「ERROR」行。那些只是警告，可以忽略。
5. 選擇 執行階段 > **重新啟動工作階段**。重新啟動後不要再執行安裝儲存格。
6. 選用檢查：`import torch, vllm; print(torch.__version__, vllm.__version__)` 應顯示 torch 2.14.0+cu132 與 vLLM 0.35.0rc1。

## 第 2 部分：從 Colab 到你的電腦的 SSH 通道

Colab 沒有對內網路，所以工作階段透過 Cloudflare quick tunnel 發布它自己的 SSH 伺服器。

**在 Colab，儲存格 A：安裝 sshd。** 請自訂密碼；不要沿用先前用過的密碼。

```python
!pip install -q git+https://github.com/WassimBenzarti/colab-ssh
from colab_ssh import launch_ssh_cloudflared
launch_ssh_cloudflared(password="CHOOSE-A-STRONG-PASSWORD")
```

**在 Colab，儲存格 B：允許你的金鑰。** 貼上你電腦上 `~/.ssh/id_ed25519.pub` 的內容。

```python
import os
from google.colab import userdata
pubkey = userdata.get('SSH_PUB_KEY')
os.makedirs("/root/.ssh", exist_ok=True)
open("/root/.ssh/authorized_keys", "a").write(pubkey.strip() + "\n")
os.chmod("/root/.ssh", 0o700); os.chmod("/root/.ssh/authorized_keys", 0o600)
```

**在 Colab，儲存格 C：把通道接到 2222 埠。** sshd 監聽的是 2222 而不是 22。如果把通道指向 22，會出現「websocket: bad handshake」與 HTTP 502。

```python
!pkill cloudflared
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O /content/cloudflared && chmod +x /content/cloudflared
import subprocess, re, time
log = open("/content/cf_ssh.log", "w")
subprocess.Popen(["/content/cloudflared", "tunnel", "--no-autoupdate", "--url", "ssh://localhost:2222"], stdout=log, stderr=log)
for _ in range(30):
    time.sleep(2)
    m = re.search(r"https://([a-z0-9-]+\.trycloudflare\.com)", open("/content/cf_ssh.log").read())
    if m:
        print(m.group(1)); break
```

儲存格 C 會印出類似 `something-random.trycloudflare.com` 的主機名稱。每次重新執行該儲存格，它都會改變。

**在你的電腦上（只需做一次）：** 安裝 `cloudflared`（cloudflared GitHub releases 中的 `.deb`），然後把以下內容加入 `~/.ssh/config`：

```
Host *.trycloudflare.com
    HostName %h
    User root
    Port 22
    ProxyCommand /usr/bin/cloudflared access ssh --hostname %h
```

**在你的電腦上，每次工作階段：** 轉發 8000 埠，並開啟 Colab 機器的 shell。

```bash
ssh -L 8000:localhost:8000 something-random.trycloudflare.com
```

請保持這個終端機開啟；關閉它就會關閉轉發。你可以在這個 shell 中執行 vLLM 啟動指令（第 3 部分），不必用筆記本儲存格。

**替代方案：VS Code Remote-SSH。** 這樣可以省去手動輸入轉發指令，而且 VS Code 會一直連在 GPU 執行階段所在的工作階段上。在 `~/.ssh/config` 中，把目前通道的主機項目加在上述萬用字元項目之前，並在每次儲存格 C 印出新的主機名稱時更新它：

```
Host [something-random].trycloudflare.com
    HostName [something-random].trycloudflare.com

Host *.trycloudflare.com
    HostName %h
    User root
    Port 22
    ProxyCommand /usr/bin/cloudflared access ssh --hostname %h
```

1. 在 VS Code 使用 Remote-SSH：Add New SSH Host，並輸入 `something-random.trycloudflare.com`。
2. 連線到該主機。第一次連線需要 1 到 2 分鐘；當它詢問主機指紋時輸入 `yes`。
3. 在遠端視窗中開啟新的終端機，然後開啟 **Ports** 分頁。
4. 新增 `8000` 埠。VS Code 會進行轉發，此時你電腦上的 `localhost:8000` 就能連到 vLLM。

## 第 3 部分：啟動 vLLM 伺服器

在 Colab 機器上執行此指令（SSH shell，或加上 `!` 前綴的筆記本儲存格）。載入約需 7 到 9 分鐘，因為它要讀取 106 GiB 並進行量化。載入期間不要重新執行該指令：`pkill` 會殺掉正在進行的載入。

```bash
pkill -f "vllm serve"; sleep 3
nohup vllm serve Qwen/Qwen4-35B-A3B --trust-remote-code \
  --quantization fp8_per_tensor --kv-cache-dtype fp8 \
  --max-model-len 1048576 --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 \
  --enforce-eager > /content/vllm.log 2>&1 &
```

各個不太直觀的參數的作用：

| 參數 | 用途 |
| --- | --- |
| `--trust-remote-code` | Qwen4 的自訂 tokenizer 需要它 |
| `--quantization fp8_per_tensor` | FP8 權重，使 106 GiB 能放進約 34 GiB |
| `--kv-cache-dtype fp8` | KV cache 記憶體減半，讓 1M 上下文得以容納 |
| `--limit-mm-per-prompt '{"image":0,"video":0}'` | 略過視覺編碼器，它在 Colab 的 CUDA 13.0 驅動程式上會當機 |
| `--enable-auto-tool-choice --tool-call-parser qwen4` | 工具呼叫所需；沒有它們，Hermes 會收到 HTTP 400 |
| `--enforce-eager` | 避開編譯與 CUDA graph 的問題；代價是速度（每個 token 約 40 ms） |

**工具呼叫參數：放在哪裡、何時加。** Hermes Agent 會送出工具呼叫，所以伺服器必須同時以兩個參數啟動：

- `--enable-auto-tool-choice` 讓模型自行決定何時呼叫工具（OpenAI 的 `tool_choice: "auto"` 模式）。
- `--tool-call-parser qwen4` 告訴 vLLM 如何讀取 Qwen4 的工具呼叫輸出，並轉換成標準的 OpenAI `tool_calls`。

**放在哪裡：** 兩者都放在 Colab 機器上的 `vllm serve` 指令之內、`> /content/vllm.log` 重新導向之前，且除了最後一行之外，每行結尾都要有 ` \`。它們是伺服器參數，不是 Hermes 的設定，也不是在你的電腦上輸入的東西。

**何時加：** 每次啟動伺服器時都要加。它們只在啟動時生效。如果伺服器已在沒有這些參數的情況下執行，Hermes 會失敗並出現 HTTP 400（"auto" tool choice requires `--enable-auto-tool-choice` and `--tool-call-parser`）；請用 `pkill -f "vllm serve"` 停止它，再用完整指令重新啟動，這又需要 7 到 9 分鐘。

完整指令，作為筆記本儲存格（注意 `!`）：

```bash
!pkill -f "vllm serve"; sleep 3
!nohup vllm serve Qwen/Qwen4-35B-A3B --trust-remote-code \
  --quantization fp8_per_tensor --kv-cache-dtype fp8 \
  --max-model-len 1048576 --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 \
  --enforce-eager > /content/vllm.log 2>&1 &
```

在 Colab 機器的 SSH 終端機中使用相同的指令（不加 `!`），就是本部分開頭顯示的那一個。

用 `tail -f /content/vllm.log` 觀察進度。當日誌顯示 `Application startup complete` 時，伺服器就緒。然後測試它：

```bash
curl -s localhost:8000/v1/models
```

伺服器需要 7 到 9 分鐘才會開啟。請一律以 `/content/vllm.log` 判斷目前狀態：只有日誌顯示 `Application startup complete` 才算就緒，在那之前 `curl` 會因「connection refused」而失敗。如果 9 分鐘後該行仍未出現，請執行 `tail -n 50 /content/vllm.log` 並尋找錯誤。

選用：拿掉 `--enforce-eager` 以嘗試更快的解碼。如果因 PTX 或編譯錯誤而當機，就把這個參數加回去。

## 第 4 部分：Hermes Agent、基準測試、關閉

**Hermes Agent。** 在 SSH 轉發開啟的情況下，選擇自訂的相容 OpenAI 端點，並輸入：

| 設定 | 值 |
| --- | --- |
| Base URL | `http://localhost:8000/v1` |
| API key | 任何非空字串（伺服器沒有金鑰） |
| Model | `Qwen/Qwen4-35B-A3B` |
| Context length | `1048576`（如果伺服器以較小的 `--max-model-len` 執行，請用 `32768`） |

**其他 harness。** Hermes Agent 只是其中一個例子。任何接受相容 OpenAI 端點的工具，用法都相同：把 `http://localhost:8000/v1` 填為 base URL，`Qwen/Qwen4-35B-A3B` 填為模型名稱，並使用任何非空的 API key。這涵蓋 OpenClaw、Open WebUI、Continue、Cline、Aider、使用 OpenAI SDK 的你自己的腳本，以及類似的 agent harness；請到各工具的設定中找自訂端點選項，因為標籤各不相同。任何會呼叫工具的 harness，都需要伺服器以 `--enable-auto-tool-choice --tool-call-parser qwen4` 啟動（第 3 部分）。

Claude Code 不同：它使用的是 Anthropic 的 API 格式，不是 OpenAI 的。請在 `localhost:8000` 前面放一個轉換用的代理（例如 LiteLLM），或者如果你的建置版本有，就改用 vLLM 自己的相容 Anthropic 的端點（用 `curl` 測試 `localhost:8000/v1/messages`）。我沒有在這個設定上測試過這兩種做法。

狀態列（例如 `20.1K/1M`、`15 t/s`）顯示已使用的上下文與生成速度。模型拒絕推理強度 `medium` 的警告是無害的。如果思考文字出現在回覆內容中，請檢查 `vllm serve --help=all | grep -i reasoning-parser` 是否列出 `qwen4` 選項，並加上 `--reasoning-parser qwen4`。

**基準測試。** 在 Colab 機器上執行：

```bash
vllm bench serve --model Qwen/Qwen4-35B-A3B --host localhost --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 256 \
  --num-prompts 20 --max-concurrency 4
```

我們在 `--enforce-eager` 下的結果：

| 指標 | 數值 |
| --- | --- |
| 請求 | 20 個成功，0 個失敗 |
| 輸出吞吐量 | 97.6 tok/s（4 個並行串流） |
| 總吞吐量（輸入 + 輸出） | 467 tok/s |
| 中位數 TTFT | 153 ms（P99 609 ms） |
| 每個輸出 token 的中位數時間 | 40 ms（每個串流約 25 tok/s） |

**關閉。** 用完之後：

1. 關閉你電腦上的 SSH 工作階段。
2. 在 Colab 執行 `!pkill -f "vllm serve"; pkill cloudflared`。
3. 只有在你完全用完，且願意重做整個設定時，才選擇 執行階段 > **中斷連線並刪除執行階段**。如果你打算回來繼續使用，請讓執行階段保持連線：刪除它會失去已安裝的 vLLM 與下載好的模型，一切都要從頭開始。保持連線期間，運算單位會持續消耗。

**安全性。** trycloudflare 主機名稱是公開的，而且 sshd 除了你的金鑰之外也接受密碼。請使用強密碼，每次工作階段都重新執行儲存格 C 以取得新的主機名稱，並且絕不要公開該主機名稱。vLLM 本身只能透過 SSH 轉發連到，所以除非你把 8000 埠暴露到其他地方，否則不需要 `--api-key`。Colab 的服務條款限制某些通道與遠端存取的用途，所以在長時間執行之前請先查看條款。

## 我們遇到的錯誤與修正方式

| 症狀 | 原因 | 修正 |
| --- | --- | --- |
| 安裝後出現紅色的 pip 解析「ERROR」行 | 相依性警告 | 忽略；重新啟動工作階段 |
| 關於 sentencepiece / tiktoken 的 tokenizer `ValueError` | Qwen4 附帶自訂 tokenizer | 加上 `--trust-remote-code`；安裝那些套件沒有用 |
| 引擎初始化期間出現 `Failed core proc(s): {}` | 視覺編碼器 kernel 僅有 PTX，而驅動程式支援 CUDA 13.0 而非 13.2（`cudaErrorUnsupportedPtxVersion`） | 加上 `--limit-mm-per-prompt '{"image":0,"video":0}'` |
| 伺服器載入從零重新開始 | 重新執行啟動儲存格，對正常的載入執行了 `pkill` | 只啟動一次；用 `tail -f /content/vllm.log` 觀察 |
| `colab ssh` 顯示「No active sessions found」 | `colab` CLI 只看得到它自己建立的工作階段，看不到瀏覽器啟動的 | 使用 colab-ssh 搭配 cloudflared（第 2 部分） |
| `websocket: bad handshake`、HTTP 502 | 通道指向 22 埠；sshd 在 2222 | 通道改接到 `ssh://localhost:2222`，並加入你的公開金鑰 |
| Hermes HTTP 400："auto" tool choice requires `--enable-auto-tool-choice` and `--tool-call-parser` | 伺服器啟動時沒有工具呼叫參數 | 加上 `--enable-auto-tool-choice --tool-call-parser qwen4` 並重新啟動 |
| Python `LLM(...)` 測試與 `vllm serve` 衝突 | 兩者都想佔用 90% 的 GPU 記憶體 | 一次只執行一個 |
| 載入時系統 RAM 用量偏高 | 檢查點經由 CPU 載入，且 Engram/PLE 嵌入被固定在 CPU 記憶體中 | 正常；無需處理 |
