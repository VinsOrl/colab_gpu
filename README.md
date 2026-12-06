[English](README.md) | [繁體中文](README.zh-TW.md)

# LIFEHACK: Run Any LLM You Want on Colab with vLLM and use it from your PC

This guide takes you from a blank Colab Pro G4 session (RTX PRO 6000 Blackwell, 96 GB) to any harness agent (for me: Hermes Agent) on your own Ubuntu machine talking to any LLM with its default context. For me, I use Qwen4-35B-A3B at 1M context, with tool calling.

> **NOTES:** All the steps explained are based on personal trial and error testing. If you encounter any issues, please message me at `kelvin277orlin@gmail.com`.

## Overview

vLLM runs on the Colab GPU. A cloudflared tunnel carries SSH from Colab to your PC, and an SSH port forward makes the server appear as `localhost:8000` there.

1. Colab (G4 GPU): `vllm serve` listens on port 8000.
2. Colab: sshd listens on 127.0.0.1:2222, and cloudflared publishes it as a `*.trycloudflare.com` hostname.
3. Your PC: `ssh -L 8000:localhost:8000` through `cloudflared access ssh` opens the tunnel.
4. Your PC: Hermes Agent and scripts use `http://localhost:8000/v1` like any OpenAI-compatible API.

Key facts about the setup:

- The model is about 106 GiB in bf16, so it is quantized online to FP8 (`--quantization fp8_per_tensor`), which leaves about 34 GiB of weights on the GPU.
- The KV cache is FP8 too. At 1,048,576 tokens of context it holds about 4.4M tokens, roughly 4.2 concurrent full-length requests.
- Colab's driver (580.82.07) supports CUDA 13.0 while the vLLM nightly is built for 13.2, so the vision encoder cannot run. The server runs text-only.
- Colab Pro G4 costs about 12 compute units per hour. Stop the runtime when you finish.

## Keep the Colab session alive

**Never delete or close the session.** Do not use Runtime > Disconnect and delete runtime, and do not close the runtime from the Colab menu. Deleting it removes the installed vLLM, the downloaded 106 GiB model, the SSH server and the tunnel, so you would repeat every step from the beginning.

If the runtime shows as disconnected or the tab was closed, **just reconnect it**: open the notebook in Colab and click **Connect**. Then check what survived with `!nvidia-smi` and `!tail -n 5 /content/vllm.log`. If the vLLM server and tunnel are gone, rerun only the server start cell and the tunnel cell, and use the new tunnel hostname on your PC.

## Where each step runs

Three places are involved. Mixing them up is the most common mistake.

- **Colab notebook cell:** a code cell in the browser notebook. Shell commands need a `!` prefix; Python code does not.
- **Colab machine over SSH:** a terminal on the Colab server (VS Code terminal or `ssh`). Here you type shell commands **without** `!`. It is the same machine as the notebook, so files such as `/content/vllm.log` are shared.
- **Your PC:** your own Ubuntu terminal, with no connection to Colab except the tunnel.

Run the steps in this order:

| # | Step | Where | Command or action |
| --- | --- | --- | --- |
| 1 | Select the G4 GPU | Colab browser | Runtime > Change runtime type > G4 GPU |
| 2 | Install vLLM | Colab notebook cell | `!pip install -U vllm --pre ...` (Part 1) |
| 3 | Restart the session | Colab browser | Runtime > Restart session |
| 4 | Install sshd | Colab notebook cell | `launch_ssh_cloudflared(...)` (Part 2, cell A) |
| 5 | Authorize your key | Colab notebook cell | Python that writes `authorized_keys` (cell B). The public key comes from your PC: run `cat ~/.ssh/id_ed25519.pub` on your PC and paste the output |
| 6 | Start the tunnel | Colab notebook cell | cloudflared script (cell C). Copy the hostname it prints |
| 7 | Install cloudflared | Your PC | Install the `.deb` from the cloudflared GitHub releases; check with `cloudflared --version` |
| 8 | Edit SSH config | Your PC | Add the `Host` blocks to `~/.ssh/config` (Part 2) |
| 9 | Connect | Your PC | `ssh -L 8000:localhost:8000 <hostname>` or VS Code Remote-SSH, then forward port 8000 in the Ports tab |
| 10 | Start the vLLM server | Colab machine over SSH (or a notebook cell with `!`) | The `nohup vllm serve ...` command (Part 3) |
| 11 | Watch the load | Colab machine over SSH | `tail -f /content/vllm.log`, until `Application startup complete` |
| 12 | Test the server | Your PC, once port 8000 is forwarded | `curl -s localhost:8000/v1/models` |
| 13 | Configure Hermes Agent | Your PC | Endpoint `http://localhost:8000/v1`, model `Qwen/Qwen4-35B-A3B` (Part 4) |
| 14 | Run the benchmark | Colab machine over SSH | `vllm bench serve ...` (Part 4); it talks to the server directly, not through the tunnel |
| 15 | Shut down | Colab machine, then Colab browser | `pkill -f "vllm serve"; pkill cloudflared`, then leave the runtime connected (delete it only when completely done) |

Two details about step 12: the same `curl` also works on the Colab machine, where `localhost:8000` is the server itself. On your PC it only works while the SSH forward is open, so a failure there means the forward is down, not that vLLM is. The sketch below shows which side each address belongs to.

```
Your PC                                   Colab machine
localhost:8000  <--- SSH forward --->     localhost:8000  (vLLM)
Hermes, curl, scripts                     sshd on 127.0.0.1:2222 <-- cloudflared (*.trycloudflare.com)
```

## Part 1: Colab setup and vLLM install

1. In Colab choose Runtime > Change runtime type > **G4 GPU** (Colab Pro).
2. Run `!nvidia-smi` and confirm it shows the RTX PRO 6000 Blackwell with about 97 GB of memory.
3. Install the vLLM nightly:

```bash
!pip install -U vllm --pre --extra-index-url https://wheels.vllm.ai/nightly --extra-index-url https://download.pytorch.org/whl/cu132
```

4. Pip prints red resolver "ERROR" lines. They are warnings; ignore them.
5. Choose Runtime > **Restart session**. Do not rerun the install cell after the restart.
6. Optional check: `import torch, vllm; print(torch.__version__, vllm.__version__)` should show torch 2.14.0+cu132 and vLLM 0.35.0rc1.

## Part 2: SSH tunnel from Colab to your PC

Colab has no inbound network, so the session publishes its own SSH server through a Cloudflare quick tunnel.

**On Colab, cell A: install sshd.** Pick your own password; do not reuse the one from earlier.

```python
!pip install -q git+https://github.com/WassimBenzarti/colab-ssh
from colab_ssh import launch_ssh_cloudflared
launch_ssh_cloudflared(password="CHOOSE-A-STRONG-PASSWORD")
```

**On Colab, cell B: allow your key.** Paste the contents of your PC's `~/.ssh/id_ed25519.pub`.

```python
import os
from google.colab import userdata
pubkey = userdata.get('SSH_PUB_KEY')
os.makedirs("/root/.ssh", exist_ok=True)
open("/root/.ssh/authorized_keys", "a").write(pubkey.strip() + "\n")
os.chmod("/root/.ssh", 0o700); os.chmod("/root/.ssh/authorized_keys", 0o600)
```

**On Colab, cell C: tunnel to port 2222.** sshd listens on 2222, not 22. Pointing the tunnel at 22 gives "websocket: bad handshake" and HTTP 502.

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

Cell C prints a hostname such as `something-random.trycloudflare.com`. It changes every time you rerun the cell.

**On your PC (one time):** install `cloudflared` (the `.deb` from the cloudflared GitHub releases), then add this to `~/.ssh/config`:

```
Host *.trycloudflare.com
    HostName %h
    User root
    Port 22
    ProxyCommand /usr/bin/cloudflared access ssh --hostname %h
```

**On your PC, each session:** forward port 8000 and open a shell on the Colab machine.

```bash
ssh -L 8000:localhost:8000 something-random.trycloudflare.com
```

Keep this terminal open; closing it closes the forward. You can run the vLLM start command (Part 3) in this shell instead of in a notebook cell.

**Alternative: VS Code Remote-SSH.** This avoids typing the forward by hand, and VS Code stays connected to the session where the GPU runtime sits. Add a host entry for the current tunnel above the wildcard entry in `~/.ssh/config`, and update the hostname each time cell C prints a new one:

```
Host [something-random].trycloudflare.com
    HostName [something-random].trycloudflare.com

Host *.trycloudflare.com
    HostName %h
    User root
    Port 22
    ProxyCommand /usr/bin/cloudflared access ssh --hostname %h
```

1. In VS Code use Remote-SSH: Add New SSH Host and enter `something-random.trycloudflare.com`.
2. Connect to that host. The first connection takes 1 to 2 minutes; type `yes` when it asks about the host fingerprint.
3. Open a new terminal in the remote window, then open the **Ports** tab.
4. Add port `8000`. VS Code forwards it, and `localhost:8000` on your PC now reaches vLLM.

## Part 3: Start the vLLM server

Run this on the Colab machine (SSH shell or a notebook cell with `!` prefixes). Loading takes about 7 to 9 minutes, because it reads 106 GiB and quantizes it. Do not rerun the command while it loads: the `pkill` kills the load in progress.

```bash
pkill -f "vllm serve"; sleep 3
nohup vllm serve Qwen/Qwen4-35B-A3B --trust-remote-code \
  --quantization fp8_per_tensor --kv-cache-dtype fp8 \
  --max-model-len 1048576 --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 \
  --enforce-eager > /content/vllm.log 2>&1 &
```

What each non-obvious flag does:

| Flag | Purpose |
| --- | --- |
| `--trust-remote-code` | Required for Qwen4's custom tokenizer |
| `--quantization fp8_per_tensor` | FP8 weights, so 106 GiB fits in about 34 GiB |
| `--kv-cache-dtype fp8` | Halves KV cache memory, which makes 1M context fit |
| `--limit-mm-per-prompt '{"image":0,"video":0}'` | Skips the vision encoder, which crashes on Colab's CUDA 13.0 driver |
| `--enable-auto-tool-choice --tool-call-parser qwen4` | Needed for tool calling; without them Hermes gets HTTP 400 |
| `--enforce-eager` | Avoids compile and CUDA graph problems; costs speed (about 40 ms per token) |

**Tool-calling flags: where and when.** Hermes Agent sends tool calls, so the server must be started with two flags together:

- `--enable-auto-tool-choice` lets the model decide by itself when to call a tool (the OpenAI `tool_choice: "auto"` mode).
- `--tool-call-parser qwen4` tells vLLM how to read Qwen4's tool-call output and turn it into standard OpenAI `tool_calls`.

**Where:** both go inside the `vllm serve` command on the Colab machine, before the `> /content/vllm.log` redirect, with a ` \` at the end of every line except the last. They are server flags, not Hermes settings, and not something to type on your PC.

**When:** every time you start the server. They only take effect at startup. If the server is already running without them, Hermes fails with HTTP 400 ("auto" tool choice requires `--enable-auto-tool-choice` and `--tool-call-parser`); stop it with `pkill -f "vllm serve"` and start it again with the full command, which takes another 7 to 9 minutes.

Full command, as a notebook cell (note the `!`):

```bash
!pkill -f "vllm serve"; sleep 3
!nohup vllm serve Qwen/Qwen4-35B-A3B --trust-remote-code \
  --quantization fp8_per_tensor --kv-cache-dtype fp8 \
  --max-model-len 1048576 --gpu-memory-utilization 0.90 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 \
  --enforce-eager > /content/vllm.log 2>&1 &
```

The same command in an SSH terminal on the Colab machine (no `!`) is the one shown at the top of this part.

Watch progress with `tail -f /content/vllm.log`. The server is ready when the log shows `Application startup complete`. Then test it:

```bash
curl -s localhost:8000/v1/models
```

The server needs 7 to 9 minutes to open. Always read `/content/vllm.log` for the current state: it is ready only when the log shows `Application startup complete`, and `curl` fails with "connection refused" before that. If the line has not appeared after 9 minutes, run `tail -n 50 /content/vllm.log` and look for the error.

Optional: drop `--enforce-eager` to try for faster decoding. If it crashes with a PTX or compile error, put the flag back.

## Part 4: Hermes Agent, benchmark, shutdown

**Hermes Agent.** With the SSH forward open, choose a custom OpenAI-compatible endpoint and enter:

| Setting | Value |
| --- | --- |
| Base URL | `http://localhost:8000/v1` |
| API key | any non-empty string (the server has no key) |
| Model | `Qwen/Qwen4-35B-A3B` |
| Context length | `1048576` (use `32768` if the server runs at a smaller `--max-model-len`) |

**Other harnesses.** Hermes Agent is only one example. Any tool that accepts an OpenAI-compatible endpoint works the same way: enter `http://localhost:8000/v1` as the base URL, `Qwen/Qwen4-35B-A3B` as the model name and any non-empty API key. That covers OpenClaw, Open WebUI, Continue, Cline, Aider, your own scripts with the OpenAI SDK, and similar agent harnesses; check each tool's settings for its custom-endpoint option, since the labels differ. Any harness that calls tools needs the server started with `--enable-auto-tool-choice --tool-call-parser qwen4` (Part 3).

Claude Code is different: it speaks Anthropic's API format, not the OpenAI one. Point it at a translating proxy such as LiteLLM in front of `localhost:8000`, or at vLLM's own Anthropic-compatible endpoint if your build has one (test with a `curl` to `localhost:8000/v1/messages`). I have not tested either route with this setup.

The status bar (for example `20.1K/1M`, `15 t/s`) shows context used and generation speed. The warning that the model rejects reasoning effort `medium` is harmless. If thinking text appears inside replies, check whether `vllm serve --help=all | grep -i reasoning-parser` lists a `qwen4` option and add `--reasoning-parser qwen4`.

**Benchmark.** Run on the Colab machine:

```bash
vllm bench serve --model Qwen/Qwen4-35B-A3B --host localhost --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 256 \
  --num-prompts 20 --max-concurrency 4
```

Our result with `--enforce-eager`:

| Metric | Value |
| --- | --- |
| Requests | 20 ok, 0 failed |
| Output throughput | 97.6 tok/s (4 concurrent streams) |
| Total throughput (input + output) | 467 tok/s |
| Median TTFT | 153 ms (P99 609 ms) |
| Median time per output token | 40 ms (about 25 tok/s per stream) |

**Shutdown.** When you finish:

1. Close the SSH session on your PC.
2. On Colab run `!pkill -f "vllm serve"; pkill cloudflared`.
3. Choose Runtime > **Disconnect and delete runtime** only when you are completely done and willing to redo the whole setup. If you plan to come back, leave the runtime connected: deleting it loses the installed vLLM and the downloaded model, and everything starts over. Compute units keep running while it stays connected.

**Security.** The trycloudflare hostname is public, and sshd accepts a password as well as your key. Use a strong password, rerun cell C for a new hostname each session, and never publish the hostname. vLLM itself is only reachable through the SSH forward, so it needs no `--api-key` unless you expose port 8000 elsewhere. Colab's terms restrict some uses of tunnels and remote access, so check them before long runs.

## Errors we hit and their fixes

| Symptom | Cause | Fix |
| --- | --- | --- |
| Red pip resolver "ERROR" lines after install | Dependency warnings | Ignore; restart the session |
| Tokenizer `ValueError` about sentencepiece / tiktoken | Qwen4 ships a custom tokenizer | Add `--trust-remote-code`; installing the packages does not help |
| `Failed core proc(s): {}` during engine init | Vision encoder kernel is PTX-only and the driver supports CUDA 13.0, not 13.2 (`cudaErrorUnsupportedPtxVersion`) | Add `--limit-mm-per-prompt '{"image":0,"video":0}'` |
| Server load restarts from zero | Rerunning the start cell ran `pkill` on a healthy load | Start once; watch `tail -f /content/vllm.log` |
| `colab ssh` says "No active sessions found" | The `colab` CLI only sees sessions it created, not browser-started ones | Use colab-ssh with cloudflared (Part 2) |
| `websocket: bad handshake`, HTTP 502 | Tunnel pointed at port 22; sshd is on 2222 | Tunnel to `ssh://localhost:2222` and add your public key |
| Hermes HTTP 400: "auto" tool choice requires `--enable-auto-tool-choice` and `--tool-call-parser` | Server started without tool-calling flags | Add `--enable-auto-tool-choice --tool-call-parser qwen4` and restart |
| Python `LLM(...)` test and `vllm serve` clash | Both try to take 90% of GPU memory | Run only one at a time |
| High system RAM use while loading | Checkpoint loads through CPU, and the Engram/PLE embeddings are pinned in CPU memory | Normal; no action |
