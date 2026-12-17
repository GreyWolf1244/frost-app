# Frost

Frost is a calm, frosted-glass place to talk: create a room, share the 6-character code, and chat by text or voice. Rooms are peer-to-peer and vanish when everyone leaves.

This repo is the **desktop app** for Windows and macOS, built with [Tauri 2](https://v2.tauri.app). It adds things a browser tab can't do:

- **On-device dictation.** Hold <kbd>Ctrl</kbd>+<kbd>Space</kbd> anywhere, even when Frost isn't the front window, talk, and let go. Speech is transcribed locally by **NVIDIA Parakeet TDT 0.6B v2** (int8) running in [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). <kbd>Alt</kbd>+<kbd>D</kbd> or the mic button toggles dictation instead.
- **Smart cleanup.** Your words are sent the moment they're transcribed. Then a small local model (**Qwen2.5 1.5B Instruct**, Q4_K_M, via [llama.cpp](https://github.com/ggml-org/llama.cpp)) takes a quick pass: it fixes misheard words using the chat for context and drops filler, stutters and false starts, without changing what you meant. If it fixed something, the sent message is quietly edited (everyone sees a small "edited" tag). If it thinks something is off but can't tell what, you get a gentle "You may want to review the message you sent" alert with an **Edit** button.
- **Edit your messages.** Hover one of your messages and click the pencil, or press <kbd>↑</kbd> in an empty message box to edit your last one.
- **Native notifications** for new messages while Frost is in the background.

Desktop and browser users can be in the same room. The desktop app speaks the same PeerJS protocol as the web version (`frostroom-<CODE>` room IDs, the same message format, the same TURN relay).

## Privacy

Everything to do with your voice happens on your computer. Audio is captured, transcribed and cleaned up locally, and is never uploaded. There are no paid APIs, accounts or analytics.

What does use the network:
- Chat and voice go peer-to-peer over WebRTC. The free public PeerJS server introduces peers, and a TURN relay (Metered) forwards traffic only when a direct connection isn't possible.
- The two voice models are downloaded once, on first run, from GitHub (sherpa-onnx releases) and Hugging Face (Qwen).

## Voice models

Models aren't in the installer. On first run Frost shows a **Download voice models** screen with progress. Downloads resume where they left off if paused or interrupted, and each file is checked against a pinned SHA-256 before it's used.

| Model | Used for | Download | On disk |
|---|---|---|---|
| [Parakeet TDT 0.6B v2, int8](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8.tar.bz2) (English) | speech to text | 460 MB | 661 MB |
| [Qwen2.5-1.5B-Instruct Q4_K_M GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) | cleanup pass | 1.12 GB | 1.12 GB |
| **Total** | | **≈1.6 GB** | **≈1.8 GB** |

They're stored in Frost's app data folder:
- Windows: `%APPDATA%\app.frost.desktop\models`
- macOS: `~/Library/Application Support/app.frost.desktop/models`

Once loaded they use roughly 2 GB of RAM together. The cleanup pass uses greedy decoding with a short token budget and stays loaded, so it usually lands within a second or two of the raw message. You can turn it off in Settings (Smart cleanup).

## Installing

Grab the installer for your platform from [Releases](../../releases):

- **Windows (x64)**: `Frost_<version>_x64-setup.exe` or `Frost_<version>_x64_en-US.msi`
- **macOS Apple Silicon**: `Frost_<version>_aarch64.dmg`
- **macOS Intel**: `Frost_<version>_x64.dmg`

The builds aren't code-signed yet, so the OS will warn you the first time:

- **Windows SmartScreen** ("Windows protected your PC"): click **More info**, then **Run anyway**.
- **macOS** ("Frost can't be opened because Apple cannot check it"): open the DMG, drag Frost to Applications, then **right-click (or Control-click) Frost > Open**, and click **Open** in the dialog. You only need to do this once. On macOS 15 and later, if there's no Open button, go to **System Settings > Privacy & Security**, scroll down, and click **Open Anyway** next to Frost.
- macOS will ask for **microphone** access the first time you dictate or join voice.
- On macOS, <kbd>Ctrl</kbd>+<kbd>Space</kbd> is also the system shortcut for switching input sources. If you use that, turn it off (or change it) in **System Settings > Keyboard > Keyboard Shortcuts > Input Sources**, or use <kbd>Alt</kbd>/<kbd>Option</kbd>+<kbd>D</kbd> in Frost.

## Building

Requirements: Rust (stable), Node.js 20+, CMake, and a C/C++ toolchain (Visual Studio 2022 Build Tools on Windows, Xcode Command Line Tools on macOS). On Windows, `bindgen` needs LLVM/libclang (`winget install LLVM.LLVM`).

```bash
npm install
npm run dev      # run Frost in development
npm run build    # build installers into src-tauri/target/release/bundle
```

The first build takes a while: the `sherpa-onnx` crate downloads prebuilt static sherpa-onnx + onnxruntime libraries for your platform, and `llama-cpp-2` compiles llama.cpp from source. On Windows the C runtime is linked statically (`src-tauri/.cargo/config.toml`) to match the prebuilt sherpa-onnx libraries, so the app doesn't need the VC++ redistributable.

### Continuous integration

`.github/workflows/build.yml` builds on every push to `main` and on `v*` tags:

- Windows x64: NSIS `.exe` and `.msi`
- macOS arm64 (Apple Silicon) and x64 (Intel): `.dmg` and `.app`

Installers are attached to a draft GitHub Release named after the version in `package.json`. Pushing a `v*` tag publishes it.

### Web version

`ui/index.html` is the single source for the interface. Desktop-only features switch on when it runs inside Tauri. `npm run web` writes `web/index.html`, the browser build (PeerJS and the Inter font from CDNs instead of bundled copies), ready to drop into the GitHub Pages site.

## Project layout

```
ui/                 shared interface (HTML/CSS/JS), bundled PeerJS + Inter font
web/index.html      browser build generated from ui/
src-tauri/src/
  lib.rs            app setup, commands, global shortcut, notifications
  audio.rs          microphone capture (cpal) -> 16 kHz mono
  stt.rs            Parakeet via sherpa-onnx
  llm.rs            cleanup pass via llama.cpp
  models.rs         first-run model downloads (resume + SHA-256)
```

## Protocol notes

Messages are JSON objects with a `t` field, relayed through the room host:

- `{t:"hello", name}`, `{t:"members", list}`, `{t:"chat", id, text}`, `{t:"typing", on}`, `{t:"state", inVoice, muted}`, `{t:"name", name}`, `{t:"sys", text}`
- **New:** `{t:"edit", id, text}`. A sender edits their own message `id`. The host only relays an edit from the peer that originally sent that message, adding `from`. Receivers replace the text and show "edited". Older clients ignore it.

## Roadmap

- Android (Tauri 2 mobile; sherpa-onnx ships Android libraries and the Rust code is already mobile-ready)
- Code signing and notarization
- Voice activity detection for long, hands-free dictation
