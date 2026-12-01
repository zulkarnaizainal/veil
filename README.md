# Veil

Veil is a local desktop app for text steganography. It has a Tkinter GUI and
uses the Humanizer Q8_0 GGUF model by default, or GPT-2 Large. The optional
AI-text detector downloads its model the first time it is used.

## Install and run

Install 64-bit Python 3.11 or newer (before 3.15). Download the project ZIP
from GitHub and extract it, or clone the repository. Git is only needed for
cloning. The setup scripts create an isolated `.venv` and install the CPU
dependencies for the GUI, GGUF mode, GPT-2 Large, and the detector.

### Windows

From Command Prompt or PowerShell in the project folder, run:

```bat
install_windows.bat
.venv\Scripts\hf.exe download jialinyyzz/humanizer humanizer-12b-Q8_0.gguf --local-dir models
run_windows.bat
```

You can also double-click `install_windows.bat`, then run the model download
and double-click `run_windows.bat`. To use GPT-2 instead, skip the model
download and select `openai-community/gpt2-large` in the app.

### Linux

Install Python 3.11 or newer, its `venv` support, and Tkinter using your
distribution's package manager. On a recent Debian/Ubuntu release, for
example:

```sh
sudo apt install python3 python3-venv python3-tk
```

Then, from the project folder:

```sh
chmod +x install_linux.sh run_linux.sh
./install_linux.sh
.venv/bin/hf download jialinyyzz/humanizer humanizer-12b-Q8_0.gguf --local-dir models
./run_linux.sh
```

To use GPT-2 instead, skip the model download and select
`openai-community/gpt2-large` in the app.

The setup scripts install CPU builds by default; this avoids requiring a C++
compiler or GPU. Internet access is needed during setup. If setup fails, read
the error printed by the script. For GPU acceleration or other installation
options, see the
[llama-cpp-python instructions](https://github.com/abetlen/llama-cpp-python)
and [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Models

- **Humanizer Q8_0 (default):** from
  [jialinyyzz/humanizer](https://huggingface.co/jialinyyzz/humanizer). The
  download command above places it at the path Veil expects. The file is about
  12.7 GB; the model publisher recommends 32 GB of memory for Q8_0. It is not
  included in this source repository.
- **GPT-2 Large:** select `openai-community/gpt2-large` in the app. It is
  downloaded from Hugging Face the first time it is used.
- **AI-text detector:** downloads its model ensemble from Hugging Face on first
  use (about 2.2 GB).

The app initially points to the Humanizer Q8_0 path. You can also choose GPT-2
Large in the model selector. First use needs an internet connection and can
use several gigabytes of disk space.

## Optional: run Humanizer with llama.cpp server

This is a separate way to run the model; Veil's GUI does not connect to this
server. It loads the GGUF model directly. To run the server, first build a
separate `llama.cpp` checkout and put the model at
`llama.cpp/humanizer-model/humanizer-12b-Q8_0.gguf`. Then, from the
`llama.cpp` directory on Linux:

```sh
./build/bin/llama-server \
  -m ./humanizer-model/humanizer-12b-Q8_0.gguf \
  -c 4096 -np 1 -ngl 36 -t 6 \
  --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1.0 \
  --host 127.0.0.1 --port 8080
```

On Windows, run the `llama-server.exe` produced by your llama.cpp build with
the same options; the executable's build path depends on the CMake generator.
The server is bound to localhost and is only accessible from this computer.

Check and follow the license terms for each model before downloading or
redistributing it. Keep model weights and datasets out of GitHub unless you
have permission and intentionally want to distribute them.
