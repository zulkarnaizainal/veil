# Veil

Veil is a local desktop app for text steganography. It has a Tkinter GUI and
uses the Humanizer Q8_0 GGUF model by default, or GPT-2 Large. The optional
AI-text detector downloads its model the first time it is used.

## Quick install

Install 64-bit Python 3.11 or newer (before 3.15). Download the project ZIP
from GitHub and extract it, or clone the repository. Git is only needed for
cloning. The setup scripts create an isolated `.venv` and install the CPU
dependencies for the GUI, GGUF mode, GPT-2 Large, and the detector.

### Windows

Double-click `install_windows.bat`, wait for setup to finish, then double-click
`run_windows.bat`. You can also run both files from Command Prompt or
PowerShell while in the project folder:

```bat
install_windows.bat
run_windows.bat
```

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
./run_linux.sh
```

The setup scripts install CPU builds by default; this avoids requiring a C++
compiler or GPU. Internet access is needed during setup. If setup fails, read
the error printed by the script. For GPU acceleration or other installation
options, see the
[llama-cpp-python instructions](https://github.com/abetlen/llama-cpp-python)
and [PyTorch installation guide](https://pytorch.org/get-started/locally/).

## Models

- **Humanizer Q8_0 (default):** download the model from
  [jialinyyzz/humanizer](https://huggingface.co/jialinyyzz/humanizer). After
  running the setup script, download it into the expected folder:

  Windows:

  ```bat
  .venv\Scripts\hf.exe download jialinyyzz/humanizer humanizer-12b-Q8_0.gguf --local-dir models
  ```

  Linux:

  ```sh
  .venv/bin/hf download jialinyyzz/humanizer humanizer-12b-Q8_0.gguf --local-dir models
  ```

  The file is about 12.7 GB; the model publisher recommends 32 GB of memory
  for Q8_0. It is not included in this source repository.
- **GPT-2 Large:** select `openai-community/gpt2-large` in the app. It is
  downloaded from Hugging Face the first time it is used.
- **AI-text detector:** downloads its model ensemble from Hugging Face on first
  use (about 2.2 GB).

The app initially points to the Humanizer Q8_0 path. You can also choose GPT-2
Large in the model selector. First use needs an internet connection and can
use several gigabytes of disk space.

Check and follow the license terms for each model before downloading or
redistributing it. Keep model weights and datasets out of GitHub unless you
have permission and intentionally want to distribute them.

## Publish your source on GitHub

1. Create a new, empty repository on GitHub.
2. In this project folder, review the files before staging. The `.gitignore`
   excludes the virtual environment, model weights, datasets, and the large
   `llama.cpp` checkout. The required Humanizer prompt format is included as
   `humanizer_prompt_format.json`.
3. Initialize and push the source:

   ```sh
   git init -b main
   git add .
   git status --short
   git diff --cached --stat
   ```

   Check the staged list and sizes. Do not continue if it contains private
   files, model weights, datasets, or credentials.

   ```sh
   git commit -m "Publish Veil source"
   git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   git push -u origin main
   ```

Replace the remote URL with the one GitHub shows for your new repository. To
share a downloadable Windows app rather than source, you would also need to
build and test a Windows release; the commands above publish source code, not
an installer.
