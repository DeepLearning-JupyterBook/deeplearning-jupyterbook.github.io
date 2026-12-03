# 0. Environment Setup

To run the notebooks of this book you need Python and a few libraries. There are two ways, and you can
start with the first one today and move to the second one later.

| | Google Colab (in the browser) | Your own computer |
|---|---|---|
| Installation | none | about 15 minutes |
| Good for | the first weeks, trying things out | larger projects, your own data and files |
| GPU | free tier offers one when available, with usage limits | only if your computer has a suitable one |
| Your files | the session is temporary | stay with you |

```{admonition} You do not need a GPU to get started
:class: tip
The [building blocks](../notebooks/networks_building_blocks.ipynb) and the
[quick start](../notebooks/quick_start.ipynb) are designed to run on an ordinary laptop CPU. Later chapters,
which train or download larger models, benefit a lot from a GPU.
```

## Option A: Google Colab

1. Open any notebook of this book.
2. Click the <i class="fas fa-rocket"></i> icon at the top of the page and choose **Colab**.
3. Sign in with a Google account, and run the cells with `Shift` + `Enter`.

To use a GPU, select **Runtime → Change runtime type** and pick a GPU.

The most important libraries (PyTorch, NumPy, matplotlib, OpenCV, scikit-image) are already installed in
Colab. If one is missing, install it from a notebook cell:

    %pip install <package-name>

```{admonition} Save your work
:class: warning
Changes to a notebook opened from this book are **not** saved automatically. Use
**File → Save a copy in Drive**. Files that your code creates disappear when the session ends.
```

---

## Option B: Your own computer

The steps are:

1. [Install `uv`](#install-uv), a tool that manages Python and packages.
2. [Download the book](#get-the-code).
3. [Create a virtual environment](#create-env).
4. [Install the packages](#install-packages).
5. [Check that everything works](#check-install).

(operating-systems)=
### Before you start: your operating system

````{tab-set}
```{tab-item} Windows
You can work **directly in Windows**: everything below works in **PowerShell**.

An alternative is the
[Windows Subsystem for Linux (WSL)](https://learn.microsoft.com/en-us/windows/wsl/install), a Linux system
inside Windows. It is a good choice if you plan to work on Linux [servers](server.md) later. Open
PowerShell as administrator, run `wsl --install`, restart, and then follow the **Linux** instructions
inside the Ubuntu terminal.
```

```{tab-item} macOS
Open the **Terminal** app. Computers with **Apple silicon** (M1 and later) can use their GPU through
PyTorch's `mps` device.

Recent PyTorch versions are **not available for older Intel Macs**. If you have one, we recommend Google
Colab.
```

```{tab-item} Linux
No special preparation is needed.
```
````

```{admonition} Using an NVIDIA GPU
:class: note
You only need an up-to-date **NVIDIA driver**. You do *not* have to install the CUDA Toolkit separately:
the PyTorch packages bring the CUDA libraries they need. With WSL, install the driver **in Windows only**,
not inside Linux.
```

(install-uv)=
### Step 1: Install `uv`

[`uv`](https://docs.astral.sh/uv/) is a fast tool that installs Python versions, creates virtual
environments and installs packages. It replaces several separate tools with one.

````{tab-set}
```{tab-item} macOS and Linux
    curl -LsSf https://astral.sh/uv/install.sh | sh
```

```{tab-item} Windows (PowerShell)
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```
````

**Close the terminal and open a new one**, then check the installation with `uv --version`. Other ways to
install it are listed in the [official instructions](https://docs.astral.sh/uv/getting-started/installation/).

(get-the-code)=
### Step 2: Get the code

With [Git](https://git-scm.com/downloads):

    git clone https://github.com/DeepLearning-JupyterBook/deeplearning-jupyterbook.github.io.git
    cd deeplearning-jupyterbook.github.io

Without Git, open the
[repository](https://github.com/DeepLearning-JupyterBook/deeplearning-jupyterbook.github.io), click
**Code → Download ZIP**, extract it, and move into the extracted folder in your terminal.

(create-env)=
### Step 3: Create a virtual environment

A **virtual environment** is a folder with its own Python packages. It does not affect the rest of your
system, each project can have its own, and if something breaks you can simply delete it and create a new
one.

````{tab-set}
```{tab-item} macOS and Linux
    uv venv ~/venvs/dlbook --python 3.12 --seed
    source ~/venvs/dlbook/bin/activate
```

```{tab-item} Windows (PowerShell)
    uv venv $HOME\venvs\dlbook --python 3.12 --seed
    & $HOME\venvs\dlbook\Scripts\Activate.ps1

If PowerShell refuses to run the activation script, allow local scripts once with
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` and try again.
```
````

* `--python 3.12` selects the Python version. If it is not on your computer, `uv` downloads it. The newest
  Python is not always supported by every library straight away, so it pays to choose the version yourself.
* `--seed` also puts `pip` into the environment.

After activation your terminal shows `(dlbook)` at the start of the line. Leave the environment with
`deactivate`.

```{admonition} Activate it every time
:class: important
Activate the environment **in every new terminal** before you install packages or start Jupyter.
Otherwise you are working in a different Python installation. You can activate the same environment in
several terminals at once.
```

```{admonition} Keep environments out of synced folders
:class: warning
Do not create a virtual environment inside a Dropbox, OneDrive, Google Drive or iCloud folder. It contains
thousands of files, only works on the computer that created it, and should never be committed to Git
either. That is why we put it in `~/venvs`.
```

(install-packages)=
### Step 4: Install the packages

From the folder of the book, with the environment activated:

    uv pip install -r requirements.txt --torch-backend=auto

`requirements.txt` lists the packages of this course. With `--torch-backend=auto`, `uv` looks at your
graphics card and driver and installs the matching version of PyTorch (the CPU version if there is no
supported GPU). If you want to choose yourself, replace `auto` with `cpu`, or use the selector on the
[PyTorch website](https://pytorch.org/get-started/locally/). The download can be large, especially for
the GPU version.

To install another package later:

    uv pip install <package-name>

A few later chapters need additional libraries. Their notebooks import them, so install them when you get
there.

(check-install)=
### Step 5: Check that everything works

Start JupyterLab:

    jupyter lab

Your browser opens. Create a new notebook, and run:

    import torch, torchvision

    print("PyTorch     :", torch.__version__)
    print("torchvision :", torchvision.__version__)

    if torch.cuda.is_available():
        print("GPU (CUDA)  :", torch.cuda.get_device_name(0))
    elif torch.backends.mps.is_available():
        print("GPU (Apple silicon, mps)")
    else:
        print("No GPU found, using the CPU. That is fine to get started.")

    x = torch.rand(3, 3)
    print(x @ x)

If this prints the versions and a 3×3 matrix, you are ready. Open
[Network's Building Blocks](../notebooks/networks_building_blocks.ipynb)!

---

## Using an editor

You can also work with notebooks in **VS Code** (with its Python and Jupyter extensions) or in
**PyCharm**. In both, you have to select the Python of your environment as the *interpreter* or *kernel*:

* macOS and Linux: `~/venvs/dlbook/bin/python`
* Windows: `venvs\dlbook\Scripts\python.exe` in your home folder

To make the environment show up by name in the list of Jupyter kernels, run this once while it is
activated:

    python -m ipykernel install --user --name dlbook --display-name "Python (dlbook)"

## Other tools

You may meet these elsewhere. Pick **one** tool per environment and stick with it.

````{dropdown} The built-in way: venv and pip
Python comes with the `venv` module, so there is nothing extra to install. (On Ubuntu and Debian you may
first need `sudo apt install python3-venv`.) On macOS and Linux:

    python3 -m venv ~/venvs/dlbook
    source ~/venvs/dlbook/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -r requirements.txt

On Windows, use `py -m venv $HOME\venvs\dlbook` and the activation command shown above.

This uses the Python version that is already installed. For a specific PyTorch build (CPU or a particular
CUDA version), first run the command given by the
[PyTorch selector](https://pytorch.org/get-started/locally/).

See also the
[official packaging guide](https://packaging.python.org/en/latest/guides/installing-using-pip-and-virtual-environments/).
````

````{dropdown} Conda
[Conda](https://docs.conda.io/) (for example through [Miniforge](https://github.com/conda-forge/miniforge))
is common in research labs, and also handles non-Python software:

    conda create -n dlbook python=3.12
    conda activate dlbook
    python -m pip install -r requirements.txt
````

## Good habits for your own projects

* **One environment per project.** Projects often need different versions.
* **Write down what you use** in a `requirements.txt`, or manage the project with a `pyproject.toml` and a
  lock file (see [uv projects](https://docs.astral.sh/uv/guides/projects/)). To record the exact versions
  that produced your results: `uv pip freeze > requirements-lock.txt`.
* **Treat environments as disposable.** Keep your code and your list of packages safe; the environment can
  always be rebuilt.

---

## Troubleshooting

````{dropdown} ModuleNotFoundError: No module named 'X'
Either the package is not installed, or Jupyter is using a different environment. Run
`import sys; print(sys.executable)` in a notebook: the path should point into `dlbook`. If it does, install
the package. Sometimes the package has a different name from the module:

| import | package to install |
|---|---|
| `cv2` | `opencv-python-headless` |
| `skimage` | `scikit-image` |
| `sklearn` | `scikit-learn` |
| `PIL` | `pillow` |
````

````{dropdown} Everything stopped working after an update of my operating system
A virtual environment depends on the Python installation it was created with. A system update can replace
that Python, and then the environment no longer finds its packages. Delete the environment folder
(`~/venvs/dlbook`) and repeat steps 3 and 4.
````

````{dropdown} error: externally-managed-environment
You are trying to install packages into the Python of your operating system, which recent systems protect.
Do not force it: activate your virtual environment first.
````

````{dropdown} My NVIDIA GPU is not found
1. Run `nvidia-smi` in a terminal. If it fails, install or update the NVIDIA driver.
2. In Python, check `torch.__version__`. A version ending in `+cpu` is the CPU-only build. Reinstall it:
   `uv pip install --reinstall torch torchvision --torch-backend=auto`
````

````{dropdown} ImportError: libGL.so.1 (Linux or WSL)
Some package installed the desktop version of OpenCV, which needs graphics libraries. Either install them
(`sudo apt install libgl1`), or keep only the headless version of OpenCV, as in our `requirements.txt`.
````
