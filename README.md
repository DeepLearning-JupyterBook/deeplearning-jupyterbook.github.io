[![Jupyter Book Badge](https://raw.githubusercontent.com/executablebooks/jupyter-book/master/docs/images/badge.svg)](https://deeplearning-jupyterbook.github.io/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

# Deep Learning for Experimental Psychologists and Cognitive Neuroscientists

This [Jupyter Book](https://jupyterbook.org/) covers several deep-learning topics building slowly 
from basic concepts to more  advanced usages. The materials in this book initiated originally from 
the teaching syllabus for the  deep learning course taught at [Brain and Behaviour 
Master programme](https://www.uni-giessen.de/de/studium/studienangebot/master/mbb?set_language=de) 
taught at [Justus-Liebig University of Giessen](https://www.uni-giessen.de/jlyou/en/index.html). 
While some examples are tailored for *Experimental Psychologists* and *Cognitive Neuroscientists*, 
the content should be useful to anyone interested in deep learning.

# Building the Book

```bash
uv venv ~/venvs/dlbook --python 3.12 --seed
source ~/venvs/dlbook/bin/activate
uv pip install -r requirements.txt -r requirements-book.txt --torch-backend=auto
jupyter-book build .          # then open _build/html/index.html
ghp-import -n -p -f _build/html   # publish to GitHub Pages
```

Notebooks are not executed during the build, so run a notebook and save its outputs before building.

# Figures

* Figures live in `imgs/<chapter>/` and are drawn by the scripts in `tools/figures/`. Re-create all of
  them from the repository root with `python tools/figures/make_all.py`, or run a single script.
* In notebooks, link a figure with its full URL
  (`https://raw.githubusercontent.com/DeepLearning-JupyterBook/deeplearning-jupyterbook.github.io/master/imgs/...`),
  so that it also shows in Google Colab. While building, `_ext/local_images.py` uses your local file
  instead, so you can preview a new figure before pushing it. In Colab it appears after the push.
* Use PNG or GIF. (GitHub does not serve raw SVG files as images.)

# Open Source

All the materials in this repository is freely available under the GNU [General Public License 
(GNU GPL)](LICENSE).