"""Use the repository's own copy of an image while building the book.

Notebooks must refer to figures with an absolute URL, otherwise the figures do not
show up when a notebook is opened in Google Colab (Colab only downloads the
notebook file, not the folder next to it).

While *building the book*, however, we want the local file in ``imgs/``:

* new figures can be previewed before they are committed and pushed;
* Sphinx copies them into the book, so the published pages never depend on an
  external link.

This extension therefore replaces the URL prefix below with the local ``/imgs/``
folder just before each page is parsed. The source files are not modified.
"""

from pathlib import Path
import re

from sphinx.errors import ExtensionError

REMOTE_PREFIX = (
    "https://raw.githubusercontent.com/DeepLearning-JupyterBook/"
    "deeplearning-jupyterbook.github.io/master/imgs/"
)


def _use_local_images(app, docname, source):
    for name in re.findall(re.escape(REMOTE_PREFIX) + r"([\w\-./]+)", source[0]):
        if not (Path(app.srcdir) / "imgs" / name).is_file():
            raise ExtensionError(f"{docname}: figure 'imgs/{name}' does not exist")
    source[0] = source[0].replace(REMOTE_PREFIX, "/imgs/")


def setup(app):
    app.connect("source-read", _use_local_images)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
