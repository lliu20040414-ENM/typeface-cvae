"""Assemble src/part*.py (percent-format cells) into notebooks/FontCVAE_Colab.ipynb.

`# %% [markdown]` starts a markdown cell (lines are un-commented), `# %%` starts a code cell.
The same source files can be run as a plain script for local testing.
"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
cells, kind, buf = [], None, []


def flush():
    global buf
    text = "\n".join(buf).strip("\n")
    if kind and text:
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n"))
            cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})
        else:
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": text.splitlines(True)})
    buf = []


for path in sorted(glob.glob(os.path.join(HERE, "src", "part*.py"))):
    for line in open(path, encoding="utf-8").read().split("\n"):
        if line.startswith("# %% [markdown]"):
            flush(); kind = "markdown"
        elif line.startswith("# %%"):
            flush(); kind = "code"
        else:
            buf.append(line)
    flush()

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = os.path.join(HERE, "notebooks", "FontCVAE_Colab.ipynb")
json.dump(nb, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(f"wrote {out} with {len(cells)} cells")
