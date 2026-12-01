# Research paper build

The paper is written for LuaLaTeX. Install a TeX distribution containing
LuaLaTeX first; on macOS, BasicTeX is sufficient:

```bash
brew install --cask basictex
eval "$(/usr/libexec/path_helper)"
```

Then, from the repository root, compile it with:

```bash
mkdir -p output/pdf
lualatex -interaction=nonstopmode -halt-on-error \
  -output-directory=output/pdf paper/acrobot_rl_comparison.tex
BIBINPUTS="$PWD/paper:" bibtex output/pdf/acrobot_rl_comparison
lualatex -interaction=nonstopmode -halt-on-error \
  -output-directory=output/pdf paper/acrobot_rl_comparison.tex
lualatex -interaction=nonstopmode -halt-on-error \
  -output-directory=output/pdf paper/acrobot_rl_comparison.tex
```

The final document is `output/pdf/acrobot_rl_comparison.pdf`. Figures are loaded
from the experiment-generated vector PDFs in `results/study/figures/`.

Before university submission, update the author affiliation and replace the data
availability note with the final GitHub URL.

## IEEE conference version

`paper/ieee/acrobot_ieee.tex` is a two-column IEEE (`IEEEtran`) version of the
study. Its figures and tables are generated from the raw run records; rebuild
them first, then compile (Tectonic downloads the LaTeX packages it needs):

```bash
uv run python paper/ieee/build_assets.py
cd paper/ieee && tectonic acrobot_ieee.tex --outdir ../../output/pdf
```

The result is `output/pdf/acrobot_ieee.pdf`.

`paper/ieee/acrobot_report.tex` is the same content laid out as a project
report, with a title page, table of contents and lists of figures and tables.
Both documents read their text from `paper/ieee/content/`, so edit it there:

```bash
cd paper/ieee && tectonic acrobot_report.tex --outdir ../../output/pdf
```
