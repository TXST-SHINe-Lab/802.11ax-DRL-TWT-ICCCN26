# paper/: the HaLow TWT bench paper (IEEE conference format, as ICCCN'26)

The paper on running the hardware-constrained agent (`hw-constrained/`) on the Wi-Fi HaLow bench. It lives on the `paper-halow-bench` branch.

**The newest PDF** is on the `paper-draft` pre-release of this repository. GitHub builds it whenever a push changes `paper/` (`.github/workflows/paper.yml`). If a build fails, the LaTeX log is kept with that run on the Actions tab.

## Writing

```sh
git switch paper-halow-bench && git pull
# write in paper/sections/*.tex, then:
git add paper && git commit -m "paper: ..." && git push
```

- **Write in `sections/*.tex`.** Red `[TODO: ...]` in the PDF is what's left to write; blue is a remark. The `%` comments under each TODO hold the bench's facts and numbers for that section, and where they come from.
- **Leave `main.tex` mostly alone.** It holds the class, the authors and the order of the sections.
- **Don't edit `tables/*.tex` by hand.** `scripts/make_tables.py` writes them from the bench's logs, which are on the bench host (`~/probe/runs`). Run `make tables` there, then commit.
- **Figures go in `figures/`** (PDF or PNG). Then replace each `\figplaceholder{...}` box with `\includegraphics[width=\columnwidth]{figures/NAME}`.
- **`refs.bib`** has the ICCCN'26 paper and the standard references the text uses. Check every entry, and add related work you have read.
- **Local PDF:** `make` in `paper/`, if TeX Live (`latexmk`) or tectonic is installed.

For submission, set `\finaltrue` in `main.tex`. The build then fails at any TODO left, and the blue notes disappear.

This repository is public: everything pushed here, the PDF included, can be read by anyone.
