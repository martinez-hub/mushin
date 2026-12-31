# The mushin paper

`mushin.tex` is the paper about `mushin`, written for
[arXiv](https://arxiv.org/), and `paper.bib` its references.

No measured number is typed into the paper. The scripts in `experiments/`
measure and save to `results/`; `experiments/report.py` writes `numbers.tex`
and `experiments/figures.py` draws `figures/` from what they saved. CI fails
when `numbers.tex` and `results/` disagree.

## Measure again

In a fresh environment, with the release the paper is about:

```bash
python -m venv /tmp/paper && . /tmp/paper/bin/activate
pip install "mushin-py[eval,viz]==0.23.1" scikit-learn hydra-joblib-launcher

cd paper/experiments
python overhead.py               # 20 min; run it alone on an idle machine
python crash.py                  # 25 min on 4 cores
python edits.py                  # 1 min
python calibration.py            # 10 min on 4 cores
python digits.py /tmp/digits     # 1 min
python model.py tla2tools.jar    # 2 min; Java 11+, see specs/launch-protocol/

python report.py
python figures.py
```

Every result file names the versions it was measured with. The timings and the
crash experiment vary from run to run; the others are seeded.

## Build it

```bash
paper/make_arxiv.sh              # needs latexmk and TeX Live 2023 or later
```

This writes `paper/build/mushin.pdf` and `paper/build/mushin-arxiv.tar.gz`, the
archive to upload, and checks that the archive compiles on its own. CI builds
the PDF on any change under `paper/` (`.github/workflows/paper-pdf.yml`) and
uploads it as an artifact.

## Before submitting

Only the author can do these:

- Read all of it, the references too. arXiv holds the author responsible for
  every line, whatever tools helped write it.
- Confirm or change the "Use of AI tools" section: arXiv asks authors to report
  significant use of such tools, and it must say what was in fact done.
- Add an affiliation and an ORCID to `\author`, or leave both out. arXiv wants an
  affiliation to be current and accurate.
- Get [endorsed](https://info.arxiv.org/help/endorsement.html) for the category,
  if this is a first paper there. `cs.LG` fits, cross-listed to `cs.SE` and
  `cs.MS`.
- Choose a license on the submission form, and set the date in `\date`.

Afterwards, add the arXiv identifier to `CITATION.cff` and the README.
