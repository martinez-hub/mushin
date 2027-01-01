# The mushin technical report

`mushin.tex` is the report about `mushin`, written for
[arXiv](https://arxiv.org/), and `paper.bib` its references.

No measured number and no program output is typed into it:

| Folder | What it holds | What it gives |
| --- | --- | --- |
| `tutorial/` | the study of Section 3, `session.py`, which runs it as described, and `claims.py`, which checks the section's other statements | `results/tutorial.json`, the outputs shown (`results/tutorial/`) and `results/claims.json` |
| `comparison/` | the study of Section 5 in each tool, `probes.py`, which puts them all through the same tests, and `more_edits.py`, which makes four more changes for four of them | `results/comparison/`, `results/more_edits.json` |
| `experiments/` | the measurements of Section 6 | `results/overhead.json`, `crash.json`, `edits.json` |

`experiments/report.py` writes `numbers.tex` from `results/`. CI fails when the
two disagree, when the results come from different versions, or when a claim of
the text that rests on them no longer holds.

## Measure again

In a clone of this repository and a fresh environment, with the release the
report is about and the versions it was measured with. Without Hydra's, pip may
take a pre-release, which `hydra-joblib-launcher` allows.

```bash
python3.13 -m venv /tmp/paper && . /tmp/paper/bin/activate
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install "mushin-py[eval,slurm]==0.23.4" hydra-core==1.3.8 omegaconf==2.3.1 \
    hydra-joblib-launcher numpy==2.6.0 scipy==1.18.1 xarray==2026.12.0 scikit-learn==1.10.0 \
    psutil ipython pipefunc==0.94.0 "xyzpy[plotting]==1.3.5" h5netcdf

cd paper/experiments
python overhead.py               # 16 min; run it alone on an idle machine
python crash.py                  # 25 min on 4 cores
python edits.py                  # 1 min
python ../tutorial/session.py    # 4 min; needs an idle SLURM on this machine
python ../tutorial/claims.py     # 3 min; the same
export ENVS=/tmp/envs            # an environment for each tool goes here
../comparison/run_all.sh         # 45 min; needs uv
python ../comparison/more_edits.py   # 3 min

python report.py
```

As root, `tests/slurm_cluster/start.sh` starts a SLURM for this; it overwrites
`/etc/slurm`, and its first lines name the packages it needs. Every result file names the versions it was measured with. The timings and the
crash experiment vary from run to run. The others find the same again: `git diff`
then shows only dates, run ids, commits and generated file names. For the
comparison, run it once more on the same computer and compare the two:

```bash
RESULTS=/tmp/again ../comparison/run_all.sh
python report.py --against /tmp/again
```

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
