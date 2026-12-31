#!/usr/bin/env bash
# Build the PDF and the archive to upload to arXiv: mushin.tex and the files it
# reads, nothing else. The .bbl goes with it, so arXiv need not run BibTeX. The
# archive is then compiled on its own in an empty directory, as arXiv will.
#
#   paper/make_arxiv.sh [output directory]     # paper/build unless given
set -euo pipefail
out=${1:-$(dirname "$0")/build}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cd "$(dirname "$0")"
python3 experiments/report.py --check
latexmk -pdf -interaction=nonstopmode -halt-on-error mushin.tex
# mtime, owner and order fixed, so the same source gives the same archive.
tar --sort=name --mtime=2026-01-01 --owner=0 --group=0 --numeric-owner -cf - \
  mushin.tex mushin.bbl numbers.tex paper.bib figures/architecture.tex \
  tutorial/digits.py tutorial/analyze.py tutorial/cluster.py \
  results/tutorial/dataset.txt results/tutorial/killed.txt \
  results/tutorial/changed.txt results/tutorial/means.txt \
  results/tutorial/compare.txt results/tutorial/record.txt |
  gzip -n > "$out/mushin-arxiv.tar.gz"
check=$(mktemp -d)
trap 'rm -rf "$check"' EXIT
tar -xzf "$out/mushin-arxiv.tar.gz" -C "$check"
for _ in 1 2 3; do
  (cd "$check" && pdflatex -interaction=nonstopmode -halt-on-error mushin.tex > run.log)
done
if grep -E "undefined|multiply defined|Rerun to get" "$check/mushin.log"; then
  echo "the archive does not compile cleanly on its own" >&2
  exit 1
fi
cp "$check/mushin.pdf" "$out/mushin.pdf"
echo "wrote $out/mushin.pdf and $out/mushin-arxiv.tar.gz"
