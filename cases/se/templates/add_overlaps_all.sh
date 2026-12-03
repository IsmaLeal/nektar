#!/bin/bash
# add_overlaps_all.sh -- one add_overlaps.sbatch job for every DO run under /scratch/lealaske/nektar/cases/se/runs that still
# has its casefile.xml. Each job skips by itself the segments that already have O, have no measures file, or are
# still being written. Run on the JED login node:
#   bash ~/nektar/cases/se/templates/add_overlaps_all.sh
set -eu
ROOT=${ROOT:-/scratch/lealaske/nektar/cases/se/runs}
TPL=$(cd "$(dirname "$0")" && pwd)
for RUN in "$ROOT"/Re*/do_*; do
    [ -f "$RUN/casefile.xml" ] || { echo "skipped, no casefile.xml: $RUN"; continue; }
    ${SUBMIT:-sbatch} "$TPL/add_overlaps.sbatch" "$RUN"
done
