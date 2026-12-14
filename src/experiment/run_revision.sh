#!/usr/bin/env bash
# Re-run every post-processing result of the revision into the current RUN_ID (run_revision).
#
# The segmentation masks, the GT and the GSD inference are inputs and are not touched. Everything
# downstream of LaneStitcher is recomputed here, in the order the plan (§12) lists the steps and
# with never more than five processes alive: the server is shared.
#
#   1  parameter sweep (validation grid, per-class extension, other models, test)   5 workers
#   2  component ablation, the five conditions the sweep does not produce            5 procs
#   3  resolution study x2/x3/x4, the baseline, LaneStitch validation condition     5 procs
#   4  LaneStitch test condition, full/full_m2 ablation, baseline conditions,
#      smoothing displacement                                                        5 procs
#   5  original-GT re-scoring, bootstrap, Table VII causes, parameter dump           5 procs
#   6  per-stage error census                                                        5 workers
#   7  tables and figures, status document                                           serial
#
# Copied from a previous run because they do not depend on the post-processing: the GT
# consolidation statistics (gt/*/test), the model parameter counts and the runtime measurement.
#
# Usage (from src/, after `python experiment/new_run.py --apply`):
#     nohup bash experiment/run_revision.sh [previous RUN_ID] > /dev/null 2>&1 &
#
# Re-running the script skips every job that _pipeline_logs/status.txt records as successful.
set -u
cd "$(dirname "$0")/.."
export PATH="$PWD/../.venv/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MAXJOBS=5

PREV=${1:-20260814-1}
RES=$(python -c 'import _bootstrap, config as c; print(c.RESULT_PATH)')
ROOT=$(python -c 'import _bootstrap, config as c; print(c.DATA_ROOT)')
OLD="$ROOT/results/$PREV"
LOG="$RES/_pipeline_logs"
STATUS="$LOG/status.txt"
mkdir -p "$LOG"
touch "$STATUS"
echo "[$(date '+%F %T')] pipeline start -> $RES (copies from $OLD)" | tee -a "$LOG/pipeline.log"

run() {   # run NAME cmd... : background job, exit code recorded in status.txt.
          # A job already recorded as successful is skipped, so the script can be re-run after
          # an interruption: delete a job's line from status.txt to force it.
    local name=$1; shift
    if grep -qx "$name 0" "$STATUS"; then
        echo "[$(date '+%F %T')] $name already done, skipped" | tee -a "$LOG/pipeline.log"
        return
    fi
    ( "$@" > "$LOG/$name.log" 2>&1; echo "$name $?" >> "$STATUS" ) &
}
barrier() {   # wait for every job of the stage, abort the pipeline on the first failure
    wait
    echo "[$(date '+%F %T')] stage '$1' done" | tee -a "$LOG/pipeline.log"
    if grep -qv ' 0$' "$STATUS"; then
        echo "[$(date '+%F %T')] FAILED jobs:" | tee -a "$LOG/pipeline.log"
        grep -v ' 0$' "$STATUS" | tee -a "$LOG/pipeline.log"
        exit 1
    fi
}
copy_inputs() {
    mkdir -p "$RES/gt/v1_0_original" "$RES/gt/v1_2_consolidated"
    cp -rn "$OLD/gt/v1_0_original/test" "$RES/gt/v1_0_original/"
    cp -rn "$OLD/gt/v1_2_consolidated/test" "$RES/gt/v1_2_consolidated/"
    cp -n "$OLD/num_params.csv" "$RES/"
    cp -rn "$OLD/runtime" "$RES/"
}

copy_inputs
GT_V10="$ROOT/coco/annotations/instances_test2017_v1_0.json"

# 1. sweep ------------------------------------------------------------------------------------
run sweep python experiment/run_parallel_sweep.py
barrier sweep

# 2. ablation conditions that need their own detection ----------------------------------------
for combo in base res res_ref ref mrg; do
    run "ablation_$combo" python experiment/run_ablation.py --split test --combo "$combo"
done
barrier ablation

# 3. resolution study, baseline, LaneStitch validation condition -------------------------------
for f in 2 3 4; do
    run "gsd_x$f" python experiment/run_gsd.py --factor "$f"
done
run baseline_b2 python baselines/b2_skeldp.py
run collect_ls_val python experiment/collect_condition.py --from-sweep --split validation
barrier resolution-baseline

# 4. LaneStitch test condition, sweep-reusing ablation rows, baseline conditions, smoothing -----
run collect_ls_test python experiment/collect_condition.py --from-sweep --split test
run ablation_full python experiment/run_ablation.py --split test --combo full full_m2
run collect_b2_val python experiment/collect_condition.py \
    --pred "$RES/methods/b2_skeldp/validation/coco_pred.json" --kind methods --key b2_skeldp --split validation
run collect_b2_test python experiment/collect_condition.py \
    --pred "$RES/methods/b2_skeldp/test/coco_pred.json" --kind methods --key b2_skeldp --split test
run smoothing python experiment/measure_smoothing.py --split test
barrier conditions

# 5. original-GT re-scoring, statistics, parameter dump ---------------------------------------
run gt_ls python experiment/collect_condition.py --pred "$RES/methods/lanestitch/test/coco_pred.json" \
    --kind gt --key v1_0_original/lanestitch --split test --gt "$GT_V10" --skip-geometry
run gt_b2 python experiment/collect_condition.py --pred "$RES/methods/b2_skeldp/test/coco_pred.json" \
    --kind gt --key v1_0_original/b2_skeldp --split test --gt "$GT_V10" --skip-geometry
run bootstrap python experiment/bootstrap_compare.py --split test
run bootstrap_region python experiment/bootstrap_compare.py --split test --regions
run table7_causes python experiment/table7_causes.py --split test
barrier statistics
run dump_params python experiment/dump_params.py
barrier params

# 6. per-stage error census (5 workers) --------------------------------------------------------
run stage_errors python experiment/stage_errors.py --split test
barrier stage-errors

# 7. tables, figures, status -------------------------------------------------------------------
for n in 1 2 3 4 5 6 7 8; do
    run "table_$n" python "tables/table_$n.py"
    wait
done
for n in 1 3 5 6 7 8 9 10 11; do
    run "figure_$n" python "figures/figure_$n.py"
    wait
done
barrier tables-figures
run write_status python experiment/write_status.py
barrier status
echo "[$(date '+%F %T')] pipeline complete" | tee -a "$LOG/pipeline.log"
