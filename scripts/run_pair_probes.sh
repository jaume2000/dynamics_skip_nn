#!/bin/bash
# Run the stage-3 probes of the paper for one checkpoint pair, one stage at a time.
#
#   PAIR=s0 bash scripts/run_pair_probes.sh                 # every stage, in order
#   PAIR=s0 bash scripts/run_pair_probes.sh n500 undo       # selected stages
#   PAIR=s1 bash scripts/run_pair_probes.sh robust          # what App. seeds needs
#
# PAIR selects the untied/tied checkpoints and the output root (utils/checkpoints.py).
# Stages run serially. On a workstation (no SLURM) every stage runs inside a systemd
# user scope with a hard memory cap, so a stage that overgrows RAM is killed instead of
# freezing the machine (16 GB laptops: keep MEM_MAX=9G, N500_BS=4, VAL_NUM_WORKERS<=6).
#
# Stages (cheapest first; GPU time on an RTX 4070 Laptop in brackets):
#   n500       feature maps R=1/R=100/bilinear on the 500 images        [~1 h]
#   rho        trained mean relative step rho (App. D, sets g*)          [min]
#   undo       integer-time states + Gram audit (Sec. 4.3, App. H)       [~30 min]
#   transport  basis-free transport statistics (Tab. coherence)          [~20 min]
#   kinematics kinematics summary (Tab. kinematics)                      [CPU]
#   pooled     pooled per-coordinate dynamics (App. H figure)            [~20 min]
#   pca        hero trajectories cache (Fig. 1)                          [~10 min]
#   solver     endpoint agreement across solvers (App. C, N=32)          [min]
#   randinit   random-init convergence table (App. D)                    [~20 min]
#   prefix     frozen-decoder prefixes, native and R=20 (Sec. 5)         [~1 h]
#   cnx        full-validation sweep (CNX_SET=paper) [~40 h here; use jobs/run_cnx_sweep.sh]
#   eq         equispaced subsets (App. E, Fig. block evals)             [~15 min]
#   gstar      pick g* from rho (needs rho; writes gstar.json)            [~10 min]
#   ablate     zero / mean the 1st and 2nd stage-3 exit channels         [~1 h]
#   top2       uniform top-2 sensitivity (n500 _ignore2, undo, transport, kinematics)
#   robust     n500 rho undo transport kinematics prefix (second pair; sweeps on Leonardo)
set -uo pipefail
cd "$(dirname "$0")/.."

export PAIR="${PAIR:-s0}"
export VAL_NUM_WORKERS="${VAL_NUM_WORKERS:-6}"
MEM_MAX="${MEM_MAX:-9G}"
N500_BS="${N500_BS:-4}"
OUT="$(python -c 'from utils.checkpoints import outputs_root; print(outputs_root())')"
PROBE="$(python -c 'from utils.checkpoints import probe_root; print(probe_root())')"
LOG="${PROBE}/logs"  # IGNORE_TOP_K=2 logs go under top2/
mkdir -p "${LOG}"
python -c 'from utils.checkpoints import describe; print(describe())'

# Reuse the legacy tied outputs only on the machine that holds them (not with PROBE_OUTPUTS_BASE).
if [[ "${PAIR}" == "s0" && -z "${PROBE_OUTPUTS_BASE:-}" ]]; then
  python scripts/link_tied_outputs.py > "${LOG}/link_tied_outputs.log"
fi

run() {
  local name="$1"; shift
  echo "[$(date '+%F %T')] start ${name}"
  if [[ -z "${SLURM_JOB_ID:-}" ]] && command -v systemd-run > /dev/null; then
    systemd-run --user --scope -p MemoryMax="${MEM_MAX}" -p MemorySwapMax=0 --quiet \
      nice -n 5 "$@" > "${LOG}/${name}.log" 2>&1
  else
    "$@" > "${LOG}/${name}.log" 2>&1
  fi
  local rc=$?
  echo "[$(date '+%F %T')] end   ${name} rc=${rc}"
  return ${rc}
}

# s0 reuses the tied R=20 prefixes of the legacy run (same tied checkpoint).
PREFIX_R20_MODELS="shared convnext"
[[ "${PAIR}" == "s0" ]] && PREFIX_R20_MODELS="convnext"
# Evaluated per stage: stage gstar may change g* (gstar.json) during the same pipeline.
gstar_runs() { python -c 'from utils.checkpoints import rand_tag as r; print(f"{r()}_R1 {r()}_R100")'; }

stage_n500() {
  run n500 python scripts/feature_map_explorer.py --suite n500 --max-batch-size "${N500_BS}" --only \
    convnext_R1_ES1_N500 convnext_R1_ES1_N500_ignore1 \
    convnext_R100_ES0.01_N500 convnext_R100_ES0.01_N500_ignore1 \
    convnext_R100_ES0.01_bilinear_N500 convnext_R100_ES0.01_bilinear_N500_ignore1 \
    convnext_shared_D9_ES1_N500 convnext_shared_D9_ES1_N500_ignore1 \
    convnext_shared_D900_ES0.01_N500 convnext_shared_D900_ES0.01_N500_ignore1
}
stage_rho()        { run rho python scripts/random_init_convergence.py --models blocks tied --gains \
                       --out "${OUT}/random_init_convergence/trained_rho.csv"; }
stage_undo()       { run undo_integrate python scripts/undo_geometry_audit.py integrate --runs \
                       shared_R1 shared_R100 convnext_R1 convnext_R100 rand_g1_R1 rand_g1_R100 $(gstar_runs) \
                     && run undo_analyze python scripts/undo_geometry_audit.py analyze; }
stage_transport()  { run transport python scripts/transport_coherence.py; }
stage_kinematics() { run kinematics python scripts/kinematics_summary.py; }
stage_pooled()     { run pooled python paper/scripts/pooled_feature_dynamics.py; }
stage_pca()        { run pca python paper/scripts/plot_trajectory_pca.py --model convnext --repeats 100; }
stage_solver()     { run solver python scripts/compare_solver_convergence.py --ignore-top-k "${IGNORE_TOP_K:-1}"; }
stage_randinit()   { run randinit python scripts/random_init_convergence.py --models blocks tied \
                       --gains 0.25 0.5 1 "$(python -c "from utils.checkpoints import g_star_untied as g; print(g())")" 2 4 8; }
stage_prefix()     { run prefix_native python scripts/prefix_s4_head_acc.py --no-plot \
                     && for m in ${PREFIX_R20_MODELS}; do
                          run "prefix_R20_${m}" python scripts/prefix_s4_head_acc.py --R 20 --no-plot --only "${m}" || return 1
                        done; }
stage_cnx()        { run cnx env CNX_SET=paper python scripts/convnext_interpolation.py; }
stage_eq()         { run eq python paper/scripts/plot_block_evals.py --eval-only; }
stage_gstar()      { run gstar python scripts/select_gstar.py; }
stage_ablate()     { run ablate python scripts/late_channel_ablation.py --models ${ABLATE_MODELS:-untied tied}; }
# Top-2 sensitivity: same pipeline with the two dominant channels removed (IGNORE_TOP_K=2),
# written under <pair root>/top2/. Needs the plain n500 runs (stage n500) first.
stage_top2() {
  run top2_n500 python scripts/feature_map_explorer.py --suite n500 --max-batch-size "${N500_BS}" --only \
      convnext_R1_ES1_N500 convnext_R1_ES1_N500_ignore2 \
      convnext_R100_ES0.01_N500 convnext_R100_ES0.01_N500_ignore2 \
      convnext_shared_D9_ES1_N500 convnext_shared_D9_ES1_N500_ignore2 \
      convnext_shared_D900_ES0.01_N500 convnext_shared_D900_ES0.01_N500_ignore2 \
  && run top2_undo_integrate env IGNORE_TOP_K=2 python scripts/undo_geometry_audit.py integrate --runs \
      shared_R1 shared_R100 convnext_R1 convnext_R100 rand_g1_R1 rand_g1_R100 $(gstar_runs) \
  && run top2_undo_analyze env IGNORE_TOP_K=2 python scripts/undo_geometry_audit.py analyze \
  && run top2_transport env IGNORE_TOP_K=2 python scripts/transport_coherence.py \
  && run top2_kinematics env IGNORE_TOP_K=2 python scripts/kinematics_summary.py
}
# Full-validation refinement curves of the second pair run on Leonardo:
# MODE=s1 jobs/run_cnx_sweep.sh.
stage_robust() {
  stage_n500 && stage_rho && stage_undo && stage_transport && stage_kinematics && stage_prefix
}

ALL=(n500 rho gstar undo transport kinematics pooled pca solver randinit prefix eq ablate)
STAGES=("$@")
[[ ${#STAGES[@]} -eq 0 ]] && STAGES=("${ALL[@]}")
for s in "${STAGES[@]}"; do
  "stage_${s}" || { echo "stage ${s} failed; see ${LOG}"; exit 1; }
done
