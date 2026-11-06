# vLLM prototype

Implementation of VerifiedKV in vLLM 0.29, used for the latency and throughput results in the paper.

| Path | Contents |
|---|---|
| `offload_package/` | Host offload, staging, scoring and the VerifiedKV decision kernels |
| `skylight/` | vLLM sparse attention backend |
| `vllm-0.29.0/` | Modified copy of vLLM 0.29.0 |
| `benchmarks/` | Benchmark runners and result tools |
| `launchers/` | Scripts for the RULER, LOFT and batch scaling runs |

Results are in `../results/systems/`. Setup for the paper: NVIDIA H200, Qwen3-4B-Instruct-2507, 16x.

## Status

Build instructions are not available yet. The prototype also needs the `skylight_kernels` package, which is not yet public.

## Reproducing the results

The launchers run from `benchmarks/` and need `numactl`. Each takes a run name, a GPU and its NUMA node. Finished rows are
skipped. Set `PYTHON` to the interpreter of the serving environment. `L` below is `serving/launchers`.

RULER-32K, 50 rows per task:

```bash
for spec in "2 0 niah_multikey_3" "3 0 qa_1" "5 2 niah_multivalue" "6 2 cwe"; do
  DATASET=xAlg-AI/att-hub-ruler-32k MAXLEN=46000 bash $L/run_ruler_sweep.sh r32sweep $spec 0:50 &
done; wait
DATASET=xAlg-AI/att-hub-ruler-32k MAXLEN=46000 ARMS=dense bash $L/run_ruler_sweep.sh r32sweep 2 0 qa_1 0:50
```

RULER-128K, 10 rows per task:

```bash
bash $L/run_ruler_sweep.sh r128sweep 3 0 qa_1 &
bash $L/run_ruler_sweep.sh r128sweep 5 2 niah_multivalue &
MAXLEN=200000 STAGING_SLOTS=400 bash $L/run_ruler_sweep.sh r128sweep 2 0 niah_multikey_3 &
MAXLEN=200000 STAGING_SLOTS=400 bash $L/run_ruler_sweep.sh r128sweep 6 2 cwe &
wait
```

Batch scaling (`CONTEXT=128k` for RULER-128K):

```bash
bash $L/run_batch_scaling.sh bscale 2 0 vkv 0.05 &
bash $L/run_batch_scaling.sh bscale 3 0 vkv 0.5 &
bash $L/run_batch_scaling.sh bscale 5 2 recall &
bash $L/run_batch_scaling.sh bscale 6 2 evict &
wait
```

System metrics, RULER-32K, delta 0.05, 3 rows per task:

```bash
SW="0.01:0.05 0.03:0.05 0.05:0.05 0.07:0.05 0.1:0.05 0.15:0.05 0.25:0.05 0.3:0.05 0.35:0.05 0.4:0.05 0.5:0.05"
DATASET=xAlg-AI/att-hub-ruler-32k MAXLEN=46000 EXTRA=--sysmon SWEEP="$SW" ARMS="vkv recall evict dense" \
  bash $L/run_ruler_sweep.sh sys32k 2 0 niah_multikey_3 0:3
```

LOFT-128K:

```bash
bash $L/run_loft.sh loft128k 0:20 2 0 dense vkv-compact kvzip-evict offload-recall-compact
```

## Result tables

Run these from `benchmarks/`:

| Command | Output |
|---|---|
| `python tools/sweep_table.py out/r32sweep` | Scores and timing of a sweep |
| `python tools/sys_table.py out/sys32k --csv <file>` | System metrics |
| `python tools/batch_scaling_csv.py out/bscale <folder>` | Batch scaling CSVs |
| `python tools/score_loft_vllm.py out/loft128k` | LOFT scores |
| `python tools/bw_bench.py` | PCIe and HBM bandwidth |
