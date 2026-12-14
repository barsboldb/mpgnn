"""Width sweeps for the thesis questions (docs/WIDTH-QUESTIONS.md).

Reuses the connectivity-matrix task from src/connectivity.py (A+I row tokens ->
n x n reachability, exact-match metric) but trains with a train/val/test split so
hyperparameters are picked on validation, never on test.

Every run appends one JSON line to results/width/<sweep>.jsonl; reruns skip runs
already on disk, so a sweep can be killed and resumed.

Usage:
    python width_sweep.py q1                 # run (or resume) the Q1 sweep
    python width_sweep.py q1 --smoke         # 2 epochs, 1 seed, 2 widths, 2 LRs
    python width_sweep.py q1 --analyze       # tables from the saved runs
    python width_sweep.py q1b --shard 0/4    # worker 0 of 4 (run 4 in parallel)

Sweeps may add axes: `ns` (graph sizes), `depths` (ints or "log" = ceil(log2 n)),
`train_sizes`; analysis reports one table per (n, depth, train size) cell.
"""
import argparse
import glob
import itertools
import math
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse.csgraph import shortest_path

from src.connectivity import DEVICE, ConnectivityTransformer, make_set, reachability
from src.transformer import _EncoderBlock
from src.dataset import (_cycle_blob_edges, make_connectedness_hard_dataset,
                         make_connectedness_hard_diam_dataset)

OUT_DIR = os.path.join("results", "width")

SWEEPS = {
    # Q1: is a fixed learning rate confounding width? Fixed LR = the 1e-3 column,
    # tuned = best-validation LR per width. Head dim fixed so only m moves.
    "q1": dict(dist="hard", n=24, depth=2, head_dim=8,
               widths=[8, 16, 32, 64, 128, 256],
               lrs=[3e-4, 1e-3, 3e-3, 1e-2],
               seeds=[0, 1, 2],
               train=2000, val=400, test=400, epochs=300, batch=128,
               fixed_lr=1e-3),
    # Q1b: Q1 plus linear warm-up and cosine decay (per step), to test whether the
    # wide-model drop in Q1 is optimisation instability rather than width. Widths 2
    # and 4 added to find where narrow models fail; 3e-2 added since warm-up lets
    # higher rates survive.
    "q1b": dict(dist="hard", n=24, depth=2, head_dim=8,
                widths=[2, 4, 8, 16, 32, 64, 128, 256],
                lrs=[3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
                seeds=[0, 1, 2],
                train=2000, val=400, test=400, epochs=300, batch=128,
                fixed_lr=1e-3, warmup_frac=0.05, schedule="cosine"),
    # Q1c: width x training-set size. If the Q1b wide-model drop is memorization, it
    # should move to larger m as data grows. Optimizer steps are fixed (= Q1b's 4800)
    # so more data never means more training.
    "q1c": dict(dist="hard", n=24, depth=2, head_dim=8,
                widths=[8, 16, 32, 64, 128, 256],
                lrs=[1e-3, 3e-3, 1e-2, 3e-2],
                seeds=[0, 1, 2], train_sizes=[500, 2000, 8000], steps=4800,
                train=2000, val=400, test=400, epochs=300, batch=128,
                fixed_lr=1e-3, warmup_frac=0.05, schedule="cosine"),
    # Q3: critical width vs graph size n. Graphs are relabelled `swap` blobs:
    # locally indistinguishable classes (degree and short-cycle statistics at
    # chance, k-hop heuristics fail up to k=8; audit_width_data.py) with diameter
    # growing ~log n. 8000 train graphs keep the Q1c data ceiling out of the way.
    # depth 2 (fixed) vs ceil(log2 n): can width stand in for missing depth?
    "q3": dict(gen="swap", chord_frac=0.25, dmin=6, ns=[32, 64, 128], depths=[2, "log"],
               head_dim=8, widths=[4, 8, 16, 32, 64, 128],
               lrs=[1e-3, 3e-3, 1e-2],
               seeds=[0, 1, 2], train_sizes=[8000], steps=4800,
               train=8000, val=400, test=400, epochs=77, batch=128,
               fixed_lr=1e-3, warmup_frac=0.05, schedule="cosine"),
}
# Pilot 1 (2026-10-02): relabelled hard_diam at n = 16/32/64 — diameter grew ~n/2 and
# nothing generalized at n >= 32. Kept for the record.
SWEEPS["q3pilot"] = dict(SWEEPS["q3"], gen="hard_diam", ns=[16, 32, 64], widths=[8, 32, 128],
                         lrs=[3e-3], seeds=[0], fixed_lr=3e-3)
# Pilot 2: the q3 data at one seed, one LR, three widths — is it learnable at all?
SWEEPS["q3pilot2"] = dict(SWEEPS["q3"], widths=[8, 32, 128], lrs=[3e-3], seeds=[0],
                          fixed_lr=3e-3)
# Learnability probe: pilot 2 learned only at n=32, depth 5, m=128 (pair 0.87). Is it a
# budget problem? 5x the steps, 4x the data, wider models; read the learning curves
# (--curves) for whether and when exact-match leaves 0.5.
SWEEPS["q3probe"] = dict(SWEEPS["q3"], ns=[32], depths=["log"], widths=[64, 128, 256],
                         lrs=[1e-3, 3e-3], seeds=[0], train_sizes=[32000], train=32000,
                         steps=24000, fixed_lr=3e-3)
# Fine Q3: n where m* is reachable (q3trim: only n=32 learned at 12k steps). Fixed
# depth 6 (= ceil(log2 n) for n in 33..64), finer widths around the n=32 threshold,
# 24 000 steps, LR 3e-3 (the only rate that started learning at n=64), 3 seeds.
# Audit: stats->y 0.51-0.53 and 4-hop exact 0 at every n here.
SWEEPS["q3fine"] = dict(SWEEPS["q3"], ns=[32, 40, 48, 56], depths=[6],
                        widths=[16, 24, 32, 48, 64, 96, 128], lrs=[3e-3], seeds=[0, 1, 2],
                        train_sizes=[32000], train=32000, steps=24000, fixed_lr=3e-3)
# Q3 data check: is the generalization gap at larger n a data effect? q3fine's widths
# around the threshold at n = 48/56, with 2x and 4x the training graphs at the same
# 24 000 steps. Training sets are nested (same seed -> the 32k set is a prefix).
SWEEPS["q3data"] = dict(SWEEPS["q3fine"], ns=[48, 56], widths=[32, 48, 64, 96], seeds=[0, 1],
                        train_sizes=[64000, 128000], train=64000)
# Q3 at 128k graphs: q3data showed the fit/generalize gap closes at 128 000 graphs
# (n=48/56: critical width ~51/61). This adds n=32/40 at the same data and steps, so
# the slope can be fitted over four sizes with enough data.
SWEEPS["q3big"] = dict(SWEEPS["q3fine"], ns=[32, 40], widths=[16, 24, 32, 48, 64, 96],
                       seeds=[0, 1], train_sizes=[128000], train=128000)
# Q3 step budget: is the ~n^2 at 128k graphs partly a training-time effect? Same
# setting as q3big/q3data (128k graphs, depth 6, LR 3e-3) with 2x the steps, at n=40/56
# on the widths around each threshold (m* = 30.4 / 61.5 at 24 000 steps). If m* falls,
# narrower models were just slower; if not, the width requirement is real.
SWEEPS["q3steps"] = dict(SWEEPS["q3big"], ns=[40, 56], steps=48000,
                         widths=[16, 24, 32, 48, 64, 96],
                         widths_by_n={40: [16, 24, 32, 48], 56: [32, 48, 64, 96]})
# Q3 learning rate: the last untested confound. q3big/q3data used LR 3e-3 throughout,
# and Q1 showed the best LR falls with width, so the wide models at n=56 may have been
# held back. Same setting (128k graphs, 24 000 steps) at LR 1e-3, same per-n widths.
SWEEPS["q3lr"] = dict(SWEEPS["q3steps"], steps=24000, lrs=[1e-3], fixed_lr=1e-3)
# Q6: is the ~n^1.9 growth the n-wide read-in? Feed (A + I) P with P a fixed random
# n x 96 ID matrix: a 96-wide input for every n that still determines each neighbour set
# (top-degree decoding recovers 99 % of rows at n = 32 and 56; k = 32 only 60-70 %,
# which would confound width with information loss). Same graphs, model, steps and
# LR 1e-3 as the tuned 128k baseline at n = 40 / 56 (critical width 30.2 / 57.9).
SWEEPS["q6proj"] = dict(SWEEPS["q3lr"], input="idproj", id_dim=96, ns=[40, 56],
                        widths=[16, 24, 32, 48, 64, 96], widths_by_n={})
# Q7a: depth-width trade-off at fixed n. n=40 swap data (diameter ~10 when connected),
# 128k graphs, 24 000 steps, LR 1e-3 (rate-insensitive at n=40, q3lr). Global attention
# can roughly double its reach per layer, so depth >= ~4 should suffice and m* flatten;
# shallower models must buy reach with width. Widths sit around each expected threshold.
SWEEPS["q7depth"] = dict(SWEEPS["q3lr"], ns=[40], depths=[2, 3, 4, 6, 8], widths_by_n={},
                         widths=[16, 24, 32, 48, 64, 96],
                         widths_by_depth={2: [32, 48, 64, 96, 128, 192],
                                          3: [24, 32, 48, 64, 96, 128]})
# Q7c: does the depth-2 critical width grow linearly (Yehudai: 2 layers, width O(n)) or
# ~n^2 like depth 6 (q3)? Same setting as q7depth (n=40, depth 2: m* = 45.3), at
# n = 32/48/56; widths cover both predictions (m* ~ n vs ~ n^2). Analyse with
# `--scaling --also q7depth` to include the n=40 point.
SWEEPS["q7c"] = dict(SWEEPS["q7depth"], ns=[32, 48, 56], depths=[2], widths_by_depth={},
                     widths_by_n={32: [16, 24, 32, 48, 64, 96],
                                  48: [32, 48, 64, 96, 128],
                                  56: [32, 48, 64, 96, 128, 192]})
# Q7b: node count or path length? In q3 (chord_frac 0.25) the connected diameter grows
# only 8.7 -> 11.8 over n = 32 -> 56 while m* grows 2.6x, but the two still rise
# together. Two cuts through the same tuned protocol as q3lr (128k graphs, 24 000 steps,
# depth 6, LR 1e-3, 2 seeds):
#   q7b_n: diameter held at ~11 (chord_frac per n: 40/0.1 -> 11.2, 48/0.25 -> 10.9,
#          56/0.35 -> 11.0, 64/0.35 -> 11.5) while n grows 40 -> 64;
#   q7b_d0 / q7b_d10: n held at 56 while the diameter grows 11.8 (q3lr, cf 0.25) ->
#          14.3 (cf 0.1) -> 17.6 (cf 0, two plain cycles).
# Node count drives it -> m* grows in q7b_n and stays flat in q7b_d*; path length -> the
# reverse. Widths cover both readings.
SWEEPS["q7b_n"] = dict(SWEEPS["q3lr"], ns=[40, 48, 56, 64], steps=24000,
                       chord_by_n={40: 0.1, 48: 0.25, 56: 0.35, 64: 0.35},
                       widths_by_n={40: [16, 24, 32, 48, 64], 48: [24, 32, 48, 64, 96],
                                    56: [24, 32, 48, 64, 96], 64: [32, 48, 64, 96, 128]})
SWEEPS["q7b_d0"] = dict(SWEEPS["q3lr"], ns=[56], chord_frac=0.0, widths_by_n={},
                        widths=[32, 48, 64, 96, 128])
SWEEPS["q7b_d10"] = dict(SWEEPS["q7b_d0"], chord_frac=0.1)
# Q7b dropped 2026-10-13 (supervisor: focus the thesis on input encodings); kept for
# reference, never run.
# Encoding study (E): how does the input encoding change the critical width and its
# growth with n? Baselines: adjacency rows (q3lr / q3big / q3data, ~n^1.85) and projected
# IDs (q6proj, ~n^2.0). enc_edges: Sanford et al.'s edge-list tokens with the same
# all-pairs supervision, encoder and read-out (EdgeTokenModel) — B2 without its 32-label
# confound. q3lr protocol at n = 32-56; widths reach below sqrt(N) (~9-11) and above
# the adjacency thresholds (22-58). ~3x the step cost of adjacency rows (2.25n tokens).
SWEEPS["enc_edges"] = dict(SWEEPS["q3lr"], input="edges", ns=[32, 40, 48, 56],
                           widths_by_n={32: [8, 16, 24, 32, 48], 40: [8, 16, 32, 48, 64],
                                        48: [16, 32, 48, 64, 96], 56: [16, 32, 48, 64, 96]})
# enc_edges at 4x the steps (2026-10-14). At 24 000 steps edge tokens sat on a loss
# plateau (~0.55) for 8-10k steps, escaped in width order and were still improving at the
# end; only n=32 m=48 (one seed) got going (exact 0.76). 96 000 steps at n=32/40 asks
# whether a critical width exists given time, and where it sits against adjacency rows
# (21.9 / 30.2). 16 runs, one Kaggle wave; max_minutes caps a run before the session
# deadline (a capped run keeps its curve and is flagged "truncated").
SWEEPS["enc_edges96k"] = dict(SWEEPS["enc_edges"], ns=[32, 40], steps=96000, max_minutes=420,
                              widths_by_n={32: [32, 48, 64, 96], 40: [32, 48, 64, 96]})
# Precomputed walks (WalkInput), q3lr protocol at n = 40 / 56 (baseline m* 30.2 / 57.9),
# 2 seeds. khop2 / khop4: adjacency row + k-hop reachability row — k hops for free, so the
# remaining task is connectivity at diameter / k on the same graphs (k-hop exact-match is
# 0 up to k = 4 on swap, so neither gives the answer away). rwse8: + return probabilities
# diag(P^j), j <= 8 — clean (audit 2026-10-14: graph-connected from the features 0.53 at
# n = 40 / 56). rwse16 is the GraphGPS default and a positive control: it leaks (0.90 at
# n = 40, 0.72 at n = 56; walks of 16 steps approach deg / vol(component)).
# Widths from a local check (n = 32, 3000 steps, 16k graphs; adjacency rows at m = 32:
# exact 0.31): khop2 m = 12 0.78, m = 32 0.95; khop4 m = 8 0.97; rwse8 m = 32 0.26.
SWEEPS["enc_khop2"] = dict(SWEEPS["q3lr"], input="khop", walk_k=2, ns=[40, 56],
                           widths_by_n={40: [6, 8, 12, 16, 24], 56: [8, 12, 16, 24, 32]})
SWEEPS["enc_khop4"] = dict(SWEEPS["enc_khop2"], walk_k=4,
                           widths_by_n={40: [2, 4, 6, 8, 12], 56: [4, 6, 8, 12, 16]})
SWEEPS["enc_rwse8"] = dict(SWEEPS["q3lr"], input="rwse", walk_k=8, ns=[40, 56],
                           widths_by_n={40: [16, 24, 32, 48], 56: [32, 48, 64, 96]})
SWEEPS["enc_rwse16"] = dict(SWEEPS["enc_rwse8"], walk_k=16,
                            widths_by_n={40: [8, 16, 32, 48], 56: [8, 16, 32, 64]})
# More sizes for the encoding comparison (2026-10-18): the slopes above were fitted to two
# sizes (n = 40 / 56). Add n = 32 / 48 to adjacency rows at LR 1e-3, khop2/4 and rwse8 so
# every line has four points under one protocol; khop2/4 also get n = 72, cheap at their
# widths (swap at n = 72 audited: stats->y 0.506, k-hop exact 0 up to k = 6, 0.08 at 8;
# connected diameter 13.2). Widths bracket the threshold each n's fit predicts.
# Updated in place, after every sweep derived from these has copied its settings; the
# runs already on disk are skipped.
SWEEPS["q3lr"].update(ns=[32, 40, 48, 56], widths_by_n={
    32: [12, 16, 24, 32, 48], 40: [16, 24, 32, 48], 48: [24, 32, 48, 64, 96],
    56: [32, 48, 64, 96]})
SWEEPS["enc_rwse8"].update(ns=[32, 40, 48, 56], widths_by_n={
    32: [12, 16, 24, 32, 48], 40: [16, 24, 32, 48], 48: [24, 32, 48, 64, 96],
    56: [32, 48, 64, 96]})
SWEEPS["enc_khop2"].update(ns=[32, 40, 48, 56, 72], widths_by_n={
    32: [4, 6, 8, 12, 16], 40: [6, 8, 12, 16, 24], 48: [8, 12, 16, 24, 32],
    56: [8, 12, 16, 24, 32], 72: [12, 16, 24, 32, 48]})
# khop4 without n = 32 (2026-10-20): its threshold there sits at the floor (m* ~3) and the
# n = 32 data took 4.3 h to build on Kaggle's CPUs.
SWEEPS["enc_khop4"].update(ns=[40, 48, 56, 72], widths_by_n={
    40: [2, 4, 6, 8, 12], 48: [2, 4, 6, 8, 12], 56: [4, 6, 8, 12, 16],
    72: [4, 6, 8, 12, 16]})
# Probing (2026-10-20): what does each layer compute? q3lr at n = 40 / 56 on widths that
# bracket each threshold (m* 30.1 / 57.9), saving the final weights for probe_layers.py
# (results/width/models/probe/, not in git). Same seeds and data as q3lr, so the runs
# also re-measure q3lr's numbers at those widths.
SWEEPS["probe"] = dict(SWEEPS["q3lr"], ns=[40, 56], save_models="probe",
                       widths_by_n={40: [16, 24, 32, 48], 56: [32, 48, 64, 96]})
# Trimmed Q3 (the probe set the budget): 32 000 graphs, 12 000 steps (the probe was at
# 0.95-0.98 halfway), depth ceil(log2 n) only, the narrow end of the width range where
# m* lives, 2 LRs x 2 seeds. Depth 2 (can width replace depth?) moves to Q7.
SWEEPS["q3trim"] = dict(SWEEPS["q3"], depths=["log"], widths=[8, 16, 32, 64, 128],
                        lrs=[1e-3, 3e-3], seeds=[0, 1], train_sizes=[32000], train=32000,
                        steps=12000, fixed_lr=1e-3)
# Third seed (2026-10-25): the main result (adjacency rows, n^1.74) and the 2-hop rows
# (n^1.27) rest on 2 seeds, so their bootstrap has only 2^4 / 2^5 combinations. Seed 2 on
# the widths that bracket each threshold (final test pair accuracy 0.95, seeds 0/1);
# runs on disk are skipped, so only seed 2 runs. Updated in place after every derived sweep.
SWEEPS["q3lr"].update(seeds=[0, 1, 2], widths_by_n={
    32: [16, 24, 32], 40: [24, 32, 48], 48: [32, 48, 64], 56: [48, 64, 96]})
SWEEPS["enc_khop2"].update(seeds=[0, 1, 2], widths_by_n={
    32: [6, 8, 12], 40: [8, 12, 16], 48: [12, 16, 24], 56: [12, 16, 24],
    72: [16, 24, 32, 48]})
# Auxiliary k-hop loss (2026-11-02): can width fall without changing the input? khop2/4
# cut m* (n^1.74 -> n^1.27 -> n^1.03) by giving hops in the input; the probes found no
# hop-by-hop hierarchy across layers. Here the input stays adjacency rows and block L is
# asked (training only) to predict the 2^L-hop reachability (aux_dbl: L = 1, 2, 3 -> 2, 4, 8
# hops, the doubling of the log-depth construction) or L hops (aux_lin: L = 2, 4 -> 2, 4).
# q3lr protocol at n = 40 / 56, widths from the khop2 line (13 / 18) up to adjacency
# (30 / 58); 2 seeds. If m* lands on the khop2 line the width cost is a training cost;
# if it stays on the adjacency line the saving came from the input's information.
SWEEPS["aux_dbl"] = dict(SWEEPS["q3lr"], aux={1: 2, 2: 4, 3: 8}, aux_weight=0.3,
                         ns=[40, 56], seeds=[0, 1],
                         widths_by_n={40: [12, 16, 24, 32, 48], 56: [16, 24, 32, 48, 64, 96]})
SWEEPS["aux_lin"] = dict(SWEEPS["aux_dbl"], aux={2: 2, 4: 4})
# aux_dbl at four sizes (2026-11-03): at n = 40 / 56 it cut m* to 26.8 / 45.1 (adjacency
# 30.1 / 57.9), a two-point slope of 1.55 against 1.94 for the same baseline points. Add
# n = 32 / 48 so the exponent is a four-size fit, comparable with adjacency rows (1.74) and
# 2-hop rows (1.27). Widths bracket the two-point prediction (~19 / ~36); runs on disk are
# skipped. Updated in place, after aux_lin copied its settings.
SWEEPS["aux_dbl"].update(ns=[32, 40, 48, 56], widths_by_n={
    **SWEEPS["aux_dbl"]["widths_by_n"], 32: [12, 16, 24, 32], 48: [24, 32, 48, 64]})
# Larger graphs (2026-11-03, Colab Pro): the n = 32-56 span is 1.75x; n = 72 / 96 stretch it
# to 3x. Adjacency rows, q3lr protocol (128k graphs, 24k steps, LR 1e-3, depth 6), widths
# around the n^1.74 prediction (m* ~ 92 at n = 72, ~ 150 at n = 96), 2 seeds. q3n72steps:
# 2x the steps at one width, to check that 24k steps still suffice at this size (as q3steps
# did at n = 40 / 56); if m* falls with steps, the n = 72 / 96 values are step-limited bounds.
# Data: 128k swap graphs at n = 96 ~ 2.4 GB uint8 per worker; build them on a CPU runtime.
SWEEPS["q3n72"] = dict(SWEEPS["q3lr"], ns=[72], seeds=[0, 1], widths_by_n={72: [64, 96, 128]})
SWEEPS["q3n96"] = dict(SWEEPS["q3lr"], ns=[96], seeds=[0, 1],
                       widths_by_n={96: [96, 128, 192, 256]})
SWEEPS["q3n72steps"] = dict(SWEEPS["q3n72"], steps=48000, widths_by_n={72: [96]})
# Edge-bias pilot, round 2 (2026-11-04). Round 1 (n = 32, 16k graphs, 3000 steps): edge bias
# on adjacency rows lifted m = 32 from 0.764 to 0.931; random-ID tokens stayed at always-yes
# for every width with the bias starting at 0. Same budget here (first 16k of the cached
# 128k set, one seed): random IDs with the bias starting at 2 / 4, at 4x the steps, and
# adjacency rows starting at 2. If no random-ID variant leaves always-yes, the full sweep
# keeps adjacency tokens only.
_ebp = dict(SWEEPS["q3lr"], ns=[32], seeds=[0], train=16000, train_sizes=[16000],
            train_from=128000, steps=3000, edge_bias=True, tokens="rid", id_dim=64)
SWEEPS["ebp_rid_b2"] = dict(_ebp, bias_init=2.0, widths_by_n={32: [16, 32, 64]})
SWEEPS["ebp_rid_b4"] = dict(_ebp, bias_init=4.0, widths_by_n={32: [16, 32, 64]})
SWEEPS["ebp_rid_long"] = dict(_ebp, steps=12000, widths_by_n={32: [32, 64]})
SWEEPS["ebp_rid_b2_long"] = dict(_ebp, bias_init=2.0, steps=12000, widths_by_n={32: [32, 64]})
SWEEPS["ebp_adj_b2"] = dict(_ebp, tokens="adj", bias_init=2.0, widths_by_n={32: [8, 16, 32]})
SWEEPS["ebp_adj"] = dict(_ebp, tokens="adj", widths_by_n={32: [8, 16, 32]})
# Edge-bias full sweep (2026-11-04). Round 2 reached >= 0.99 at m = 16 (n = 32) with a nonzero
# bias start, on 1/8 of the q3lr data and steps. Now the q3lr protocol (128k graphs, 24k
# steps, LR 1e-3) at n = 32-56, 2 seeds, for m*(n) next to adjacency rows (n^1.74) and 2-hop
# rows (n^1.27). eb_adj: adjacency rows, bias start 2. eb_rid: 64-wide random IDs, bias start 4
# (the input then has no edges and no n-wide read-in). m = 8 is one head (head_dim 8).
SWEEPS["eb_adj"] = dict(SWEEPS["q3lr"], ns=[32, 40, 48, 56], seeds=[0, 1], edge_bias=True,
                        tokens="adj", bias_init=2.0,
                        widths_by_n={n: [8, 12, 16, 24] for n in (32, 40, 48, 56)})
SWEEPS["eb_rid"] = dict(SWEEPS["eb_adj"], tokens="rid", id_dim=64, bias_init=4.0)
# n = 72 follow-ups (2026-11-04, Colab). q3n72: train pair reached 0.97-0.99 but test only
# 0.91-0.95 at every width and at 2x the steps, so the 128k graphs limit generalization.
# q3n72data: twice the graphs (256k, 24k steps as before) at m = 96; if the gap closes, the
# generalize m* at n = 72 is measurable with more data. eb_rid72: random-ID tokens with edge
# bias at n = 72 (input width 64 for every n), a fifth size for eb_rid.
# Data: 256k graphs at n = 72 ~ 2.7 GB uint8 per set, ~5 GB peak while built; use a high-RAM VM.
SWEEPS["q3n72data"] = dict(SWEEPS["q3n72"], train=256000, train_sizes=[256000],
                           widths_by_n={72: [96]})
SWEEPS["eb_rid72"] = dict(SWEEPS["eb_rid"], ns=[72], widths_by_n={72: [12, 16, 24]})
# Baseline m* at n = 72 (2026-11-19): a fifth size for the n^1.74 line, which stops at n = 56.
# Wider alone does not decide it: m = 128 was no better than 96 (q3n72) and at depth 12 m = 144
# was worse than 112, with train 0.97-0.99 against test 0.91-0.95, so 128k graphs are the limit.
# q3n72data (256k graphs, 24k steps = 12 epochs) closed the gap at m = 96 but left train at
# 0.955-0.974. q3n72big: 256k graphs and 48k steps (24 epochs, as at n <= 56), widths around the
# line's prediction (59.6 * (72 / 56)^1.74 ~ 92) and up to 192 in case the curve steepens.
SWEEPS["q3n72big"] = dict(SWEEPS["q3n72data"], steps=48000, widths_by_n={72: [64, 96, 128, 192]})
# Edge bias below the width floor (2026-11-05). eb_adj passed 0.95 at m = 8 (one head) for every
# n <= 48 and eb_rid for n <= 40, so most crossings sat on the grid floor and no exponent could be
# fitted. head_dim 2 makes m = 2 / 4 / 6 / 8 into 1 / 2 / 3 / 4 heads. Models are saved to test
# the mechanism (learned bias size, attention mass on neighbours, component clustering of the
# final states). m = 8 is repeated at head_dim 2 to check it matches head_dim 8.
_sub8 = {n: [2, 4, 6, 8] for n in (32, 40, 48, 56)}
SWEEPS["eb_adj_hd2"] = dict(SWEEPS["eb_adj"], head_dim=2, widths_by_n=_sub8, save_models="eb_adj_hd2")
SWEEPS["eb_rid_hd2"] = dict(SWEEPS["eb_rid"], head_dim=2, widths_by_n=_sub8, save_models="eb_rid_hd2")
# eb_adj_hd2 put m* at 4-6 for n = 32-56, flat; the n = 72 / 96 values (13-16) are head_dim 8.
# Same head_dim 2 at n = 72 / 96: does m* stay flat once heads are not the limit? Two sweeps so
# the Kaggle queue can run them side by side (2026-11-06).
SWEEPS["eb_adj_hd2_72"] = dict(SWEEPS["eb_adj_hd2"], ns=[72], widths_by_n={72: [4, 6, 8, 12]},
                               save_models="eb_adj_hd2")
SWEEPS["eb_adj_hd2_96"] = dict(SWEEPS["eb_adj_hd2"], ns=[96], widths_by_n={96: [6, 8, 12, 16]},
                               save_models="eb_adj_hd2")
# Edge bias at larger n (2026-11-05, Colab high-RAM T4): does m* grow with n at all once edges
# are in the attention? Plain adjacency rows need m* ~ 60 at n = 56 and are data-limited at
# n = 72 with 128k graphs. Same protocol and head_dim 8 as eb_adj (m = 4 is one 4-wide head).
SWEEPS["eb_adj_big"] = dict(SWEEPS["eb_adj"], ns=[72, 96],
                            widths_by_n={72: [4, 8, 12, 16], 96: [4, 8, 12, 16]}, save_models="eb_adj_big")
# eb_adj_big gave m* 13.0 / 14.9 at n = 72 and > 16 / 15.7 at n = 96 (train = test, no data
# limit). Widen n = 96 to pin seed 0 and add n = 128 (128k graphs ~ 4.2 GB uint8 per set) for an
# n = 32-128 range. Runs on disk are skipped. Updated in place.
SWEEPS["eb_adj_big"].update(ns=[72, 96, 128], widths_by_n={
    **SWEEPS["eb_adj_big"]["widths_by_n"], 96: [4, 8, 12, 16, 24, 32], 128: [16, 24, 32]})

# Plateau ablation (2026-11-05). eb_adj_big at n >= 96: runs leave a 0.9 pair-accuracy plateau or
# stay on it, and that decides m* more than width does (n = 128 seed 1: 0.964 at m = 24, 0.929 at
# m = 32). One change per condition against `base`, four fresh seeds (2-5, so the seed-0/1 runs
# stay comparable), one cell each: n = 96 m = 16 and n = 128 m = 24, where 2 of 4 seed-0/1
# runs stalled. Escape rate per condition is the readout. ebx96_* run on Colab, ebx128_* on Kaggle.
_ebx = dict(SWEEPS["eb_adj"], seeds=[2, 3, 4, 5])
_EBX = {"base": {}, "logn": dict(bias_logn=True), "ssmax": dict(bias_scale="logn"),
        "clip": dict(clip=1.0), "wsd": dict(schedule="wsd", decay_frac=0.2),
        "all": dict(bias_logn=True, clip=1.0, schedule="wsd", decay_frac=0.2),
        "d12": dict(depths=[12]), "loop2": dict(loops=2)}
for _n, _m in ((96, 16), (128, 24)):
    for _k, _v in _EBX.items():
        SWEEPS[f"ebx{_n}_{_k}"] = dict(_ebx, ns=[_n], widths_by_n={_n: [_m]},
                                       save_models=f"ebx{_n}_{_k}", **_v)

# Depth 12 width sweep (2026-11-06, Colab). The ablation put the n >= 96 plateau on depth (ebx96_d12
# 4 / 4 >= 0.993 at m = 16). Does edge-bias m* stay flat in n once depth is not the limit? Same
# protocol as eb_adj_big but depth 12. One sweep per n so n = 128 (4.2 GB on the GPU per worker)
# never runs on more than 2 workers at once.
for _n in (72, 96, 128):
    SWEEPS[f"ebd12_{_n}"] = dict(SWEEPS["eb_adj"], ns=[_n], depths=[12],
                                 widths_by_n={_n: [8, 12, 16, 24]}, save_models="ebd12")
# ebd12 gave m* <= 8 / ~8 at n = 72 / 96 but ~14.5 at n = 128. Is 12 layers short again there?
# Depth 16 at n = 128, seeds 0-3, plus depth 12 seeds 2-3 so both depths have 4 seeds at m = 8-16;
# readout is the fraction of seeds passing per width (single runs are erratic). Kaggle.
SWEEPS["ebd16_128"] = dict(SWEEPS["eb_adj"], ns=[128], depths=[16], seeds=[0, 1, 2, 3],
                           widths_by_n={128: [8, 12, 16]}, save_models="ebd16")
SWEEPS["ebd12_128x"] = dict(SWEEPS["ebd12_128"], seeds=[2, 3], widths_by_n={128: [8, 12, 16]})
# ebd12 passed at its smallest width (8) at n = 72 / 96. Head_dim 2 reaches m = 4 / 6, as eb_adj_hd2
# did at n = 32-56 (m* ~ 6): where is m* at depth 12? Colab.
for _n in (72, 96):
    SWEEPS[f"ebd12hd2_{_n}"] = dict(SWEEPS["eb_adj"], ns=[_n], depths=[12], head_dim=2,
                                    widths_by_n={_n: [4, 6, 8]}, save_models="ebd12hd2")
# One depth for the width study (2026-11-08). Depth is a fixed setting, not a variable: 6 layers
# were too few for n >= 72 at any width, so every m* curve is redone at depth 12, head_dim 2
# (several heads at m < 8). Edge bias at n = 128 (4 seeds, readout = fraction passing per width;
# ~2x the head_dim 8 run time at 3-8 heads, so Kaggle with 4 workers) and n = 32-56; the
# adjacency-rows baseline (q3lr, n^1.74 at depth 6) at depth 12, widths at and below its
# depth-6 thresholds. The small-n sweeps are light enough for Colab.
SWEEPS["ebd12hd2_128"] = dict(SWEEPS["eb_adj"], ns=[128], depths=[12], head_dim=2, seeds=[0, 1, 2, 3],
                              widths_by_n={128: [6, 8, 12, 16]}, save_models="ebd12hd2")
SWEEPS["ebd12hd2_s"] = dict(SWEEPS["eb_adj"], depths=[12], head_dim=2, save_models="ebd12hd2",
                            widths_by_n={n: [2, 4, 6] for n in (32, 40, 48, 56)})
# Same architecture as the baseline: edge bias at depth 12 with head_dim 8 (q3lr_d12h8), n = 32-56;
# ebd12_72 / _96 / _128 cover n >= 72. Width 4 is one 4-dim head (below one head_dim).
SWEEPS["ebd12h8_s"] = dict(SWEEPS["eb_adj"], depths=[12], head_dim=8,
                           widths_by_n={n: [4, 8, 12, 16] for n in (32, 40, 48, 56)})
SWEEPS["q3lr_d12"] = dict(SWEEPS["q3lr"], depths=[12], head_dim=2, seeds=[0, 1], widths_by_n={
    32: [12, 16, 24], 40: [16, 24, 32], 48: [24, 32, 48], 56: [32, 48, 64]})
# head_dim 2 failed the baseline at every width (adjacency rows find neighbours through q.k, which
# needs wider heads), so the depth-12 baseline keeps head_dim 8, as at depth 6. Widths bracket the
# depth-6 m* (22.5, 34, 45, 60) from below.
# Edge-bias curve at large n, more seeds (2026-11-16). n = 72 / 96 had 2 seeds that disagree at
# m = 4-6, and n = 128 was never run at m = 4. Seeds 2-3 at n = 72 / 96, and m = 4 at n = 128 for
# all four seeds; read with --also ebd12hd2_72 ebd12hd2_96 ebd12hd2_128.
SWEEPS["ebd12hd2_L"] = dict(SWEEPS["eb_adj"], ns=[72, 96, 128], depths=[12], head_dim=2, seeds=[2, 3],
                            widths_by_n={72: [4, 6, 8], 96: [4, 6, 8], 128: [4]}, save_models="ebd12hd2")
SWEEPS["ebd12hd2_128w4"] = dict(SWEEPS["ebd12hd2_L"], ns=[128], seeds=[0, 1])
# Random IDs with edge bias at depth 12 (2026-11-16): the graph only in the attention, none in the
# input. At depth 6 its m* rose (<= 8 at n = 40, ~14 at 48 / 56, > 24 at 72), but depth 6 later
# proved too shallow for edge bias. Same graphs as ebd12hd2_s; bias start 4 as in eb_rid.
SWEEPS["ebd12rid"] = dict(SWEEPS["eb_rid"], depths=[12], head_dim=2, save_models="ebd12rid",
                          widths_by_n={32: [4, 6, 8], 40: [4, 6, 8], 48: [4, 8, 12], 56: [4, 8, 12]})
SWEEPS["ebd12rid_s23"] = dict(SWEEPS["ebd12rid"], seeds=[2, 3])
# Why do random-ID runs collapse (2026-11-19)? 10 of 48 ebd12rid runs were above 0.95 after epoch 1
# and all fell when warm-up ended (1200 steps, LR at its 1e-3 peak); adjacency-row runs (bias start
# 2) never did. Is it the start value or the LR peak? Vary each alone and together at the cell that
# passes 2 of 4 seeds (n = 48 / 56, m = 8).
# Reference: ebd12rid + ebd12rid_s23 (start 4, 5 % warm-up). _b2: start 2. _wu: 20 % warm-up
# (4800 steps). _b2wu: both. 4 seeds each, 8 runs per sweep.
_ridx = dict(SWEEPS["ebd12rid"], ns=[48, 56], seeds=[0, 1, 2, 3], widths_by_n={48: [8], 56: [8]})
SWEEPS["ebd12rid_b2"] = dict(_ridx, bias_init=2.0, save_models="ebd12rid_b2")
SWEEPS["ebd12rid_wu"] = dict(_ridx, warmup_frac=0.2, save_models="ebd12rid_wu")
SWEEPS["ebd12rid_b2wu"] = dict(_ridx, bias_init=2.0, warmup_frac=0.2, save_models="ebd12rid_b2wu")
# Result (2026-11-19): start 2 passes 8 / 8, start 4 4 / 8, 20 % warm-up 4 / 8, both 7 / 8. The
# start value causes the collapses, and the random-ID curve (start 4) was confounded with the
# adjacency-token one (start 2). ebd12rid_b2c: the rest of the ebd12rid grid at start 2, 4 seeds,
# 40 runs; m*(n) from `ebd12rid_b2c --scaling --also ebd12rid_b2`.
SWEEPS["ebd12rid_b2c"] = dict(SWEEPS["ebd12rid"], seeds=[0, 1, 2, 3], bias_init=2.0,
                              save_models="ebd12rid_b2c",
                              widths_by_n={32: [4, 6, 8], 40: [4, 6, 8], 48: [4, 12], 56: [4, 12]})
# Two ebd12rid_b2c runs missed 0.95 without collapsing: (n 32, m 8, seed 1) and (n 56, m 12,
# seed 0) sat on the baseline guess until epoch 16-17 of 24 and ended at 0.87 / 0.91. Same cells
# with 48k steps; the other seed of each cell (left the baseline by epoch 4) is the control.
SWEEPS["ebd12rid_b2long"] = dict(SWEEPS["ebd12rid_b2c"], ns=[32, 56], seeds=[0, 1], steps=48000,
                                 save_models="ebd12rid_b2long", widths_by_n={32: [8], 56: [12]})
# Overnight batch (2026-11-20, Colab).
# q3n72big_s2: a third seed for the n = 72 baseline point (the n <= 56 points have 3 seeds).
# ebd12rid_b2L / _b2_128: random IDs at bias start 2 beyond n = 56, to compare with the
# adjacency-row + bias curve that runs to n = 128 (ebd12hd2_*). 4 seeds; n = 128 apart (4 GB / worker).
# ebd12_Lx / _Lw4: head_dim 8 edge bias at n = 72 / 96 had 2 seeds and no width below 8 (m* "<= 8");
# seeds 2-3 at m = 4-12 and m = 4 for seeds 0-1; read with --also ebd12_72 ebd12_96.
SWEEPS["q3n72big_s2"] = dict(SWEEPS["q3n72big"], seeds=[2], widths_by_n={72: [64, 96, 128]})
SWEEPS["ebd12rid_b2L"] = dict(SWEEPS["ebd12rid_b2c"], ns=[72, 96], save_models="ebd12rid_b2L",
                              widths_by_n={72: [6, 8, 12], 96: [6, 8, 12]})
SWEEPS["ebd12rid_b2_128"] = dict(SWEEPS["ebd12rid_b2c"], ns=[128], save_models="ebd12rid_b2L",
                                 widths_by_n={128: [8, 12, 16]})
SWEEPS["ebd12_Lx"] = dict(SWEEPS["ebd12_72"], ns=[72, 96], seeds=[2, 3],
                          widths_by_n={72: [4, 8, 12], 96: [4, 8, 12]})
SWEEPS["ebd12_Lw4"] = dict(SWEEPS["ebd12_Lx"], seeds=[0, 1], widths_by_n={72: [4], 96: [4]})
SWEEPS["q3lr_d12h8"] = dict(SWEEPS["q3lr"], depths=[12], head_dim=8, seeds=[0, 1], widths_by_n={
    32: [8, 16, 24], 40: [16, 24, 32], 48: [24, 32, 48], 56: [32, 48, 64]})
SWEEPS["q3lr_d12h8_72"] = dict(SWEEPS["q3lr_d12h8"], ns=[72], widths_by_n={72: [80, 112, 144]})
SWEEPS["q3lr_d12h8_72s"] = dict(SWEEPS["q3lr_d12h8_72"], steps=48000, widths_by_n={72: [112, 144]})

# Widest n range for the thesis (2026-12-07, Colab). Every finished curve stretched to the largest n
# the budget allows, same protocol as the run it extends (128k graphs, 24k steps, LR 1e-3).
# n >= 192 store graphs compact (bit-packed A + component labels, same graphs as the dense path):
# 128k dense graphs at n = 256 are 17 GB, compact 1.1 GB.
# Depth 12: edge bias on adjacency rows (ebd12hd2_*: m* ~ 6 flat over n = 32-128) and random IDs
# at bias start 2 (ebd12rid_b2*: m* 6 -> ~10 over n = 32-128), 4 seeds, widths around those m*.
# T4 time per 24k-step run is ~linear in m: ~0.08 h per unit of width at n = 192, ~0.14 at 256, so
# the budget (38 units) runs n = 192 for both; the n = 256 pair is defined but not run.
for _n in (192, 256):
    SWEEPS[f"ebd12hd2_{_n}"] = dict(SWEEPS["ebd12hd2_128"], ns=[_n], compact=True,
                                    widths_by_n={_n: [4, 6, 8]})
    SWEEPS[f"ebd12rid_b2_{_n}"] = dict(SWEEPS["ebd12rid_b2_128"], ns=[_n], compact=True,
                                       widths_by_n={_n: [8, 12, 16]})
# Depth 6 encodings: k-hop rows, n^1.27 (khop2, n = 32-72) and n^1.03 (khop4, n = 40-72). Widths
# bracket each line's prediction (khop2 ~36 at n = 96; khop4 ~6 at 96, ~8 at 128), 2 seeds.
SWEEPS["enc_khop2_L"] = dict(SWEEPS["enc_khop2"], ns=[96], seeds=[0, 1], compact=True,
                             widths_by_n={96: [24, 32, 48, 64]})
# ebd12hd2_192 (2026-12-07, VM died after 10 of 12 runs): m = 4 0 / 4, m = 6 0 / 3, m = 8 1 / 3 reach
# 0.95 (n = 128: m = 6 3 / 4, m = 12 4 / 4), so m* > 8 at n = 192; add m = 12 to bracket it.
SWEEPS["ebd12hd2_192"]["widths_by_n"] = {192: [4, 6, 8, 12]}
# ebd12rid_b2_128 stopped at 6 of 12 runs (VM lost, 2026-11-20); the rest run with compact storage
# (same graphs, 4x less GPU memory than its dense 4.2 GB set per worker).
SWEEPS["ebd12rid_b2_128"]["compact"] = True
# n = 96 (2026-12-14, Colab L4): m* 10.2 (seeds 10.5 / 10.0), above the n^1.03 line's ~6; with it the
# seed-mean slope over n = 40-96 is n^1.25 and the 72 -> 96 step alone n^1.6, which puts n = 128 at
# ~15-16, so its widths move up from 6-24 to 8-32.
SWEEPS["enc_khop4_L"] = dict(SWEEPS["enc_khop4"], ns=[96, 128], seeds=[0, 1], compact=True,
                             widths_by_n={96: [4, 6, 8, 12, 16], 128: [8, 12, 16, 24, 32]})


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_size(r):
    return r.get("train_size", r["config"]["train"])


def run_key(r):
    return (r["width"], r["lr"], r["seed"], train_size(r), r["config"]["n"], r["config"]["depth"])


def cell(r):
    """The (n, depth, train size) group a run belongs to."""
    return r["config"]["n"], r["config"]["depth"], train_size(r)


def resolve_depth(depth, n):
    return math.ceil(math.log2(n)) if depth == "log" else depth


def point(cfg, n, depth, size):
    """cfg for one (n, depth, train size); with `steps`, epochs keep the step count fixed.
    `chord_by_n` overrides chord_frac per n (Q7b: hold the diameter while n grows)."""
    c = dict(cfg, n=n, depth=resolve_depth(depth, n), train=size)
    if n in cfg.get("chord_by_n", {}):
        c["chord_frac"] = cfg["chord_by_n"][n]
    if "steps" in cfg:
        c["epochs"] = math.ceil(cfg["steps"] / math.ceil(size / cfg["batch"]))
    return c


def load_runs(sweep):
    """All runs of a sweep: <sweep>.jsonl plus any per-shard <sweep>.shard*.jsonl."""
    runs = []
    for path in sorted(glob.glob(os.path.join(OUT_DIR, f"{sweep}.jsonl")) +
                       glob.glob(os.path.join(OUT_DIR, f"{sweep}.shard*.jsonl"))):
        with open(path) as f:
            runs += [json.loads(line) for line in f if line.strip()]
    return runs


def sparse_blob_graphs(num, n, seed, chord_frac):
    """Two sparse blobs +/- one bridge, like hard_diam, but each blob gets
    round(chord_frac * size) chords so its diameter grows ~log(size) rather than
    ~size/2 — n can grow without the paths outrunning every depth. Label 1: one
    bridge; label 0: one extra intra-blob chord instead (edge counts and degree
    sequences matched). Blob split na ~ U[n/4, 3n/4]. Yields (adjacency, label)."""
    rng = np.random.default_rng(seed)
    for i in range(num):
        label = i % 2
        na = int(rng.integers(n // 4, n - n // 4 + 1))
        blobs = (list(range(na)), list(range(na, n)))
        edges = set()
        for b in blobs:
            edges |= _cycle_blob_edges(b, round(chord_frac * len(b)), rng)
        if label == 1:
            u, v = int(rng.choice(blobs[0])), int(rng.choice(blobs[1]))
            edges.add((min(u, v), max(u, v)))
        else:
            while True:
                b = blobs[int(rng.integers(2))]
                u, v = (int(x) for x in rng.choice(b, size=2, replace=False))
                e = (min(u, v), max(u, v))
                if e not in edges:
                    edges.add(e)
                    break
        A = np.zeros((n, n), dtype=np.float32)
        for u, v in edges:
            A[u, v] = A[v, u] = 1.0
        yield A, label


def _far_pair(A, nodes, rng):
    """A random node of `nodes`, a node at maximum distance from it within the blob,
    and that distance."""
    sub = A[np.ix_(nodes, nodes)]
    i = int(rng.integers(len(nodes)))
    d = shortest_path(sub, unweighted=True, directed=False, indices=i)
    dmax = d[np.isfinite(d)].max()
    far = np.flatnonzero(d == dmax)
    return nodes[i], nodes[int(rng.choice(far))], int(dmax)


def swap_blob_graphs(num, n, seed, chord_frac, dmin=6):
    """Locally indistinguishable classes (the 1-cycle vs 2-cycle idea). Two sparse
    blobs (cycle + round(chord_frac * size) chords); pick a far-apart pair a1, a2 in
    blob A and b1, b2 in blob B. Label 0 adds a1-a2 and b1-b2 (two components);
    label 1 adds a1-b1 and a2-b2 (connected). Same four endpoints gain one degree in
    both classes, and every cycle the new edges close is long, so degree and
    short-cycle statistics carry no label signal. Each pair must be >= dmin hops
    apart, so every cycle the new edges close has >= dmin + 1 edges (invisible to
    closed-walk counts up to length dmin); graphs that miss it are redrawn before
    the label is applied, so the filter is label-independent. Yields (adjacency, label)."""
    rng = np.random.default_rng(seed)
    for i in range(num):
        label = i % 2
        for _ in range(1000):
            na = int(rng.integers(n // 4, n - n // 4 + 1))
            blobs = (list(range(na)), list(range(na, n)))
            A = np.zeros((n, n), dtype=np.float32)
            for b in blobs:
                for u, v in _cycle_blob_edges(b, round(chord_frac * len(b)), rng):
                    A[u, v] = A[v, u] = 1.0
            a1, a2, da = _far_pair(A, blobs[0], rng)
            b1, b2, db = _far_pair(A, blobs[1], rng)
            if min(da, db) >= dmin:
                break
        else:
            raise ValueError(f"swap: no blob pair >= {dmin} hops apart at n={n}, "
                             f"chord_frac={chord_frac}; lower dmin or chord_frac")
        new = [(a1, a2), (b1, b2)] if label == 0 else [(a1, b1), (a2, b2)]
        for u, v in new:
            A[u, v] = A[v, u] = 1.0
        yield A, label


def raw_graphs(gen, num, n, seed, chord_frac=0.5, dmin=6):
    """(adjacency, label) pairs from a named generator, before relabelling."""
    if gen == "sparse":
        yield from sparse_blob_graphs(num, n, seed, chord_frac)
        return
    if gen == "swap":
        yield from swap_blob_graphs(num, n, seed, chord_frac, dmin)
        return
    make = {"hard": make_connectedness_hard_dataset,
            "hard_diam": make_connectedness_hard_diam_dataset}[gen]
    for g in make(num_graphs=num, min_nodes=n, max_nodes=n, seed=seed):
        A = np.zeros((n, n), dtype=np.float32)
        ei = g.edge_index.numpy()
        A[ei[0], ei[1]] = 1.0
        yield A, int(g.y)


def relabelled(gen, num, n, seed, chord_frac=0.5, dmin=6, dtype=np.float32):
    """Graphs with node labels shuffled per graph, so component membership can't be
    read off node indices. Returns (A + I, R) tensors. dtype=np.uint8 stores each graph
    as 0/1 bytes while building (same values; 4x less peak memory, 2026-11-03: n = 96
    at 128k graphs peaked near 20 GB per process in float32)."""
    rng = np.random.default_rng(seed + 1)
    As, Rs = [], []
    for A, _ in raw_graphs(gen, num, n, seed, chord_frac, dmin):
        perm = rng.permutation(n)
        A = A[np.ix_(perm, perm)]
        As.append((A + np.eye(n, dtype=np.float32)).astype(dtype))
        Rs.append(reachability(A).astype(dtype))
    return torch.from_numpy(np.stack(As)), torch.from_numpy(np.stack(Rs))


def relabelled_compact(gen, num, n, seed, chord_frac=0.5, dmin=6):
    """relabelled() in 1/8 + 1/n of the memory: A + I bit-packed along its rows (np.packbits) and,
    in place of R, one component label per node (the smallest node index it reaches). Same rng
    calls, so the same graphs as relabelled() for the same seed. 2026-12-07: 128k graphs at
    n = 256 are 17 GB dense (A + R as uint8), 1.1 GB here."""
    rng = np.random.default_rng(seed + 1)
    As, Cs = [], []
    for A, _ in raw_graphs(gen, num, n, seed, chord_frac, dmin):
        perm = rng.permutation(n)
        A = A[np.ix_(perm, perm)]
        As.append(np.packbits((A + np.eye(n, dtype=np.float32)).astype(np.uint8), axis=-1))
        Cs.append(reachability(A).astype(bool).argmax(axis=1).astype(np.int16))
    return torch.from_numpy(np.stack(As)), torch.from_numpy(np.stack(Cs))


class Packed:
    """Bit-packed 0/1 matrices (N, n, ceil(n/8)) that index like the dense (N, n, n) tensor;
    dense() unpacks a batch, on whatever device the bits live on."""

    def __init__(self, bits, n):
        self.bits, self.n = bits, n

    def size(self, dim=None):
        s = (self.bits.size(0), self.n, self.n)
        return s if dim is None else s[dim]

    def __getitem__(self, idx):
        return Packed(self.bits[idx], self.n)

    def to(self, device):
        return Packed(self.bits.to(device), self.n)

    def dense(self):
        sh = torch.arange(7, -1, -1, device=self.bits.device, dtype=torch.uint8)
        return ((self.bits.unsqueeze(-1) >> sh) & 1).flatten(-2)[..., :self.n]


class Components:
    """Reachability matrices stored as per-node component labels (N, n); dense() gives R."""

    def __init__(self, comp):
        self.comp = comp

    def size(self, dim=None):
        s = (self.comp.size(0), self.comp.size(1), self.comp.size(1))
        return s if dim is None else s[dim]

    def __getitem__(self, idx):
        return Components(self.comp[idx])

    def to(self, device):
        return Components(self.comp.to(device))

    def dense(self):
        return (self.comp.unsqueeze(-1) == self.comp.unsqueeze(-2)).to(torch.uint8)


def dense(x):
    """A batch of A or R as a tensor, whether it is stored dense, packed or as labels."""
    return x if torch.is_tensor(x) else x.dense()


@torch.no_grad()
def metrics(model, A, R, bs=128):
    """Exact-match (whole matrix right) and pair accuracy (fraction of off-diagonal
    entries right) in one pass. A, R may be float or uint8, on any device."""
    model.eval()
    n = A.size(1)
    off = ~torch.eye(n, dtype=torch.bool, device=DEVICE)
    exact = pair = 0.0
    for i in range(0, A.size(0), bs):
        lo = model(dense(A[i:i+bs].to(DEVICE)).float())
        ok = (lo > 0) == (dense(R[i:i+bs].to(DEVICE)) > 0.5)
        exact += ok.all(dim=(1, 2)).float().sum().item()
        pair += ok[:, off].float().mean(dim=1).sum().item()
    return exact / A.size(0), pair / A.size(0)


CACHE_DIR = os.environ.get("WIDTH_CACHE", os.path.join("data", "width_cache"))


def _lock_owner_alive(lock):
    """True while the process that wrote `lock` is still running (same machine)."""
    try:
        with open(lock) as f:
            pid = int(f.read().strip() or 0)
    except (OSError, ValueError):
        return True            # lock mid-write or unreadable: assume alive, look again
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def cached(key, build):
    """Build-once tensor cache shared by parallel shards: the first shard to take the
    lock builds and saves (atomically); the others wait for the file and load it.

    No timeout: a build can take hours (n=32 swap graphs at 128k took > 2 h on Kaggle's
    shared CPUs, and a 2 h timeout killed six shards on 2026-10-05). Waiters instead
    check that the lock's owner process is alive and take over a stale lock."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{key}.pt")
    lock = path + ".lock"
    t0, last_note = time.time(), 0.0
    while not os.path.exists(path):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            if not _lock_owner_alive(lock):
                print(f"  stale lock {lock} (owner gone); taking over", flush=True)
                try:
                    os.remove(lock)
                except FileNotFoundError:
                    pass
                continue
            if time.time() - last_note > 600:
                print(f"  waiting for {key} ({(time.time() - t0) / 60:.0f} min)", flush=True)
                last_note = time.time()
            time.sleep(5)
            continue
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        try:
            data = build()
            torch.save(data, path + ".tmp")
            os.replace(path + ".tmp", path)
            return data
        finally:
            os.remove(lock)
    return torch.load(path)


def make_splits(cfg, seed):
    """Same graphs for every width/LR at a given seed; val and test use their own seeds."""
    if "gen" in cfg:
        g, n = cfg["gen"], cfg["n"]
        kw = dict(chord_frac=cfg.get("chord_frac", 0.5), dmin=cfg.get("dmin", 6))
        tag = f"{g}_n{n}_cf{kw['chord_frac']}_d{kw['dmin']}"
        if cfg.get("compact"):   # bit-packed A + component labels (large n), see relabelled_compact
            sets = [cached(f"{tag}_N{num}_s{sd}_pk", lambda num=num, sd=sd:
                           relabelled_compact(g, num, n, sd, **kw))
                    for num, sd in ((cfg.get("train_from", cfg["train"]), seed),
                                    (cfg["val"], seed + 5555), (cfg["test"], seed + 9999))]
            (a, c), va, te = [(Packed(a, n), Components(c)) for a, c in sets]
            return (a[:cfg["train"]], c[:cfg["train"]]), va, te
        # 0/1 matrices stored as uint8 (4x smaller); batches are cast to float on use.
        # train_from: build (or reuse) that larger cached set and train on its first `train`
        # graphs (small-budget pilots at n = 32, where fresh swap graphs are slow to draw).
        tr, va, te = (cached(f"{tag}_N{num}_s{sd}_u8", lambda num=num, sd=sd:
                             tuple(t.to(torch.uint8) for t in relabelled(g, num, n, sd, dtype=np.uint8, **kw)))
                      for num, sd in ((cfg.get("train_from", cfg["train"]), seed),
                                      (cfg["val"], seed + 5555), (cfg["test"], seed + 9999)))
        return tuple(t[:cfg["train"]] for t in tr), va, te
    rng = np.random.default_rng(seed)
    kw = dict(n=cfg["n"], p=0.12, cap=10**6, dist=cfg["dist"])
    tr = make_set(cfg["train"], rng=rng, seed=seed, **kw)
    va = make_set(cfg["val"], rng=rng, seed=seed + 5555, **kw)
    te = make_set(cfg["test"], rng=rng, seed=seed + 9999, **kw)
    return tr, va, te


class ProjectedInput(nn.Module):
    """Q6 control: feed (A + I) P instead of the n-wide adjacency row, with P a fixed
    random n x k matrix (one ±1/sqrt(k) "ID" vector per node). Same tokens, model and
    read-out as the baseline, but the read-in is k-wide for every n, so it no longer
    grows with the graph. P is drawn per run seed and never trained."""

    def __init__(self, n, k, width, depth, heads, seed):
        super().__init__()
        g = torch.Generator().manual_seed(10_000 + seed)
        P = (torch.randint(0, 2, (n, k), generator=g).float() * 2 - 1) / math.sqrt(k)
        self.register_buffer("P", P)
        self.inner = ConnectivityTransformer(k, width, depth, heads)

    def forward(self, Aaug):
        return self.inner(Aaug @ self.P)

    def num_parameters(self):
        return self.inner.num_parameters()


class EdgeBiasModel(nn.Module):
    """Encoding study, structure in attention (2026-11-03). Every attention layer gets the
    edges as an additive score bias: score(i, j) += b[layer, head] * (A + I)_ij, with one
    learned scalar per layer and head (initialised to bias_init; 0 starts at the baseline).
    Only direct edges: no distances, so nothing beyond the adjacency rows is given away
    (Graphormer's shortest-path bias would leak connectivity). Tokens are either
      "adj": the usual (A + I) row, n wide — does easy edge-following lower the width?
      "rid": a fixed random ID per node position, id_dim wide for every n (±1/sqrt(id_dim),
             drawn per run seed, never trained; positions are shuffled per graph, so it is
             only a name) — all structure comes through attention. Is the n-wide row what
             forces the width up?
    Same blocks, final norm and bilinear all-pairs read-out as ConnectivityTransformer."""

    # Plateau fixes (2026-11-05; at n >= 96 runs escape a 0.9 pair-accuracy plateau or don't):
    #   bias_logn  start b at bias_init + log((n - 3.5) / 28.5): keeps the initial attention
    #              mass on N(i) + i (~3.5 entries per row) at its n = 32 value
    #   bias_scale "logn": score += b * log(n) / log(32) * (A + I) (SSMax-style, on the bias only)
    #   loops      run the block stack that many times, weights tied (depth without parameters)
    def __init__(self, n, width, depth, heads, tokens="adj", id_dim=64, seed=0, bias_init=0.0,
                 bias_logn=False, bias_scale=None, loops=1):
        super().__init__()
        self.tokens, self.heads, self.loops = tokens, heads, loops
        self.scale = math.log(n) / math.log(32) if bias_scale == "logn" else 1.0
        if bias_logn:
            bias_init += math.log((n - 3.5) / 28.5)
        if tokens == "rid":
            g = torch.Generator().manual_seed(20_000 + seed)
            ids = (torch.randint(0, 2, (n, id_dim), generator=g).float() * 2 - 1) / math.sqrt(id_dim)
            self.register_buffer("ids", ids)
        self.inner = ConnectivityTransformer(id_dim if tokens == "rid" else n, width, depth, heads)
        # bias_init > 0 starts attention on the edges; with "rid" tokens a zero start leaves the
        # model no structure at all (pilot 2026-11-03: stuck at always-yes for every width)
        self.edge_bias = nn.Parameter(torch.full((depth, heads), float(bias_init)))

    def forward(self, Aaug):
        m, (B, n) = self.inner, Aaug.shape[:2]
        h = m.readin(self.ids.expand(B, -1, -1) if self.tokens == "rid" else Aaug)
        for L, blk in [lb for _ in range(self.loops) for lb in enumerate(m.blocks)]:
            # [B, H, n, n] -> [B * H, n, n], batch b / head h at row b * H + h (MHA's layout)
            bias = (Aaug.unsqueeze(1) * (self.scale * self.edge_bias[L]).view(1, -1, 1, 1)).reshape(
                B * self.heads, n, n)
            z = blk.norm1(h)
            a, _ = blk.attn(z, z, z, attn_mask=bias, need_weights=False)
            h = h + blk.dropout(a)
            h = h + blk.dropout(blk.ffn(blk.norm2(h)))
        h = m.norm(h)
        logits = torch.bmm(m.W(h), h.transpose(1, 2))
        return 0.5 * (logits + logits.transpose(1, 2))

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class EdgeTokenModel(nn.Module):
    """Encoding study, edge-list input (Sanford et al. 2024a): one token per vertex
    (type + id(v)) and one per edge (type + id(u) + id(v)), ids a learned n-entry table,
    no positions (the edge order carries no information). Built on the fly from the same
    A + I as the baseline; padded edge slots are masked out. Same bidirectional encoder
    blocks and bilinear all-pairs read-out on the vertex tokens as ConnectivityTransformer,
    so only the input encoding differs from q3."""

    def __init__(self, n, width, depth, heads):
        super().__init__()
        self.n = n
        self.typ = nn.Embedding(2, width)
        self.node = nn.Embedding(n, width)
        self.blocks = nn.ModuleList([_EncoderBlock(width, heads, 0.0) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.W = nn.Linear(width, width, bias=False)
        self.register_buffer("iu", torch.triu_indices(n, n, 1), persistent=False)

    def forward(self, Aaug):                          # [B, n, n] -> [B, n, n] logits
        B, n = Aaug.size(0), self.n
        present = Aaug[:, self.iu[0], self.iu[1]] > 0                  # [B, n(n-1)/2]
        count = present.sum(1)
        order = torch.argsort(present.to(torch.int8), dim=1, descending=True,
                              stable=True)[:, :int(count.max())]       # edges first
        u, v = self.iu[0][order], self.iu[1][order]                    # [B, E]
        pad = torch.arange(order.size(1), device=Aaug.device)[None] >= count[:, None]
        verts = (self.typ.weight[0] + self.node.weight).expand(B, n, -1)
        edges = self.typ.weight[1] + self.node(u) + self.node(v)
        h = torch.cat([verts, edges], 1)
        mask = torch.cat([torch.zeros(B, n, dtype=torch.bool, device=Aaug.device), pad], 1)
        for blk in self.blocks:
            h = blk(h, mask)
        h = self.norm(h[:, :n])
        logits = torch.bmm(self.W(h), h.transpose(1, 2))
        return 0.5 * (logits + logits.transpose(1, 2))

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class WalkInput(nn.Module):
    """Encoding study, precomputed walks. Each node token is its adjacency row plus
      "khop": its k-hop reachability row [(A + I)^k > 0] (n more entries) — k hops
              given for free, so the task left is connectivity at diameter / k;
      "rwse": its random-walk return probabilities diag(P^j), j = 1..k, P = D^-1 (A + I)
              (k more entries; Dwivedi et al. 2022, the GraphGPS default).
    Built on the fly from A + I; same model and read-out as the baseline."""

    def __init__(self, n, mode, k, width, depth, heads):
        super().__init__()
        self.mode, self.k = mode, k
        self.inner = ConnectivityTransformer(n + (n if mode == "khop" else k), width, depth, heads)

    def forward(self, Aaug):
        if self.mode == "khop":
            M = Aaug
            for _ in range(self.k - 1):
                M = (M @ Aaug).clamp_(max=1.0)           # stays 0/1, no overflow
            return self.inner(torch.cat([Aaug, M], -1))
        P = Aaug / Aaug.sum(-1, keepdim=True)
        M, diags = P, []
        for _ in range(self.k):
            diags.append(torch.diagonal(M, dim1=-2, dim2=-1))
            M = M @ P
        return self.inner(torch.cat([Aaug, torch.stack(diags, -1)], -1))

    def num_parameters(self):
        return self.inner.num_parameters()


class AuxHopModel(nn.Module):
    """Auxiliary k-hop supervision (2026-11-02). The baseline model and adjacency-row input,
    plus a bilinear head on the output of block L predicting the k-hop reachability matrix
    [(A + I)^k > 0] for every (L, k) in `aux` — e.g. {1: 2, 2: 4, 3: 8}, the doubling of the
    log-depth construction. The heads are trained only (aux_weight x BCE each) and dropped
    at test time, so the input and the test-time model equal the baseline. Does guiding the
    computation hop by hop lower the width the way giving hops in the input (khop) does?"""

    def __init__(self, n, width, depth, heads, aux):
        super().__init__()
        self.inner = ConnectivityTransformer(n, width, depth, heads)
        self.aux = {int(L): int(k) for L, k in aux.items()}
        assert all(1 <= L <= depth for L in self.aux), f"aux layers {aux} vs depth {depth}"
        self.heads = nn.ModuleDict({str(L): nn.ModuleDict({"norm": nn.LayerNorm(width),
                                                            "W": nn.Linear(width, width, bias=False)})
                                    for L in self.aux})

    def forward(self, Aaug, with_aux=False):
        m = self.inner
        h, outs = m.readin(Aaug), {}
        for L, blk in enumerate(m.blocks, 1):
            h = blk(h, None, None)
            if with_aux and L in self.aux:
                hd = self.heads[str(L)]
                z = hd["norm"](h)
                lo = torch.bmm(hd["W"](z), z.transpose(1, 2))
                outs[L] = 0.5 * (lo + lo.transpose(1, 2))
        h = m.norm(h)
        logits = torch.bmm(m.W(h), h.transpose(1, 2))
        logits = 0.5 * (logits + logits.transpose(1, 2))
        return (logits, outs) if with_aux else logits

    @staticmethod
    def hop_targets(Aaug, ks):
        """{k: [(A + I)^k > 0]} for the k in ks, by repeated 0/1 products (as WalkInput)."""
        out, M, k = {}, Aaug, 1
        for kk in sorted(set(ks)):
            while k < kk:
                M = (M @ Aaug).clamp_(max=1.0); k += 1
            out[kk] = M
        return out

    def aux_loss(self, Aaug, outs):
        T = self.hop_targets(Aaug, self.aux.values())
        return sum(F.binary_cross_entropy_with_logits(outs[L], T[k]) for L, k in self.aux.items())

    def num_parameters(self):   # test-time model: the heads are training-only
        return self.inner.num_parameters()


@torch.no_grad()
def aux_metrics(model, A, bs=128):
    """Pair accuracy of each auxiliary head against its k-hop target, {"L<L>_k<k>": acc}."""
    model.eval()
    n, off = A.size(1), None
    acc = {L: 0.0 for L in model.aux}
    for i in range(0, A.size(0), bs):
        Ab = dense(A[i:i+bs].to(DEVICE)).float()
        if off is None:
            off = ~torch.eye(n, dtype=torch.bool, device=DEVICE)
        _, outs = model(Ab, with_aux=True)
        T = model.hop_targets(Ab, model.aux.values())
        for L, k in model.aux.items():
            acc[L] += ((outs[L] > 0) == (T[k] > 0.5))[:, off].float().mean(dim=1).sum().item()
    return {f"L{L}_k{k}": acc[L] / A.size(0) for L, k in model.aux.items()}


def build_model(cfg, width, heads, seed):
    if cfg.get("edge_bias"):
        return EdgeBiasModel(cfg["n"], width, cfg["depth"], heads, cfg.get("tokens", "adj"),
                             cfg.get("id_dim", 64), seed, cfg.get("bias_init", 0.0),
                             cfg.get("bias_logn", False), cfg.get("bias_scale"), cfg.get("loops", 1))
    if cfg.get("aux"):
        return AuxHopModel(cfg["n"], width, cfg["depth"], heads, cfg["aux"])
    if cfg.get("input", "adj") == "idproj":
        return ProjectedInput(cfg["n"], cfg["id_dim"], width, cfg["depth"], heads, seed)
    if cfg.get("input") in ("khop", "rwse"):
        return WalkInput(cfg["n"], cfg["input"], cfg["walk_k"], width, cfg["depth"], heads)
    if cfg.get("input") == "edges":
        return EdgeTokenModel(cfg["n"], width, cfg["depth"], heads)
    return ConnectivityTransformer(cfg["n"], width, cfg["depth"], heads)


def train_one(cfg, width, lr, seed, splits):
    (Atr, Rtr), (Ava, Rva), (Ate, Rte) = splits
    set_seed(seed)
    heads = max(1, width // cfg["head_dim"])
    model = build_model(cfg, width, heads, seed).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    Atr_d, Rtr_d = Atr.to(DEVICE), Rtr.to(DEVICE)
    N, bs, epochs = Atr.size(0), cfg["batch"], cfg["epochs"]
    sched = None
    if cfg.get("schedule") == "cosine":
        total = epochs * math.ceil(N / bs)
        warm = max(1, int(cfg.get("warmup_frac", 0.0) * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm
            else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, total - warm))))
    elif cfg.get("schedule") == "wsd":   # warmup, stable at peak, linear decay over the last decay_frac
        total = epochs * math.ceil(N / bs)
        warm = max(1, int(cfg.get("warmup_frac", 0.0) * total))
        dec = max(1, int(cfg.get("decay_frac", 0.2) * total))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: (t + 1) / warm if t < warm
            else min(1.0, (total - t) / dec))
    history, t0 = [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(N, device=DEVICE)
        tot = 0.0
        for i in range(0, N, bs):
            idx = perm[i:i+bs]
            Ab = dense(Atr_d[idx]).float()
            if cfg.get("aux"):
                logits, outs = model(Ab, with_aux=True)
                loss = (F.binary_cross_entropy_with_logits(logits, dense(Rtr_d[idx]).float())
                        + cfg.get("aux_weight", 0.3) * model.aux_loss(Ab, outs))
            else:
                loss = F.binary_cross_entropy_with_logits(model(Ab), dense(Rtr_d[idx]).float())
            opt.zero_grad(); loss.backward()
            if cfg.get("clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"])
            opt.step()
            if sched is not None:
                sched.step()
            tot += loss.item() * idx.size(0)
        if epoch % max(1, epochs // 15) == 0 or epoch in (1, epochs):
            test, test_pair = metrics(model, Ate, Rte, bs)
            k = min(N, 8000)   # first 8000 train graphs: enough, and cheap at N = 128k
            train, train_pair = metrics(model, Atr_d[:k], Rtr_d[:k], bs)
            history.append({"epoch": epoch, "loss": tot / N,
                            "train": train, "train_pair": train_pair,
                            **dict(zip(("val", "val_pair"), metrics(model, Ava, Rva, bs))),
                            "test": test, "test_pair": test_pair,
                            **({"aux": aux_metrics(model, Ate[:1000], bs)} if cfg.get("aux") else {})})
            if time.time() - t0 > 60 * cfg.get("max_minutes", float("inf")):
                break   # per-run cap: keep what was learned so far, flagged below

    best = max(history, key=lambda h: h["val"])
    if cfg.get("save_models"):   # final weights, for probe_layers.py
        mdir = os.path.join(OUT_DIR, "models", cfg["save_models"])
        os.makedirs(mdir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(
            mdir, f"n{cfg['n']}_L{cfg['depth']}_m{width}_lr{lr:g}_s{seed}.pt"))
    return {"width": width, "lr": lr, "seed": seed, "heads": heads, "train_size": N,
            "params": model.num_parameters(), "seconds": round(time.time() - t0, 1),
            "final": history[-1], "best_val": best, "history": history,
            **({"truncated": True} if history[-1]["epoch"] < epochs else {})}


def pending(cfg, done):
    """(width, lr, seed, train size, n, depth) of every run of cfg not in done."""
    sizes = cfg.get("train_sizes", [cfg["train"]])
    ns, depths = cfg.get("ns", [cfg.get("n")]), cfg.get("depths", [cfg.get("depth")])
    # optional widths per n or per depth (around each threshold); per-n wins
    by_n, by_depth = cfg.get("widths_by_n", {}), cfg.get("widths_by_depth", {})
    return [(w, lr, s, size, n, d) for s, n, d, size in
            itertools.product(cfg["seeds"], ns, depths, sizes)
            for w, lr in itertools.product(by_n.get(n, by_depth.get(d, cfg["widths"])), cfg["lrs"])
            if (w, lr, s, size, n, resolve_depth(d, n)) not in done]


def run_sweep(name, smoke=False, shard=(0, 1)):
    cfg = dict(SWEEPS[name])
    if smoke:
        cfg.update(widths=cfg["widths"][:2], lrs=cfg["lrs"][:2], seeds=cfg["seeds"][:1],
                   epochs=2, train=256, val=64, test=64)
        cfg.pop("steps", None)
        cfg.pop("train_from", None)
        for key in ("widths_by_n", "widths_by_depth"):
            if key in cfg:
                cfg[key] = {k: ws[:2] for k, ws in cfg[key].items()}
        if "train_sizes" in cfg:
            cfg["train_sizes"] = [128, 256]
        name = f"{name}_smoke"
    os.makedirs(OUT_DIR, exist_ok=True)
    # Parallel shards each append to their own file so lines never interleave.
    suffix = f".shard{shard[0]}of{shard[1]}" if shard[1] > 1 else ""
    path = os.path.join(OUT_DIR, f"{name}{suffix}.jsonl")
    done = {run_key(r) for r in load_runs(name)}
    # shard the full run list, then drop finished runs: slicing only the pending runs gave a shard
    # that started after another had saved a run a shifted slice (ebd12, 2026-11-06: 3 runs twice,
    # 6 never)
    todo = [t for t in pending(cfg, set())[shard[0]::shard[1]]
            if (*t[:5], resolve_depth(t[5], t[4])) not in done]
    print(f"Device {DEVICE} | sweep {name} shard {shard[0]}/{shard[1]}: "
          f"{len(todo)} runs to go ({len(done)} on disk)")

    splits = {}
    for k, (w, lr, s, size, n, d) in enumerate(todo, 1):
        c = point(cfg, n, d, size)
        if (s, n, size) not in splits:
            splits.clear()             # one dataset in memory at a time (n=128 is large)
            print(f"  loading data for seed {s}, n={n}, {size} train graphs...")
            # keep the train set on the GPU only: a CPU copy per worker filled a T4 VM's 12.7 GB
            # RAM with 4 workers (q3lr_d12h8, 2026-11-12); train_one's .to(DEVICE) is then a no-op
            (Atr, Rtr), va, te = make_splits(c, s)
            splits[(s, n, size)] = ((Atr.to(DEVICE), Rtr.to(DEVICE)), va, te)
            del Atr, Rtr
        r = train_one(c, w, lr, s, splits[(s, n, size)])
        r["sweep"], r["config"] = name, {k2: v for k2, v in c.items() if k2 not in
                                         ("widths", "lrs", "seeds", "train_sizes", "ns", "depths")}
        with open(path, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"  [{k}/{len(todo)}] n={n:<3d} L={c['depth']:<2d} N={size:<5d} m={w:<4d} H={r['heads']:<3d} lr={lr:<7g} seed={s}  "
              f"train={r['final']['train']:.3f} val={r['best_val']['val']:.3f} "
              f"test@bestval={r['best_val']['test']:.3f} test@final={r['final']['test']:.3f}  "
              f"({r['seconds']}s)")


def _prepare_one(args):
    c, s = args
    make_splits(c, s)
    return c["n"], c["train"], s


def prepare(name, workers=None):
    """Build every cached dataset a sweep needs, in parallel, before training starts."""
    from multiprocessing import Pool
    cfg = SWEEPS[name]
    if "gen" not in cfg:
        print(f"{name}: no cached data to prepare")
        return
    # only the datasets of runs still to do (a resumed sweep need not rebuild finished seeds)
    done = {run_key(r) for r in load_runs(name)}
    jobs = {(n, size, s): (point(cfg, n, d, size), s)
            for _, _, s, size, n, d in pending(cfg, done)}
    if not jobs:
        print(f"{name}: nothing left to run")
        return
    # cap by RAM: a uint8 set of `size` graphs holds A and R (2 n^2 bytes per graph) and its
    # build peaks at ~2x that. 4 n = 128 seeds at once on Kaggle (30 GB) got a Pool worker
    # killed and Pool waited on it forever (2026-11-06, no output for 11 h).
    per = (lambda n: n * n / 4 + 4 * n) if cfg.get("compact") else (lambda n: 4 * n * n)
    peak = max(size * per(n) for n, size, _ in jobs)
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    workers = workers or max(1, min(len(jobs), os.cpu_count() or 1, int(0.7 * ram // peak)))
    print(f"{name}: preparing {len(jobs)} datasets with {workers} processes -> {CACHE_DIR}")
    t0 = time.time()
    with Pool(workers) as pool:
        for n, size, s in pool.imap_unordered(_prepare_one, list(jobs.values())):
            print(f"  ready: n={n} train={size} seed={s}  ({time.time() - t0:.0f}s)", flush=True)


def analyze(name, thresholds=(0.90, 0.95, 0.99)):
    runs = load_runs(name)
    if not runs:
        print(f"no runs for {name}")
        return
    cells = sorted({cell(r) for r in runs})
    tuned = {}
    for c in cells:
        label = f"{name} (n={c[0]}, depth={c[1]}, train={c[2]})" if len(cells) > 1 else name
        tuned[c] = report([r for r in runs if cell(r) == c], label, thresholds)
    if len(cells) > 1:
        widths = sorted({r["width"] for r in runs})
        heads = [f"n{c[0]} L{c[1]} N{c[2]}" for c in cells]
        print("\nTuned test exact-match by width x (n, depth, train size); train acc in brackets:")
        print("  m     " + "".join(f"{h:>17}" for h in heads))
        for w in widths:
            row = []
            for c in cells:
                t = tuned[c].get(w)
                row.append(f"{np.mean(t[0]):10.3f} ({np.mean(t[1]):.2f})" if t else f"{'-':>17}")
            print(f"  {w:<6d}" + "".join(row))


def curves(name):
    """Test exact-match / pair accuracy at every evaluation, one line per run."""
    for r in sorted(load_runs(name), key=lambda r: (*cell(r), r["width"], r["lr"], r["seed"])):
        c = r["config"]
        print(f"\nn={c['n']} L={c['depth']} N={train_size(r)} m={r['width']} lr={r['lr']:g} "
              f"seed={r['seed']}  ({r['seconds']}s)")
        print("  epoch  " + " ".join(f"{h['epoch']:>6d}" for h in r["history"]))
        for key in ("train", "test", "test_pair"):
            print(f"  {key:<7}" + " ".join(f"{h.get(key, float('nan')):6.3f}" for h in r["history"]))


def crossing(widths, ys, th):
    """Width where a curve first reaches th, interpolated linearly in log2(width)."""
    if ys[0] >= th:
        return widths[0]
    for i in range(1, len(widths)):
        if ys[i - 1] < th <= ys[i]:
            f = (th - ys[i - 1]) / (ys[i] - ys[i - 1])
            return 2 ** (math.log2(widths[i - 1]) + f * math.log2(widths[i] / widths[i - 1]))
    return float("nan")


def scaling(name, th=0.95, max_width=None, also=()):
    """Critical width vs n: where the seed-mean curve crosses `th` for fitting (final
    train pair accuracy) and generalizing (final test pair accuracy), per seed and
    pooled, with a log-log slope across n for each (depth, train size). "seed-mean" is
    the mean of the per-seed crossings — sturdier than the pooled crossing when one
    seed dips below the threshold at a single width (the pooled mean curve then
    crosses late).

    Both use the final epoch: the best-val checkpoint is chosen on validation
    *exact-match*, which ties at 0.5 when no graph is fully right, and then picks
    epoch 1 — whose pair accuracy is the trivial predictor's, not the model's."""
    own = load_runs(name)
    groups_own = {(c[1], c[2]) for c in map(cell, own)}
    extra = [r for a in also for r in load_runs(a) if cell(r)[1:] in groups_own]
    runs = [r for r in own + extra if max_width is None or r["width"] <= max_width]
    groups = sorted({(c[1], c[2]) for c in map(cell, runs)})
    for depth, size in groups:
        sub = [r for r in runs if cell(r)[1:] == (depth, size)]
        ns, widths = sorted({cell(r)[0] for r in sub}), sorted({r["width"] for r in sub})
        seeds = sorted({r["seed"] for r in sub})
        print(f"\n{name}: depth={depth} train={size} threshold={th}"
              + (f" widths<={max_width}" if max_width else ""))
        for label, key, at in (("fit", "train_pair", "final"), ("generalize", "test_pair", "final")):
            pooled, seedmean = {}, {}
            for n in ns:
                # only the widths run at this n (grids differ per n; a missing width
                # would be NaN and block the interpolation across it)
                ws = [w for w in widths if any(cell(r)[0] == n and r["width"] == w for r in sub)]
                def curve(ss):
                    # .get: runs recovered from a notebook log have no train_pair
                    return [np.mean([r[at].get(key, float("nan")) for r in sub
                                     if cell(r)[0] == n and r["width"] == w and r["seed"] in ss])
                            for w in ws]
                if np.isnan(curve(seeds)).all():
                    print(f"  {label:<10} n={n:<4} n/a (no {key} in these runs)")
                    pooled[n] = seedmean[n] = float("nan")
                    continue
                pooled[n] = crossing(ws, curve(seeds), th)
                per = [crossing(ws, curve([s]), th) for s in seeds]
                seedmean[n] = float("nan") if any(map(math.isnan, per)) else float(np.mean(per))
                print(f"  {label:<10} n={n:<4} m*={pooled[n]:6.1f}   seed-mean {seedmean[n]:6.1f}"
                      "   per seed: " + ", ".join("  >max" if math.isnan(v) else f"{v:6.1f}"
                                                  for v in per))
            for tag, est in (("pooled", pooled), ("seed-mean", seedmean)):
                ok = [(n, m) for n, m in est.items() if not math.isnan(m)]
                if len(ok) >= 2:
                    b = np.polyfit(np.log([n for n, _ in ok]), np.log([m for _, m in ok]), 1)[0]
                    print(f"  {label:<10} slope ({tag}) d log m*/d log n = {b:.2f} "
                          f"over n={[n for n, _ in ok]}")


def report(runs, name, thresholds):
    """Tables for one training-set size; returns {width: (tuned test, tuned train)}."""
    cfg = runs[0]["config"]
    widths = sorted({r["width"] for r in runs})
    lrs = sorted({r["lr"] for r in runs})
    seeds = sorted({r["seed"] for r in runs})
    by = {run_key(r)[:3]: r for r in runs}   # one training-set size here

    def test(r):
        return r["best_val"]["test"]

    print(f"\n{name}: n={cfg['n']} depth={cfg['depth']} head_dim={cfg['head_dim']} "
          f"epochs={cfg['epochs']} | {len(runs)} runs")
    print("\nMean test exact-match (best-val epoch) over seeds, by width x LR:")
    print("  m     " + "".join(f"{lr:>9g}" for lr in lrs))
    for w in widths:
        row = []
        for lr in lrs:
            v = [test(by[(w, lr, s)]) for s in seeds if (w, lr, s) in by]
            row.append(f"{np.mean(v):9.3f}" if v else f"{'-':>9}")
        print(f"  {w:<6d}" + "".join(row))

    # Fixed LR vs per-seed tuned LR (picked on validation, reported on test).
    fixed = cfg["fixed_lr"]
    per_width, tuned = {}, {}
    print(f"\nFixed LR ({fixed:g}) vs tuned LR (best val per width and seed):")
    print("  m      fixed_test   tuned_test   tuned_pair   tuned_lrs")
    for w in widths:
        f_acc, t_acc, t_lr, t_pair = [], [], [], []
        for s in seeds:
            cands = [by[(w, lr, s)] for lr in lrs if (w, lr, s) in by]
            if not cands:
                continue
            if (w, fixed, s) in by:
                f_acc.append(test(by[(w, fixed, s)]))
            b = max(cands, key=lambda r: r["best_val"]["val"])
            t_acc.append(test(b)); t_lr.append(b["lr"])
            t_pair.append(b["final"].get("test_pair", float("nan")))   # final: see scaling()
            tuned.setdefault(w, ([], []))[0].append(test(b))
            tuned[w][1].append(b["final"]["train"])
        per_width[w] = (f_acc, t_acc, t_pair)
        print(f"  {w:<6d} {np.mean(f_acc):10.3f}   {np.mean(t_acc):10.3f}   "
              f"{np.mean(t_pair):10.3f}   {', '.join(f'{x:g}' for x in t_lr)}")

    print("\nCritical width m* (smallest m where >= 2/3 of seeds reach the threshold):")
    for th in thresholds:
        out = []
        for label, i in (("fixed", 0), ("tuned", 1)):
            ms = [w for w in widths
                  if per_width[w][i] and np.mean(np.array(per_width[w][i]) >= th) >= 2 / 3]
            out.append(f"{label}={ms[0] if ms else 'none'}")
        print(f"  threshold {th:.2f}: " + "  ".join(out))
    # Exact-match gets stricter as n^2 grows; the pair-accuracy threshold is the soft twin.
    print("Critical width by tuned pair accuracy:")
    for th in (0.95, 0.99):
        ms = [w for w in widths
              if per_width[w][2] and np.mean(np.array(per_width[w][2]) >= th) >= 2 / 3]
        print(f"  pair >= {th:.2f}: m*={ms[0] if ms else 'none'}")
    return tuned


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep", choices=sorted(SWEEPS))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/k: run every k-th pending run from i")
    ap.add_argument("--curves", action="store_true", help="per-run learning curves")
    ap.add_argument("--prepare", action="store_true", help="build the sweep's datasets first")
    ap.add_argument("--scaling", action="store_true", help="critical width vs n, log-log slope")
    ap.add_argument("--max-width", type=int, default=None, help="--scaling: drop wider runs")
    ap.add_argument("--also", nargs="*", default=[],
                    help="--scaling: add runs of other sweeps in the same (depth, train size)")
    a = ap.parse_args()
    if a.scaling:
        scaling(a.sweep, max_width=a.max_width, also=a.also)
    elif a.prepare:
        prepare(a.sweep)
    elif a.curves:
        curves(f"{a.sweep}_smoke" if a.smoke else a.sweep)
    elif a.analyze:
        analyze(f"{a.sweep}_smoke" if a.smoke else a.sweep)
    else:
        i, k = map(int, a.shard.split("/"))
        run_sweep(a.sweep, smoke=a.smoke, shard=(i, k))
