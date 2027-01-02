# PLACE_Sequence_SeqNet

**PAI-SG Phase 11 `SeqNet` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

> Trained and tested on KITTI Object (CC BY-NC-SA 3.0): **the released weights are for non-commercial use only**; the data are not included.

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| SeqNet | `representation.feature_embedding` | supervised (place identity) | from_scratch, S budget | pass | 1.000 | 6 / 6 |

## Method

A temporal convolution makes a sequence descriptor for the shortlist, single-frame descriptors re-rank it by sequence matching. Reference: grey 32x32 pixels of the single frame; minimum = reference + 0.05 (above 0.90: half of its remaining error must go).

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: Garg & Milford, SeqNet: Learning descriptors for sequence-based hierarchical place recognition, IEEE RA-L 2021

## Results

Data: KITTI Object images (frame id mod 5 = 0 for testing) joined to a synthetic route; a 96x160 window moves along it. Database traverse with 40 px per frame, query traverse with another speed, darker, blurred, noisy and slightly warped.

Value: recall@1 (a match within 2 database frames is correct).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `ps_seqnet` | 1.000 | 0.642 | 0.692 | 0.576 -> 0.029 | pass |
| 778 | `ps_seqnet_s778` | 0.995 | 0.642 | 0.692 | 0.604 -> 0.033 | pass |
| 779 | `ps_seqnet_s779` | 0.999 | 0.642 | 0.692 | 0.562 -> 0.033 | pass |
| 780 | `ps_seqnet_s780` | 1.000 | 0.642 | 0.692 | 0.541 -> 0.033 | pass |
| 781 | `ps_seqnet_s781` | 1.000 | 0.642 | 0.692 | 0.577 -> 0.034 | pass |
| 782 | `ps_seqnet_s782` | 1.000 | 0.642 | 0.692 | 0.530 -> 0.032 | pass |

All 6 finished seeds: mean 0.999, range 0.995 - 1.000 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| database | 1196 |
| queries | 1192 |
| params | 1952688 |
| train_min | 2.6 |
| recall1_single_descriptor | 0.8994 |
| simple_reference_recall1 | 0.6416 |
| peak_vram_gb | 0.83 |

</details>

KITTI Object has no second drive through a place, so the route and the change of conditions are synthetic. This says nothing about seasons, day and night or viewpoint changes of real routes.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `ps_seqnet_model.pth` (7.8 MB), SHA-256 `a20255c91574caf4e5ae30a9013f2b016928211f527059dfdae0bb8129e4d786`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_seq.py --model seqnet --name ps_seqnet
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
