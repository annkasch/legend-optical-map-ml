# Input experiments

Which per-photon inputs were tried, on which configs, and what they gave. How the inputs are
built: `docs/line-of-sight.md`, `docs/photon-store.md` (extra columns, PhotonPath),
`docs/data-config.md` (views). Details and plots: the analysis folder named per entry.

## Line of sight (box `x+300+500_y-100+100_z-100+100`)

Motivation (repeated-photon truth): the true detection probability has a bright group (rays
that reach a fibre directly) and a dim group (rays that end in Ge, copper or open LAr); the
surrogates on raw position and direction blur the two. A boosted tree on 1M store photons
reached learned fraction 0.11 from raw inputs and 0.74 with the line-of-sight columns
(surrogates 0.57).

Geometry check: on the 5000 repeated photons, 83 % of the rays that met a box meet no opaque
solid with the exact shapes (fibre 38 %, wall 26 %, Ge 11 %; PEN 8 %, still opaque solid 17 %).

Configs: fields `configs/photon_x+300+500_y-100+100_z-100+100/field_raw_mom.cos_lr3e-3_p40_b16384_los.yaml`
(store sidecar `los`, `dim_phi: 15`) and `..._los_mesh.yaml` (`los_mesh`, `dim_phi: 16`); voxel
views `theta_absolute_los` and `theta_absolute_los_mesh` of
`voxel_sets_x+300+500_y-100+100_z-100+100_5mm`, each with an MLP + BLL twin
(`mlp_bll.theta_absolute_los[_mesh].lr3e-3.yaml`) and the score configs of the MLP and of the
field with the same columns.

Result (2026-12-05): exact shapes raise the learned fraction on the repeated photons from
0.805 / 0.808 to 0.875 / 0.872 (MLP / field); the voxel NLL (`benchmark.yaml`) is unchanged
within noise, the field with meshes predicts the rate +5.5 % too high.

## End stage (PhotonPath rerun, box)

### Fields (options E2)

Configs: `field_raw_mom.cos_lr3e-3_p40_b16384_stage.yaml` (vertex, momentum, stage;
`dim_phi: 8`) and `..._los_mesh_stage.yaml` (`extra_columns: [los_mesh, stage]`,
`dim_phi: 18`), selected on the store's validation photons, without voxel evaluation or score
config.

Result (v1, 2026-12-07, store validation, hit log loss): 33.54 mbit/photon for both, against
41.66 (vertex + momentum) and 41.22 (+ los_mesh); both use all inputs. On green photons the loss
equals that of a constant P(hit | green) = 1.76 % (gain +0.001 ± 0.024 mbit per green photon):
the 3688 validation hits do not resolve a dependence of P(hit | green) on vertex, direction or
line of sight. The predicted spread within green photons (sd 1.3 % / 5 % of the mean) would gain
only 0.002 / 0.03 mbit, so a variation of that size is below what this set can test.
On the repeated photons rerun with PhotonPath (`docs/datasets.md`; 2000 repeats per photon)
P(hit | green) is consistent with one constant (1.74 %, chi2 / dof 4775 / 4714), and q · (green
fraction) has learned fraction 1.008: in the box the per-photon hit rate is the green fraction
times a constant, so all that is left for a surrogate is P(green | x).

### Voxel models and RESuM (options E4)

Configs (`voxel_sets_x+300+500_y-100+100_z-100+100_5mm`): view `theta_absolute_stage` with the
MLP + BLL `mlp_bll.theta_absolute_stage.lr3e-3.yaml`, the RESuM support network
`mlp_bll.lf1.theta_absolute_stage.lr3e-3.yaml` and its MFGP pair
`mfgp.mlp_bll_lf1_stage.log(.hetnoise).yaml` (level 0 the support network's mean on
evt_2_train with each photon's own stage, the GP on the voxel centre only).

Result (v1, 2026-12-08, rate_1_val = rate_validation/hf, 1000 voxels;
`analysis/2026-12-08_e4_stage_resum`):
- MFGP with the stage support network as level 0: predictive count NLL 2.995 (both noise
  models), RMSE 0.98e-3, Pearson r 0.52, calibration slope 0.97, against 3.049-3.068 / 1.02-1.04e-3
  / 0.46 / 0.71-0.90 for the lf1 MFGPs without stage and 3.057-3.062 for the raw-LF MFGPs. The
  GP sees only voxel centres, so this is a usable surrogate. The stage is a by-product of the
  LF simulation that already exists for the evt_2_train voxels: per voxel the support network's
  mean is about P(hit | green) times the voxel's green fraction (about 390 green photons
  instead of about 7 hits), a less noisy LF level.
- The event models with stage, scored on own photons, are an upper bound only: a voxel's
  simulated green photons already tell how many hits it can have. From the network mean
  alone: plugin count NLL 2.955 (LF2 + HF) and 2.950 (lf1) against 3.031 for the same MLP + BLL
  without stage on own photons (RMSE 0.94-0.95e-3 against 1.01e-3).
- Their Bayesian last layer: with the stage as input the network is certain that UV photons
  (end_stage 0, half of all photons) never hit and puts their logits at about -24 (LF2 + HF) or
  -18 (lf1), so p(1 - p) is about 1e-11 to 1e-8 and these photons add nothing to the Hessian
  (share of its trace < 0.2 %; green photons 65-95 %). The feature directions that vary mainly
  on UV photons (63 / 71 of 257 with eigenvalue < 1e-3) are held only by the prior (sd 0.4), so
  the weight draws shift the logits of UV photons by sd 7.9 (LF2 + HF) or 2.7 (lf1). At -24 +- 8 a
  draw reaches p > 1 % for 0.7 % of the draws, which lifts the mean over the draws by about
  0.0008 (observed 0.0011): the LF2 + HF score file (mean of the draws 0.0055 against 0.0045
  observed, slope 0.35) shows the last layer's failure, not the network's; in the lf1 run the
  same effect is negligible (logit -18 +- 2.7). Not dead units (GELU; feature rank 256, no unit
  silent in training is active in validation). The MFGP uses only the network mean.
  (`analysis/2026-12-08_e4_stage_resum/last_layer_diag.md`, job 62885584.)
