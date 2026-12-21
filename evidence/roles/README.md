# Which telescope should change roles?

21 December 2026 · 1.3 mm · Eight vehicles · Two synthetic lensed sources

A short or long role means a preferred projected spatial-frequency band for local steering. No telescope controls the length of a baseline by itself. The frozen [image-reward controller](../aperture/README.md) still chooses each burn. This study trains a separate one-time role decision at MET 2880 s.

## Experiment

For releases 97000–97031 fly all short, then eight alternatives with one long vehicle. Replay both source models on each trajectory. Credit is the reduction in normalized second-leg image error relative to all short. Fit a shared ridge regression per source class on 256 vehicle examples. Standardize six local features across training vehicles and penalize slopes with λ = 4. Inputs are packet count, projected range mean, dispersion and minimum, mean projected range rate and projected neighbor centroid distance. Each vehicle selects long independently for positive predicted credit. The prior knowledge of source class and the two band choices remain imposed. Centralized training uses truth. This is supervised counterfactual credit prediction on top of a prior RL policy.

For 98000–98031, run five policies against each sky with common navigation, communication and disturbance draws. Image scores average three paired phase and thermal realizations over MET 5040–7200 s. The shuffled control permutes chosen roles within each release. Split assigns four long roles randomly. Both controls use a single fixed permutation per release. Repeated all-short or all-long trajectories across skies are not independent. Paired 95% percentile intervals use 10,000 bootstrap resamples of 32 releases per source, without multiplicity correction.

| Einstein radius (arcsec) | All short | Local | Shuffled | Split | All long | Mixed releases |
|---|---:|---:|---:|---:|---:|---:|
| 0.707 | 0.8351 | 0.8437 | 0.8376 | 0.8736 | 0.9146 | 16/32 |
| 0.420 | 0.9583 | 0.9776 | 0.9721 | 1.0284 | 1.0983 | 21/32 |

Lower unitless image error is better. Local minus all-short was +0.00857 [0.00084, 0.01750] and +0.01929 [0.00303, 0.03815]. Local minus shuffled intervals both include zero. Scaling each flight's noiseless RMS correlated visibility to 15 mJy before adding noise leaves a local disadvantage of +0.00799 and +0.01609. This artificial normalization changes effective source flux and leaves spectral shape and sample counts uncontrolled.

## Where the opportunity remains

A retrospective selector sees nine completed alternatives per release. It picks the smallest error on noise draw 0, then evaluates that same trajectory on draws 1–3. Draws 1 and 2 overlap the main experiment. Only the selection and scoring draws within this diagnostic are disjoint. The selector chose one long telescope in 31/32 releases for each sky. Its mean error changed from 0.82832 to 0.80706 and from 0.95261 to 0.91967. Paired differences were −0.02126 [−0.03962, −0.00386] and −0.03293 [−0.05357, −0.01513]. These estimates condition on the same trajectories and source models. The selector cannot run onboard and gives no guarantee of global optimality.

[Release 98016](Roles.mp4) had the largest three-draw local loss on the smaller source. Vehicle 1 chose long. The shuffled control moved that role to vehicle 6. The first noise draw is animated. All final map errors were checked independently against the scoring routine. Maps begin after the first quiet exposure of leg two. Spacecraft meshes are enlarged 13×. The local camera follows all eight vehicles.

[Trials](trials.csv) · [Contrasts](paired.csv) · [Single switches](individual.csv) · [Hindsight choices](reference.csv) · [Journal](../../journey/2026-12-21/roles/README.md)

## Reproduce

    python mixed_roles.py
    python role_audit.py
    python role_reference.py
    python role_movie.py
    python -m unittest discover

Run in sequence with the same Python dependencies and raster library as the earlier aperture study. The reference uses vehicle −1 for all short. Positive credit in individual.csv means improvement. The same collective credit is repeated for each chosen vehicle within a release. Do not sum that column across vehicles.
