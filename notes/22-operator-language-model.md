# Operator language model

Notebook: [22-Operator-Language-Model.ipynb](../22-Operator-Language-Model.ipynb)

![Operator language model](../assets/operator-language-model.svg)

Notebook 20 trains a JEPA world model on grid frames. This notebook uses that idea for partial differential equations.

The paper [Operator Language Model](https://arxiv.org/abs/2612.22806) maps a written description, sparse measurements, or a few example solutions into one operator latent. A predictor advances the field. A classical solver then corrects the prediction with the identified equation. The paper model has about 0.8 billion parameters and covers 30 equation families. This notebook trains a small CPU version on three periodic equations.

## The three equations

Each field has 32 points on a circle. The equations are heat, advection, and advection-diffusion. A Fourier step advances the field, so the periodic boundary is exact.

The demo heat trajectory used diffusivity `0.08`. The first four values of frame 0 were `-0.767`, `-0.943`, `-1.339`, and `-1.787`. After one lag they were `-0.81`, `-1.009`, `-1.353`, and `-1.707`.

The CPU run built `90` training operators and `24` held-out operators. One training description was `heat spreads with diffusivity 0.089`.

## Operator model

The field encoder is a small transformer over 8 patches. The context encoder reads two example trajectories and returns the operator latent. The predictor advances the query patches. The decoder returns the next field. The model had `119428` parameters.

The JEPA loss and the decoder loss did not receive the family name or the coefficients. On the CPU run, the JEPA loss was `0.3122` at step 0 and `0.0102` at step 1200. The decoder loss was `1.1620` at step 0 and `0.0076` at step 1200.

## Held-out prediction

Each held-out query used two example trajectories and a new starting field. The median relative error was `0.0838`. Copying the starting field had median error `0.3612`.

## Family readout and correction

A linear readout was trained after the operator model was frozen. It read the family from the latent on `20 / 24` held-out operators. The corrector fitted the coefficients on one example trajectory and advanced the query with the Fourier solver. The median corrected error printed as `0.000000`.

## Written description

A character transformer mapped the written description to the operator latent. The text loss was `0.6112` at step 0 and `0.0084` at step 1599. The family readout named `21 / 24` held-out descriptions. The median text error was `0.0672`. One held-out description was `heat spreads with diffusivity 0.037`.

## Sparse measurements

The measurement cell kept `16` of the 32 points. A low-mode Fourier fit filled the missing points. The residual check named the equation on `24 / 24` held-out operators. The median corrected error printed as `0.000000`.

A learned map from the sparse points into the operator latent did not separate the families in a separate CPU check, so the notebook identifies the sparse equation with the residual check.

Paper: https://arxiv.org/abs/2612.22806

Next: [Lithuanian LLM pretraining](23-lithuanian-pretraining.md)
