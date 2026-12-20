# JEPA world model

Notebook: [20-JEPA-World-Model.ipynb](../20-JEPA-World-Model.ipynb)

![JEPA world model](../assets/jepa-world-model.svg)

A Joint Embedding Predictive Architecture predicts embeddings of hidden patches. It does not reconstruct pixels. This notebook trains that objective on 8 by 8 frames, then uses the frozen embeddings as a small world model.

## Grid frames

The block is a 2 by 2 square. The start `(2, 1)` draws `1` values on rows 2 and 3. Action `right` moves the block to `(2, 2)`.

The frame is split into 16 patches. The context encoder sees 12 patches. The predictor estimates the target embeddings of the other 4 patches. The target encoder is a momentum copy with rate `0.99`.

## JEPA loss

On the CPU run, the loss was `0.4417` at step 0, `0.0388` at step 350, and `0.0682` at step 700. The last training batch was higher than the step 350 batch. The held-out check is the comparison to keep.

On 80 held-out frames, the true-frame loss was `0.0621` and the wrong-frame loss was `0.0798`. Diversity across the 49 block positions was `0.372`. The encoder and predictor had `80112` parameters.

## World model

A linear probe reads the block position from the frozen target embeddings. The probe is a readout. It does not train the JEPA encoders. On the CPU run, the probe read `47 / 49` positions.

The action-conditioned model predicts the next latent. Its training loss was `0.1315` at step 1 and `0.0001` at step 1500. On 128 held-out transitions, the dynamics error was `0.0001` and the copy error was `0.1335`. The predicted next latent decoded to the true next position on `188 / 196` checks.

## Planning

Beam search keeps 6 latents and looks ahead up to 8 actions. The chosen actions are executed on the grid. On the CPU run, `5 / 6` trials reached the goal.

The plan from `(5, 0)` to `(5, 4)` chose `left` and then `down`. It ended at `(6, 0)` with latent distance `0.3283`.

Papers:

- I-JEPA: https://arxiv.org/abs/2301.08243
- V-JEPA: https://arxiv.org/abs/2404.08471
- V-JEPA 2: https://arxiv.org/abs/2506.09985

Next: [Math, language, and business heads](21-business-heads.md)
