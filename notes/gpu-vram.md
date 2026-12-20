# How much GPU VRAM do I really need?

The first estimate is:

```text
weight memory ≈ precision bytes × number of parameters
```

That product is the weights only. A running model also needs memory for the runtime, the key-value cache, and activations. Training needs still more.

## Precision bytes

| Precision | Bytes per parameter |
| --- | --- |
| float32 | 4 |
| float16 or bfloat16 | 2 |
| int8 | 1 |
| 4-bit | 0.5 |

4-bit storage is about half a byte per parameter. Quantization metadata, the compute dtype, and CUDA buffers add extra memory on top of that half-byte estimate.

## Models in this tutorial

Parameter counts come from the published safetensors files.

| Model | Parameters | float16 / bfloat16 weights | 4-bit weights, before overhead |
| --- | --- | --- | --- |
| Mistral 7B v0.3 and Mistral 7B Instruct v0.3 | 7,248,023,552 | 14.50 GB | 3.62 GB |
| OLMo 2 1B (`allenai/OLMo-2-0425-1B`) | 1,484,916,736 | 2.97 GB | not used here |
| DeepSeek-R1-Distill-Qwen-1.5B | 1,777,088,000 | 3.55 GB | not used here |
| GLM-Edge-1.5B-Chat | 1,472,055,296 | 2.94 GB | not used here |

Notebooks 01, 04, 10, 13, 15, 16, 17, and 18 stay on CPU and do not load Mistral or OLMo. Notebook 04 downloads `sentence-transformers/all-mpnet-base-v2`. Notebooks 16 and 17 train small transformers from scratch. Notebook 18 searches a grid and trains a Q table with the Python standard library. Notebook 19 loads the DeepSeek distill and the GLM chat checkpoint in float32 on CPU, one model at a time. Those float32 weights are about 7.11 GB and 5.89 GB. Notebook 20 trains a small JEPA and a latent world model on CPU and does not load a pretrained checkpoint. Notebook 21 trains a small router and three heads on CPU. It streams math and arXiv rows and downloads SEC company facts. Notebook 22 trains a small operator model on simulated fields on CPU and does not load a pretrained checkpoint. Notebook 23 pretrains a 361k-parameter Lithuanian decoder on CPU. The 2.7B model it sizes for the full corpus needs about 617 H100 hours and is not trained in the notebook.

Notebooks 02, 03, and 05 load Mistral in 4-bit. The 3.62 GB figure is only the packed weights. Plan on more than 4-bit weight memory: a 16 GB GPU is the practical target for those notebooks. A 8 GB GPU is often too tight once the runtime and generation cache are included.

Notebook 06 loads OLMo 2 1B in float16 on GPU, about 2.97 GB of weights, or in float32 on CPU, about 5.94 GB of system RAM. Notebook 07 fine-tunes that model with a LoRA adapter and keeps one OLMo copy in memory at a time.

Notebooks 09, 11, 12, and 14 load `Qwen/Qwen2.5-0.5B-Instruct` on CPU. Notebook 08 uses an OpenAI API key and does not load a local model.

## What to add after the weights

Inference memory is roughly:

```text
VRAM ≈ weight memory
     + key-value cache
     + activations
     + runtime overhead
```

The key-value cache grows with batch size and sequence length:

```text
KV cache ≈ 2 × layers × key-value heads × head dimension × sequence length × batch size × cache bytes
```

Mistral 7B uses 32 layers, 8 key-value heads, and a head dimension of 128. At float16, batch size 1:

| Sequence length | KV cache |
| --- | --- |
| 512 | 64 MiB |
| 4,096 | 512 MiB |
| 32,768 | 4 GiB |

Short tutorial prompts keep the cache small. A long context can add several gigabytes even when the weights are quantized.

OLMo 2 1B uses 16 layers, 16 key-value heads, and a head dimension of 128. Its float16 cache is also 64 MiB at sequence length 512 and batch size 1.

Activations depend on batch size, sequence length, and hidden size. Runtime overhead is the CUDA context and library workspace, often on the order of 1 GB, and it varies by GPU and framework version.

## Training needs more than inference

A full finetune keeps the weights, the gradients, and the optimizer state. Adam-style optimizers commonly store two extra float32 values per trained parameter. For 7.25 billion parameters, those optimizer states alone are about 58 GB, before gradients and activations.

QLoRA avoids most of that cost:

```text
QLoRA memory ≈ 4-bit base weights
             + LoRA adapter weights
             + gradients and optimizer state for the adapters only
             + activations
```

The base model stays frozen and quantized. Only the small adapter tensors are trained. Gradient checkpointing lowers activation memory and spends extra compute. This is why notebook 05 can align Mistral 7B on one GPU, while a full 7B finetune usually cannot.

## A practical check

1. Multiply parameters by precision bytes.
2. Add cache, activations, and about 1 GB of runtime overhead.
3. For training, add optimizer state for every parameter that requires gradients.
4. Leave headroom. A run that needs 14 GB on a 16 GB GPU can still fail when the sequence or batch grows.

These figures are calculated from parameter counts and tensor shapes. They are estimates, not measurements from a GPU run.
