# Roadmap

Code cleanup and follow-up experiments. Items marked *(needs Colab)* need a GPU run.

## Code structure
- [x] Move the fault model into `vit_lora_jax/faults.py`, with unit tests
- [x] Move K-means clustering and decoding into `vit_lora_jax/clustering.py`, with tests
- [x] Move the ViT model into `vit_lora_jax/model.py`, with tests
- [x] Move LoRA (`LoRALinear`, `attach_lora`, folding) into `vit_lora_jax/lora.py`, with tests
- [x] Move INT8 weight-only quantization into `vit_lora_jax/quant.py`, with tests and storage accounting
- [x] Add a CPU-only smoke test (tiny ViT, a few steps) for model + LoRA
- [x] Make the notebook import the model, clustering, faults, LoRA and INT8 code from the package, installed with `pip install --no-deps`, with static checks that it still runs top to bottom (`tests/test_notebook.py`)
- [x] Move the training loop, augmentation, evaluation and `run_recovery` into the package (`vit_lora_jax/train.py`) and use them in the notebook and the smoke test, with a test that `fit` and `run_recovery` reproduce the old inline loops bit for bit *(the notebook cells ran on CPU with stand-in data; a full Colab rerun is still waiting)*
- [x] Add `requirements.txt` and fill in the Flax version in the README

## Results and docs
- [x] Script that plots the fault sweep (accuracy vs. fault rate) from `results/fault_sweep.json`, with the noise-model prediction and LoRA recovery (`vit_lora_jax/plot.py`)
- [x] Script that rebuilds the README result tables from `results/*.json`, with a test that fails if they drift (`vit_lora_jax/report.py`)

## Experiments
- [x] Count FLOPs and bytes moved by unmerged adapters, with a T4 roofline bound (`vit_lora_jax/cost.py`)
- [x] Roofline for decoding INT8 and 4-bit kernels on the fly: rows each layer needs to be compute-bound, and whether 4-bit weights could be faster than INT8 (`vit_lora_jax/cost.py`)
- [ ] Profile unmerged-adapter overhead on the T4, and time rank 4 vs. rank 16, to test that estimate *(needs Colab)*
- [x] Pallas kernel that decodes packed 4-bit indices on chip inside the matmul, with the LoRA up-projection in its epilogue, checked in interpret mode and lowered to Triton for a T4 on CPU, with tiled traffic accounting (`vit_lora_jax/kernel.py`)
- [ ] Time `kernel.decode_matmul` on the T4 against decode-then-matmul and the FP32 layer, at batch 1 and 256 and 64×64 vs. 128×128 tiles *(needs Colab)*
- [x] Level-dependent fault channels: sampler, closed-form bias and noise, and how much the per-level profile matters at a fixed fault rate (`vit_lora_jax/levels.py`)
- [ ] Fill in the CTT level error rates from the lab's `level-dependent-faults` branch and rerun the fault sweep with `generate_channel_pattern` *(needs the lab branch's rates; the sweep needs Colab)*
- [ ] Repeat LoRA runs over several training seeds and fault patterns *(needs Colab)*
- [x] Closed-form weight perturbation from faults vs. clustering, checked against the fault sweep (`vit_lora_jax/perturb.py`)
- [ ] Run the per-layer perturbation table on the trained weights: `python -m vit_lora_jax.perturb vit_base.pkl encoding_k16.pkl` *(needs the Colab checkpoints on Drive)*
- [x] Fault-aware codebooks: best decode values and levels for a known fault rate (`vit_lora_jax/codebook.py`)
- [x] Bit flips in one-bit cells instead of level faults: binary, Gray and folded index mappings, which bit to protect, and a swap search for the best mapping (`vit_lora_jax/bitflips.py`)
- [ ] Sweep bit error rates on the trained ViT with each mapping, using `bitflips.flip_bits` on the saved encoding, with and without SECDED (72, 64) on the costliest plane (`ecc.data_rates`) *(needs Colab)*
- [x] ECC on bit planes: exact residual error rates of SEC and SECDED codes from a Walsh-Hadamard transform of the syndrome distribution, and how far protecting the costliest planes raises the tolerable bit error rate (`vit_lora_jax/ecc.py`)
- [ ] Rerun the fault sweep with `recenter_encoding` on the saved encoding and patterns, to see whether lower weight noise gives higher accuracy *(needs Colab)*
- [x] Compare trained LoRA with the best closed-form rank-r repair of the weights and of the layer outputs (`vit_lora_jax/repair.py`)
- [x] Word-line and bit-line failures: noise rank vs. address map, and how much a rank-r adapter can cancel (`vit_lora_jax/lines.py`)
- [x] Fisher-weighted fault damage: predicted KL per cell and per layer, checked against injected faults, and which cells to protect (`vit_lora_jax/sensitivity.py`)
- [ ] Run `fisher_diag` and the per-layer damage table on the trained CIFAR-10 ViT, and rerun the fault sweep with the top 1% of cells by `cell_scores` protected *(needs Colab)*
- [ ] Fail whole lines of the trained ViT with `lines.generate_line_pattern` and compare LoRA recovery with the same number of independent faults *(needs Colab)*
- [ ] Run `noise_left` on the CIFAR-10 adapters, and try `repair(..., moments)` on the faulty CIFAR-10 model, alone and as a LoRA starting point *(needs Colab)*
