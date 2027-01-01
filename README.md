# vit-lora-jax

**Fault-tolerant LoRA on a Vision Transformer, in JAX/Flax.**

Can small low-rank adapters recover the accuracy a Vision Transformer loses when its
weights are clustered into 4-bit codebooks and stored in faulty multi-level memory?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xoaryaa/vit-lora-jax/blob/main/vit_lora_jax.ipynb)

## Key results

<!-- report:key_results -->

| Model | CIFAR-10 test accuracy |
| --- | ---: |
| Clean FP32 ViT | 80.83% |
| K=16 clustered, no faults | 79.49% |
| Clustered + 50% adjacent-level faults (seed 132) | 73.86% |
| Same faulty model + rank-4 LoRA (3.7% of parameters) | **80.10%** |

<!-- /report:key_results -->

- **The ViT is very robust to adjacent-level faults.** At a 1% fault rate it loses 0.03 pp
  (within noise), while the lab's ResNet-18 loses 3.38 pp under the same fault model. Even
  with half of all stored cells faulted, it loses only 6.1 pp.
- **LoRA recovers about 95% of the fault damage at a 50% fault rate**, measured against a
  fault-free clustered + LoRA control (80.42%).
- **The controls separate the effects.** LoRA on the clean FP32 model gains nothing
  (−0.02 pp), so the gains are not just extra training. LoRA on the fault-free clustered
  model gains +0.93 pp, which is recovery of clustering error.
- **Keeping adapters separate trades latency for storage.** Unmerged adapters add 27%
  latency at batch 256 and 69% at batch 1 on a T4, even though they add less than 4% to
  the FLOPs. Folding them into the weights removes the overhead, and INT8 weight-only
  quantization of the folded model costs no accuracy. However, the folded INT8 weights take
  1.92 MB, against 1.26 MB for 4-bit clustered weights plus adapters, and folding requires
  rewriting the stored weights.

## Method

**Model.** ViT with 4×4 patches (64 tokens), width 192, 6 blocks, 3 heads, MLP width 384,
and global average pooling (1,806,154 parameters). q, k and v are separate Linear layers so
that each projection can be clustered and adapted on its own. Trained from scratch for
30 epochs with AdamW (peak learning rate 1e-3, weight decay 0.05, warmup + cosine decay),
batch size 256, and random flips plus reflect-padded random crops.

**Clustering.** Per-matrix scalar K-means with K=16 (k-means++, 3 initializations), applied to
all 38 Linear kernels: 1,780,608 weights, or 98.6% of parameters. Each codebook is sorted, so
physical level *i* is the *i*-th smallest centroid. The positional embedding, LayerNorms and
biases stay in FP32. This matches the lab repo's `cluster_tensor`.

**Faults.** The lab's uniform static adjacent-level model. Each stored 4-bit index is one cell.
Each cell is selected with probability *p* and moves ±1 level with equal probability, and
selected boundary cells move inward. A pattern is generated once from a seed and applied to
the clean encoding; it is not resampled during inference. The sweep uses the lab's rates
(0–10%) plus stress-test rates (20–50%), with 5 patterns per nonzero rate (46 patterns in total).
Patterns come from NumPy's generator, so they follow the same rules as the lab's PyTorch
patterns but are not identical bit for bit.

**LoRA.** Rank 4 and alpha 4 on all 38 Linear layers (66,280 adapter parameters). A is
initialized with Kaiming-uniform and B with zeros. Training uses AdamW (learning rate 1e-3,
weight decay 1e-4, cosine decay), global-norm gradient clipping at 1.0, 5 epochs, and batch
size 128. The base weights are frozen, and an assertion checks after training that they are
unchanged. The settings match the lab's ResNet-18 recovery run.

## Results

### Fault sweep (clustered model, no LoRA)

<!-- report:fault_sweep -->

| Fault rate *p* | Test accuracy (mean ± std, 5 patterns) | Drop from clustered |
| ---: | ---: | ---: |
| 0 | 79.49% | — |
| 0.1% | 79.55 ± 0.04% | +0.06 pp |
| 0.5% | 79.53 ± 0.07% | +0.04 pp |
| 1% | 79.46 ± 0.11% | −0.03 pp |
| 2% | 79.47 ± 0.05% | −0.02 pp |
| 5% | 79.03 ± 0.24% | −0.46 pp |
| 10% | 78.23 ± 0.48% | −1.26 pp |
| 20% | 77.42 ± 0.60% | −2.07 pp |
| 30% | 76.41 ± 0.68% | −3.08 pp |
| 50% | 73.41 ± 1.06% | −6.08 pp |

<!-- /report:fault_sweep -->

Rates above 10% are stress tests, not realistic operating points.

![Test accuracy against fault rate for every saved pattern, the noise-model prediction, and LoRA recovery](figures/fault_sweep.png)

The dots are single fault patterns, the dashed line is the noise-model prediction explained
below, and the orange arrows are the LoRA runs, each starting from the pattern it was trained
on. `python -m vit_lora_jax.plot` redraws the figure from `results/`; it checks that every LoRA
run starts at the sweep's accuracy for its seed, so the two result files cannot silently disagree.

### Why low fault rates cost almost nothing

A fault moves a weight to the neighbouring centroid, one gap *g* away, so it adds *g*² of
squared error. Clustering already added about *g*²/12 to every weight, the variance of
rounding within a cell of width *g*. Faults therefore match the noise of clustering at about
*p* = 1/12, or 8.3%, whatever the scale of the weights and almost whatever their distribution.
The two noise energies simply add, because K-means puts each centroid at the mean of its cell.

`python -m vit_lora_jax.perturb` computes this without sampling. For synthetic matrices clustered
with K=16, as a fraction of ‖W‖²:

| Weight distribution | Clustering | Faults, *p* = 1% | Faults, *p* = 10% | Break-even *p* |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 0.40% | 0.05% | 0.48% | 8.3% |
| Normal | 0.96% | 0.11% | 1.08% | 8.9% |
| Laplace | 1.62% | 0.19% | 1.91% | 8.5% |
| Student t, 4 dof | 2.59% | 0.44% | 4.39% | 5.9% |

So at *p* = 1% the faults add only about 12% to noise the clustered model already tolerates. If
the accuracy drop were proportional to this noise, the 1.34 pp cost of clustering would predict
the whole sweep as 1.34 × (1 + 12*p*), without using any faulted measurement:

<!-- report:noise_prediction -->

| Fault rate *p* | Noise vs. clustering alone | Predicted drop from FP32 | Measured |
| ---: | ---: | ---: | ---: |
| 1% | 1.12× | 1.50 pp | 1.37 pp |
| 5% | 1.60× | 2.14 pp | 1.80 pp |
| 10% | 2.20× | 2.95 pp | 2.60 pp |
| 20% | 3.40× | 4.56 pp | 3.41 pp |
| 50% | 7.00× | 9.38 pp | 7.42 pp |

<!-- /report:noise_prediction -->

The prediction is always a little high, but within a factor of 1.4 across the sweep. It rests on
one calibration point, so this is a consistency check, not a fitted law. It also narrows the
ResNet-18 question: because the ratio does not depend on weight scale, a network clustered the
same way sees a similar relative increase in noise at 1%. Its larger drop would then have to come
from greater sensitivity to that noise, or from layers with heavy-tailed weights, where the outer
centroids are far apart and each fault there costs much more.

### Can the codebook absorb the faults?

K-means picks the best value for each level if every cell reads back as written. If the fault
rate is known, but not which cells are faulty, the best value to decode for level *j* is the
average weight among all cells that *read* as *j*, including those that were written as *j*−1 or
*j*+1. `vit_lora_jax/codebook.py` computes this in closed form, with no sampling:

- **Recentered** replaces only the 16 codebook values, so it works on cells already written.
- **Fault-aware** also picks each weight's level to minimize its expected error after faults.
  This is channel-optimized scalar quantization (Farvardin and Vaishampayan, 1987).

Neither adds storage or inference time. `python -m vit_lora_jax.codebook` gives the change in
total weight noise against the K-means codebook, as the mean and range over 5 synthetic
matrices per row:

| Weight distribution | Fault rate *p* | Recentered | Fault-aware |
| --- | ---: | ---: | ---: |
| Normal | 1% | −0.1% | −0.5% (−0.1 to −1.2) |
| Normal | 10% | −1.1% (−0.9 to −1.1) | −3.3% (−2.6 to −4.3) |
| Normal | 50% | −7.1% (−6.8 to −7.3) | −17.1% (−16.0 to −18.2) |
| Student t, 4 dof | 1% | −0.3% (−0.1 to −0.6) | −1.7% (−0.4 to −5.3) |
| Student t, 4 dof | 10% | −7.8% (−3.0 to −13.7) | −14.7% (−6.9 to −22.2) |
| Student t, 4 dof | 50% | −27.5% (−17.2 to −39.6) | −39.1% (−27.2 to −50.7) |

- **At realistic fault rates it is not worth doing for well-behaved weights.** With normal
  weights at 1%, the fault-aware gain is no larger than the gain from running K-means for longer.
- **It helps when the weights have heavy tails**, because the outer levels hold few cells. In one
  Student t matrix at *p* = 10%, only 3 cells are written to the top level but 5.2 are expected
  to read as it, so about half of those reads are faults from the level below. The best value to
  decode drops from 25.2 to 18.0.
- **It is a bet on the fault rate.** For normal weights, a codebook recentered for 50% faults
  lowers the noise by 7% at 50% but raises it by 33% at 1%.

This is noise in the weights, not accuracy. Accuracy on the trained ViT has not been measured.

### Which levels fail matters more than how many

The fault model above gives every level the same fault rate. In a real multi-level memory the
rate can depend on the level, and drift can push cells one way. `vit_lora_jax/levels.py` takes
any per-level channel (the probability that a cell written at level *i* reads as level *j*),
draws fault patterns from it in the same format, and splits the noise in closed form. With a
K-means codebook, clustering and fault noise still add for any such channel.

A fault costs the squared gap to the level it lands on, and K-means spaces the outer levels
widely because few weights live there. So under uniform faults, as computed by
`python -m vit_lora_jax.levels` (mean over 5 synthetic 192×384 matrices, K=16):

| Weight distribution | Outermost levels | Share of cells | Share of fault noise |
| --- | ---: | ---: | ---: |
| Normal | 1 at each end | 1.62% | 6.9% |
| Normal | 2 at each end | 6.57% | 22.2% |
| Student t, 4 dof | 1 at each end | 0.08% | 3.6% |
| Student t, 4 dof | 2 at each end | 0.64% | 26.8% |
| Student t, 4 dof | 3 at each end | 2.82% | 42.0% |

Keeping the outer levels in reliable storage is therefore cheap protection: for heavy-tailed
weights, 0.64% of the cells carry over a quarter of the fault noise. The same effect works the
other way when the device is the problem. At the same mean fault rate of 1% of cells:

| Fault profile | Normal | Student t, 4 dof |
| --- | ---: | ---: |
| Uniform (the model above) | 1.00× | 1.00× |
| Outer 4 levels fault 10× as often | 1.89× | 3.23× (2.79–4.14) |
| Inner 12 levels fault 10× as often | 0.85× | 0.76× |
| Downward drift | 0.97× | 0.99× (0.78–1.13) |
| Drift toward the middle level | 0.89× | 0.66× |

So a fault model calibrated only by its average rate can be off by a factor of three in the
noise it predicts. Drift, perhaps surprisingly, behaves like random faults: when every faulty cell
moves the same way with rate *r*, the predictable bias is exactly a fraction *r* of the fault
noise, so at 1% almost all of it is still random, and a recentered codebook takes back only
0.2–0.6% of it on average. Only the outer-levels profile gives recentering anything to work with (−8.6% for
Student t weights). These are synthetic weights; the level error rates of the lab's CTT device
model still have to be plugged in.

### What if the indices are stored as bits?

Everything above assumes one multi-level cell per weight, where a fault moves one level. If the
same 4-bit index sits in four ordinary one-bit cells (SRAM, DRAM, SLC flash), each bit flips on
its own, and a flip of the top bit moves the index by up to 8 levels. How far depends on which bit
pattern stores which level. `vit_lora_jax/bitflips.py` builds the 16×16 channel for any such
mapping, so the closed-form noise of `levels.py` applies unchanged, and compares three:
natural **binary**, **Gray** (neighbouring levels differ in one bit, the usual choice for MLC),
and **folded** sign-magnitude (the top bit picks the half of the sorted codebook, the low bits count
outward from the middle). `python -m vit_lora_jax.bitflips` gives, for 5 synthetic 192×384
matrices per row with K=16, the error rate at which faults add as much noise as clustering:

| Weight distribution | Level faults, per cell | Bit flips, binary | Gray | Folded |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 8.33% | 0.097% | 0.075% | 0.079% |
| Normal | 8.91% | 0.114% | 0.133% | 0.149% |
| Laplace | 8.71% | 0.082% | 0.111% | 0.164% |
| Student t, 4 dof | 7.11% | 0.032% | 0.045% | 0.096% |

So the same clustered weights need 50–220× lower raw error rates in bit cells than in
multi-level cells, depending on the mapping, even though one weight now spans four cells and so reads wrong about 4× as
often; most of the gap is the size of each error. For equal gaps *g*, a flip of bit *b* always costs
4^*b* *g*², so the four bits together cost 85*g*² against *g*² for a level fault.

Which mapping is best depends on the weights. Noise against binary, and the share carried by the
top bit, as the mean over the 5 matrices (with the range where it is wide):

| Weight distribution | Gray | Folded | Best found by swap search | Top bit's share: binary / Gray / folded |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 1.29× | 1.22× | 1.00× | 76% / 76% / 80% |
| Normal | 0.86× | 0.77× | 0.77× | 71% / 56% / 62% |
| Laplace | 0.74× | 0.50× | 0.48× | 72% / 29% / 43% |
| Student t, 4 dof | 0.72× | 0.32× (0.26–0.41) | 0.26× (0.18–0.38) | 74% / 9% / 19% |

- **For uniform levels, natural binary is optimal** among all 16! mappings (Crimmins et al.,
  1969; the tests check all 8! mappings of a 3-bit codebook), and no pairwise swap improves on it.
- **K-means codebooks of bell-shaped weights break that.** The middle levels are close together and
  hold most weights, so a code whose top bit mirrors level *i* to 15−*i* turns a small weight into a
  small weight of opposite sign. Folded cuts the noise by 23% for normal weights and 68% for
  Student t weights, at no cost in storage, and is close to the best mapping the search finds.
- **"Protect the MSB" is a rule about binary, not about bits.** Under binary the top bit carries
  71–76% of the noise for every distribution. Under Gray or folded with Student t weights it carries 9–19%,
  and the bit below it carries most. Unequal error protection, such as ECC or more reliable cells
  for some bits, has to be aimed using the mapping that is actually stored.

Gray is still right for multi-level cells, where a level fault is then a single bit error; it is a
poor choice once the bits fail independently. This is weight noise on synthetic matrices, like the
sections above.

### Does ECC fix the bit flips?

The standard fix for bit cells is a single-error-correcting code per word, such as the (72, 64)
SECDED code of ECC memory. `vit_lora_jax/ecc.py` computes what such a code leaves behind without
sampling: a linear decoder sees only the syndrome of the error pattern, never the data, and the
syndrome's distribution is an XOR-convolution of one two-point distribution per stored bit, which a
Walsh-Hadamard transform turns into a product. That gives each bit's exact error rate after
decoding, including miscorrections. `python -m vit_lora_jax.ecc` gives the mean over data bits:

| Code | Check bits per data bit | Raw rate 0.01% | 0.1% | 1% | Worse than no code above |
| --- | ---: | ---: | ---: | ---: | ---: |
| SEC (71, 64) | 10.9% | 9.1e-7 | 8.8e-5 | 6.4e-3 | 2.49% |
| SECDED (39, 32) | 21.9% | 3.8e-7 | 3.7e-5 | 3.3e-3 | 6.92% |
| SECDED (72, 64) | 12.5% | 7.1e-7 | 6.9e-5 | 5.3e-3 | 3.80% |
| SECDED (137, 128) | 7.0% | 1.4e-6 | 1.3e-4 | 8.0e-3 | 1.97% |

A SECDED code detects a double error and leaves it in place, so a data bit stays wrong when it
and any one of the other *n* − 1 bits flip: about (*n* − 1)*p*². At 0.01% the (72, 64) code cuts
the error rate 141×; at 1% only 1.9×. Halving the overhead with 128-bit words doubles what is
left, and dropping the detection bit (SEC) leaves 29% more, because some double errors are then
"corrected" into triple errors.

Each code is applied per bit plane, so one word holds the same bit of 64 weights, a weight's four
bits fail independently, and the planes that `bitflips.bit_energy` ranks costliest can be protected
first. The raw bit error rate at which faults add as much noise as clustering, for the same
synthetic matrices as above (mean of 5):

| SECDED (72, 64) on | Bits per weight | Normal, binary | Normal, folded | Student t, binary | Student t, folded |
| --- | ---: | ---: | ---: | ---: | ---: |
| No plane | 4.000 | 0.114% | 0.149% | 0.032% | 0.096% |
| Costliest plane | 4.125 | 0.273% | 0.298% | 0.101% | 0.233% |
| 2 costliest planes | 4.250 | 0.385% | 0.439% | 0.193% | 0.322% |
| All 4 planes | 4.500 | 0.427% | 0.491% | 0.214% | 0.385% |

- **ECC on every bit raises the tolerable rate only 3–7×**, even though it cuts errors 141× at
  0.01%. The break-even moves to where (*n* − 1)*p*² equals the old break-even rate: for normal
  weights under binary, to about √(0.114% / 71) = 0.40% (0.427% exactly), and at that rate a
  72-bit word often holds two errors.
- **The costliest plane gets most of it**: 2.0–3.2× from one plane, at a quarter of the storage
  of protecting all four. Which plane that is depends on the mapping, as in the previous section.
- **The mapping is worth an ECC plane.** For Student t weights, folded with no ECC (0.096%) does
  as well as binary with its top plane protected (0.101%), at no storage cost.

For scale, the rank-4 LoRA adapters take 0.60 bits per clustered weight in FP16, more than SECDED
on all four planes. They are not alternatives: a code is fixed in hardware and stops helping past
a few percent, while the adapters are trained after the faults are known and recovered accuracy
above at a 50% level-fault rate. Whether they recover bit-flip damage too is not tested yet. As
above, this is weight noise on synthetic matrices.

### LoRA recovery

<!-- report:lora_recovery -->

| Run | Before | After LoRA | Change |
| --- | ---: | ---: | ---: |
| Clean FP32 (control 2) | 80.83% | 80.81% | −0.02 pp |
| Clustered, *p* = 0 (control 1) | 79.49% | 80.42% | +0.93 pp |
| Clustered, *p* = 10%, seed 102 | 78.45% | 80.36% | +1.91 pp |
| Clustered, *p* = 50%, seed 132 | 73.86% | 80.10% | +6.24 pp |

<!-- /report:lora_recovery -->

Each faulty run uses the first saved pattern at its rate, as the lab repo does, not the
worst pattern. Raw numbers are in [`results/`](results/).

### Does LoRA repair the weights?

It cannot, at least not by much. Fault noise is close to random, so it has full rank, and by
Eckart-Young the best rank-*r* adapter removes only its *r* largest singular values. For random
noise that is about *r*(√m + √n)²/(mn) of the energy, or 8% for a 192×192 layer at rank 4.
Removing half would take rank 35. So what do the adapters do instead?

`python -m vit_lora_jax.repair` compares trained LoRA with two adapters of the same rank that are
optimal in closed form: the one that brings the stored weights nearest to the FP32 weights, and
the one that brings each layer's outputs nearest, given the inputs that layer sees. It runs on
CPU with a two-block ViT that has this model's layer sizes, trained on 8×8 scikit-learn digits
(clean accuracy 94.0%). The codebooks have only K=4 levels, because at K=16 the faults cost this
small task less than 1 pp. Rank 4, *p* = 50%, mean and range over 3 trained models with 2 fault
patterns each:

| Adapter | Test accuracy | Weight noise left | Layer output error left |
| --- | ---: | ---: | ---: |
| None | 21.6% (14.3–27.8) | 100% | 100% |
| Nearest weights | 25.5% (14.7–32.6) | 90.7% | 82.8% |
| Nearest outputs | 70.4% (58.6–77.1) | 93.7% | 34.2% |
| Trained LoRA | **92.6%** (90.7–94.2) | 100.3% | 95.8% |

- **Repairing the weights helps little.** Even the optimal repair leaves 91% of the noise.
- **Repairing the outputs helps a lot, at the same rank.** Each layer's inputs mostly lie in a few
  directions (the top 4 hold 38–100% of their energy), so fixing the noise only along those removes
  two thirds of the output error. This uses unlabelled data and no gradients, but it needs the
  original weights and a readback of the faulty cells, which LoRA training does not.
- **Trained LoRA does neither, and does best.** The weights stay as far from the originals as
  before, and the outputs of the individual layers almost as far. It lowers the loss of the whole network
  with an adapter that has 0.7% of the noise's energy. That is compensation, not repair. It is not
  just extra training either: the same LoRA run on the clean models gains only 0.6 pp.

The accuracies depend on the trained model, and shift by a few points between JAX versions (these
are from JAX 0.12.1 on CPU). The order of the four rows and the noise fractions do not.
This shows a mechanism on a toy task. The same measurement on the CIFAR-10 adapters has not been
made yet.

### When can a low-rank adapter repair the weights?

When the faults sit in a few rows or columns. The fault model above picks cells independently,
which is why its noise has full rank. A memory array can also lose a whole line at once: a
broken word line (or its driver) corrupts every cell it selects. If that line holds one kernel
row *i*, the noise is *e_i uᵀ*, which has rank 1. So *n* failed lines give noise of rank at most
*n*, however many cells they hold, and a rank-*n* adapter can cancel it exactly. In general the
rank is at most the number of kernel rows, or columns, that the faulty cells touch.

`python -m vit_lora_jax.lines` (2 seconds on CPU) fails 4 lines of a K=16 clustered 192×192
kernel with normal weights, under different address maps, and compares the same number of
independent faults. Share of the fault noise that the best rank-*r* adapter removes:

| Faults | Cells | Noise rank | Rank 4 | Rank 16 | Rank for 90% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Independent cells | 748 | 187 | 9.5% | 31.1% | 91 |
| 4 word lines, row-major | 768 | 4 | 100.0% | 100.0% | 4 |
| 4 word lines stuck at one level, row-major | 724 | 4 | 100.0% | 100.0% | 3 |
| 4 lines of 128 cells, row-major | 512 | 6 | 80.5% | 100.0% | 5 |
| 4 bit lines, column-major | 768 | 4 | 100.0% | 100.0% | 4 |
| 4 word lines, scrambled address map | 768 | 188 | 10.2% | 33.2% | 88 |

- **Rank tracks the layout, not the fault count.** About 750 faulty cells are either rank 4 and
  fully repairable at rank 4, or rank 188 and 90% repairable only from rank 88, depending on
  where they are.
- **Lines that do not match the row length cost more rank.** A 128-cell line in a 192-cell row
  can cover the end of one row and the start of the next, so 4 such lines touch 6 rows.
- **Interleaving and low-rank repair want opposite layouts.** Scrambling, or interleaving,
  spreads a line's errors over many ECC words so that each word sees at most one, and the same
  spread turns the failure back into full-rank noise. For an aligned line, the optimal rank-1
  adapter is nonzero only in the failed row, so it works like a spare row.

The 192×384 kernel gives the same pattern (rank 4 removes 100% of every aligned case and 6.8%
of the scrambled one). This measures capacity: whether some rank-4 adapter can cancel the noise.
Whether training finds that adapter is a different question, and the previous section shows that
trained LoRA compensates rather than repairs under independent faults.

### Which faults hurt the predictions?

All of the noise figures above count every weight alike. The network does not: to second order,
the KL divergence from the clustered model's predictions to the faulty model's is ½ *d*ᵀ*F d*,
where *F* is the Fisher information of the predictions. It needs no labels, only inputs, and
has no first-order term. Because cells fail independently, its expectation keeps only the
diagonal: ½ *p* Σ*ᵢ* *Fᵢᵢ sᵢ*, where *sᵢ* is the squared jump of cell *i* if it is faulted,
which depends only on its level. So the expected damage of every cell is known before any fault
is drawn, at the cost of one backward pass per class per input.

`python -m vit_lora_jax.sensitivity` (8 minutes on 2 CPU cores) checks this on the two-block
digits ViT of the previous sections, now with K=16 codebooks. The Fisher comes from 250
held-out images and the KL is measured on 247 others, as the mean over 3 trained models and
5 fault patterns. With every layer faulted, the measured KL is 1.19×, 1.36× and 1.14× the
prediction at *p* = 1%, 10% and 50%, and 1.02×, 1.16× and 0.97× if the Fisher is taken from the
evaluation images themselves, so most of the gap is the change of images, not the
approximation. Faulting one type of layer at a time at *p* = 10%:

| Layers | Cells | Fault noise | Predicted KL | Measured KL (nats) | Damage per unit noise, vs. fc1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Patch embedding | 0.39% | 5.6% | 60.2% | 7.26e-3 | 78× |
| q | 12.41% | 12.7% | 4.2% | 5.30e-4 | 2× |
| k | 12.41% | 12.8% | 7.6% | 9.63e-4 | 4× |
| v | 12.41% | 13.9% | 14.5% | 1.66e-3 | 8× |
| Attention output | 12.41% | 12.7% | 5.6% | 8.23e-4 | 3× |
| MLP fc1 | 24.82% | 27.2% | 3.8% | 5.23e-4 | 1× |
| MLP fc2 | 24.82% | 14.7% | 2.8% | 4.13e-4 | 1× |
| Classifier head | 0.32% | 0.5% | 1.3% | 1.67e-4 | 19× |

- **Noise energy is a poor guide to damage.** The patch embedding holds 0.39% of the cells and
  5.6% of the fault noise, but 60% of the predicted change in predictions, and the measured KL
  agrees. The MLPs hold half the cells and 42% of the noise, and cause 7% of the damage.
- **v is about 3× as sensitive as q per unit noise.** One plausible reason is that v reaches the
  output linearly, while q and k act through a softmax that partly absorbs small changes in the
  scores. This is a hypothesis; the table only shows the effect.
- **Damage nearly adds across layers.** The KLs of the eight one-type runs sum to 1.23e-2, and
  faulting all of them together gives 1.45e-2.

That makes the Fisher a recipe for the cheap protection `levels.py` suggested: keep the cells
with the highest *Fᵢᵢ sᵢ* in reliable storage. At *p* = 10%, with "KL left" relative to no
protection:

| Cells protected, chosen by | Share of cells | KL left | Top-1 labels changed | Chosen cells in the patch embedding |
| --- | ---: | ---: | ---: | ---: |
| Nothing | 0% | 100% | 1.51% | — |
| The whole patch embedding | 0.39% | 36% | 0.73% | 100% |
| Fault energy *sᵢ* | 0.39% | 41% | 0.86% | 87% |
| Fisher × fault energy | 0.39% | 34% | 0.81% | 96% |
| Fault energy *sᵢ* | 1% | 35% | 0.78% | 39% |
| Fisher × fault energy | 1% | 30% | 0.67% | 39% |
| Fault energy *sᵢ* | 5% | 32% | 0.78% | 8% |
| Fisher × fault energy | 5% | 20% | 0.65% | 8% |

- **Protecting 0.4% of the cells removes about two thirds of the damage.**
- **The data-free ranking does well at first, partly by luck.** Fault energy is absolute, and the
  patch embedding has larger weights, so larger gaps between its levels, than the other layers.
  Its first 0.39% is 87% patch embedding for that reason, not because it knows the layer is sensitive.
  Past that it spends cells on the MLPs: going from 1% to 5% protected only takes the KL from
  35% to 32%, while the Fisher ranking goes from 30% to 20%.
- The label column moves in steps of 0.4% (one of 247 images), so it is a coarse check.

The Fisher on the training images is only 1.3% of the held-out one (0.9–1.5% across the three
models): the model is almost certain on images it has memorised, so they say almost nothing about
how faults change its predictions. Calibrate on held-out inputs. This is a two-block model on
digits; the same table on the CIFAR-10 ViT has not been computed.

### Deployment: folding, INT8 and latency

The adapters trained at *p* = 50% (seed 132) were folded into the base weights
(W' = W + (α/r)·AB). The folded weights were then quantized with symmetric weight-only
INT8 post-training quantization, using one scale per output channel or one scale per tensor.

| Model | Test accuracy |
| --- | ---: |
| LoRA, unmerged | 80.10% |
| LoRA, folded (FP32) | 80.10% |
| Folded, INT8 per-channel | 80.13% |
| Folded, INT8 per-tensor | 80.08% |

Folding is exact. INT8 makes no measurable difference for this model, and the
per-channel and per-tensor results are within noise of each other.

Latency was measured on a Colab T4 with FP32 compute and `jax.jit`. Each figure is the median
of 5 rounds, in randomized model order, of the median of 100 timed calls; the range across
rounds is in brackets.

| Model | Batch 1 | Batch 256 |
| --- | ---: | ---: |
| Base FP32 | 1.013 ms [1.003–1.217] | 35.75 ms [33.55–37.36] |
| LoRA, unmerged | 1.714 ms [1.701–2.682] (+69%) | 45.29 ms [43.25–48.78] (+27%) |
| LoRA, folded | 1.006 ms [0.998–1.240] | 35.00 ms [33.66–37.31] |

The adapters add less than 4% to the FLOPs but 27–69% to the latency.
`python -m vit_lora_jax.cost` counts FLOPs and bytes moved for every matmul and applies a
roofline bound with the T4's datasheet peaks (8.1 TFLOP/s, 320 GB/s, so an operation needs
about 25 FLOP/byte to be compute-bound). For one 192×192 layer at batch 256:

| Matmul | MFLOP | MB moved | FLOP/byte | Limited by |
| --- | ---: | ---: | ---: | --- |
| Base, x·W | 1208.0 | 25.3 | 47.7 | compute |
| Adapter, x·A | 25.2 | 12.8 | 2.0 | memory |
| Adapter, z·B | 25.2 | 12.8 | 2.0 | memory |

Each half of the adapter does 2% of the base layer's arithmetic but moves half as many bytes,
because it still has to read or write a full-width activation. Over the whole model at
batch 256, the adapters add 3.6% to the FLOPs and 107% to the matmul traffic (177% if XLA does
not fuse the sum into the base layer). The two batch sizes then look like different problems:

- **Batch 256: memory traffic is large enough to matter.** Moving the extra 1.6–2.7 GB takes
  at least 5.1–8.5 ms at peak bandwidth, which is 54–89% of the measured gap.
- **Batch 1: memory traffic is far too small.** At peak bandwidth, the extra 7–11 MB accounts
  for only 3–5% of the gap. That points to fixed per-operation cost, such as launching up to
  76 extra matmuls.

The same count predicts that rank is nearly free at batch 256: going from rank 4 to rank 16
raises the adapter FLOPs from 3.6% to 13.8% but the traffic by only 4%. These are lower bounds
from datasheet peaks, not a profile. The base model itself runs 4.1× slower than its own bound
at batch 256, so the percentages show what is plausible, not a breakdown of where time goes.

**Would 4-bit weights be faster?** The latency rows decode the clustered weights to FP32 before
each matmul. A kernel could instead read the 4-bit indices and look them up on the fly, as
weight-only quantized LLM kernels do. That changes only the weight term of a Linear's traffic:
on *n* rows its intensity is `2 n d_in d_out / (4 n (d_in + d_out) + W)`, where *W* is the bytes
of the stored kernel, so it becomes compute-bound once enough rows share each weight read.
`python -m vit_lora_jax.cost` gives the rows needed on the T4, where one image is 64 rows:

| Linear | FP32 | INT8 | 4-bit |
| --- | ---: | ---: | ---: |
| Patch embedding, 48×192 | never | never | never |
| q, k, v, attention output, 192×192 | 108 | 28 | 14 |
| MLP fc1, 192×384 | 84 | 22 | 11 |
| LLM-sized, 4096×4096 | 52 | 13 | 7 |

- **An image is not an LLM decode step.** Decoding one token runs each layer on 1 row, far below
  every threshold, so it is bound by weight bandwidth and 4-bit weights cut its bound 8× (from
  209.8 to 26.3 µs for one 4096×4096 layer). One image here is already 64 rows, past the INT8 and
  4-bit thresholds of every large layer.
- **So 4-bit buys nothing over INT8 in speed.** At batch 1 the base model's bound falls 18% from
  FP32 to INT8 and only 0.06% more to 4-bit. At batch 256 the weights are 0.5% of the traffic and
  no format moves the bound. The case for 4-bit is storage, and the measured batch-1 latency is
  25× its bound anyway, so even the 18% would be hidden by per-operation cost.
- **Some layers are memory-bound at any batch.** The patch embedding can never exceed
  48·192 / (2·240) = 19.2 FLOP/byte, below the T4's 25.3, because its activations alone cost too
  many bytes per FLOP. No weight format fixes that.
- **Small layers need more rows than large ones** (108 against 52 in FP32), because activation
  traffic grows with `d_in + d_out` and FLOPs with `d_in d_out`.

**What would that kernel look like?** `vit_lora_jax/kernel.py` is one, in Pallas: it reads the
indices packed two per byte, decodes a tile at a time on chip, and adds the LoRA up-projection to
the output tile before writing it, so the unmerged adapter's sum costs no extra pass. Byte *i*
pairs row *i* with row *i* + *K*/2, so the two nibbles of a tile multiply the two halves of *x*
and nothing has to be interleaved. `python -m vit_lora_jax.kernel` runs it on CPU in interpret
mode against decode-then-matmul (largest error 3.8e-6 over the five Linear shapes), and lowers
each shape to a Triton kernel for a T4 without a GPU, which checks that Triton can express every
operation in it. Writing it shows three costs that the roofline above leaves out:

- **The patch embedding does not fit.** Triton needs power-of-two tiles and dot dimensions of at
  least 16, so the 48 input features have to be zero-padded to 64 (a third more FLOPs there).
- **The lookup is not free in FP32.** A gather from registers does not lower in Triton, so each
  weight is decoded by 15 selects, shared by the tile's rows: 15 / `block_m` selects per
  multiply-add, 23% at 64 rows and 12% at 128. On a T4 both run on the same CUDA cores, so a
  compute-bound layer pays part of that. It is also why fast int4 kernels decode with bit tricks
  instead of a table.
- **Tiling can cost more traffic than 4-bit saves.** Each row block reads all the weights and
  each column block reads its rows of *x* again. Counting that with no cache reuse
  (`kernel.tile_bytes`), in MB per layer:

| Batch | Linear | FP32, each operand once | 4-bit, once | 4-bit, 64×64 tiles | 4-bit, 128×128 tiles |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | q, k, v, attention output | 0.246 | 0.117 | 0.215 | 0.166 |
| 1 | MLP fc1 | 0.442 | 0.184 | 0.430 | 0.283 |
| 256 | q, k, v, attention output | 25.3 | 25.2 | 55.1 | 40.1 |
| 256 | MLP fc1 | 38.0 | 37.8 | 110.1 | 67.6 |

  At batch 1 the 64×64 tiling keeps 24% of the 4-bit saving for q, k, v and o, and 5% for fc1.
  At batch 256 the re-reads of *x* would move 1.6–2.9× the bytes of reading FP32 weights once. Whether they hit in
  the T4's L2 cache instead depends on the order the tiles run in, which only a timing on the GPU
  can show. The kernel has not been run on a GPU yet.

| Deployment option | Weight storage | Latency (batch 256) | Accuracy at 50% faults |
| --- | ---: | ---: | ---: |
| FP32 dense (no faults) | 7.22 MB | 35.75 ms | 80.83% (clean) |
| 4-bit clustered + unmerged LoRA | **1.26 MB** | 45.29 ms | 80.10% |
| Folded + INT8 weights | 1.92 MB | 35.00 ms | 80.13% |

Storage is the logical size: 4-bit indices, FP32 codebooks, INT8 values with FP32 scales,
FP32 adapters, and the parameters that stay in FP32. It does not include file overhead.
`vit_lora_jax.quant.storage_breakdown` computes these sizes from the parameter shapes, and a
test checks them against this table. The per-channel INT8 scales take 33 KB (8,266 scales);
one scale per tensor would bring the INT8 row down to 1.88 MB.
Latency is FP32 compute in every row: the clustered weights are decoded to FP32, and INT8
is fake-quantized, so the INT8 row shows accuracy, not INT8 speed. Folding only applies when
the stored weights can be rewritten. In the faulty-memory setting the lab repo targets,
the adapters stay in a separate, reliable branch.

## Caveats

- Each LoRA condition uses one fault pattern and one training seed. Differences smaller than
  about 0.3 pp are within noise.
- Test accuracy is used to monitor training but not to tune hyperparameters or choose
  epochs. There is no separate validation split.
- The uniform fault model is a simplification, not a calibrated memory-device model.
- The noise, codebook, level-profile and bit-flip analyses use synthetic weight distributions and have not been run on the
  trained layers yet. The noise analysis explains the size of the faults, not why the ViT
  tolerates that much noise; LayerNorm before each sublayer is a hypothesis, not a finding.
- The line-failure analysis assumes whole lines fail, and uses synthetic weights. There are no
  measured line-failure rates or address maps for the lab's memory in this repo.
- The sensitivity analysis uses the same toy task with K=16 and has not been run on the CIFAR-10
  ViT, whose six blocks and harder inputs may spread the damage differently across layers.
- The repair comparison uses a toy task (497 test images, K=4), and digits have
  simpler inputs than CIFAR-10, which favours the nearest-outputs adapter. Its accuracies do not
  carry over to the CIFAR-10 model.

## Reproduce

Open the notebook in Colab with a T4 GPU runtime and run it from top to bottom. CIFAR-10 is
loaded from Hugging Face (`uoft-cs/cifar10`). Checkpoints are written to Google Drive and are
not committed.

The notebook keeps only the data loading, the experiment cells and benchmarks. It installs this
package from GitHub (`pip install --no-deps`, so Colab's CUDA JAX is left alone) and imports the
model, clustering, fault model, LoRA, INT8 and training code from it, so it runs the same code the
tests check. The saved outputs are from the run before that move. The move was checked once on CPU
against the old inline definitions, which gave identical logits, encodings, fault patterns,
folded weights and INT8 weights; `tests/test_train.py` keeps a copy of the old training and LoRA
loops and checks that the package's versions give bit-identical weights. Locally,
`pip install -e .` installs the package.

Environment: Google Colab, Python 3.13, NVIDIA T4, JAX 0.11.1, Flax 0.12.12,
Optax 0.2.8.

## Tests

The fault model (`vit_lora_jax/faults.py`), the K-means clustering and decoding
(`vit_lora_jax/clustering.py`), the ViT (`vit_lora_jax/model.py`), the LoRA adapters
and folding (`vit_lora_jax/lora.py`), the INT8 quantization and storage accounting
(`vit_lora_jax/quant.py`) and the training loop, augmentation, evaluation and LoRA recovery
(`vit_lora_jax/train.py`) are also in the package, and the tests run on CPU without a GPU:

```bash
pip install -r requirements.txt
python -m pytest
```

The fault, clustering and quantization tests need only NumPy and scikit-learn. The model and LoRA tests
are skipped if Flax is not installed. The LoRA tests check that fresh adapters leave the
output unchanged, that folding matches the unmerged model, that only B receives a gradient
at initialization, and that an optimizer step leaves the base weights untouched. The
quantization tests check that the INT8 rounding error is at most half a step, that the
codes are odd-symmetric and never use -128, that re-quantizing is a no-op, and that a
single outlier channel zeroes every other channel under per-tensor scales but not under
per-channel scales.

The training tests replay the notebook's original inline training loop and `run_recovery`
(copied into the test) and check that `train.fit` and `train.run_recovery` give bit-identical
weights, so the package keeps the saved runs' data order and augmentation keys. They also check
that every augmented image is a flipped or unflipped crop of the reflect-padded input, that a
LoRA step gives the base weights no update even with weight decay, and that accuracy counts a
final partial batch.

The cost tests check the FLOP and byte counts in `vit_lora_jax/cost.py` against every matmul
in the jaxpr of the real model, with and without adapters. They also check that each
compute-bound row count is the exact threshold (one row fewer is memory-bound), that it tends to
balance × bytes per weight / 2 for large layers, and that the bytes read per kernel format equal
the bytes `quant.storage_breakdown` says it stores.

The kernel tests run `vit_lora_jax/kernel.py` in Pallas interpret mode and check it against
decode-then-matmul for every Linear shape, with and without LoRA, for rows and columns that are
not a multiple of the tile, for codebooks with fewer than 16 levels, and for a faulty clustered
layer decoded by `clustering.decode`. They check the packing round trip and nibble layout, that the
patch embedding is refused until padded, that every Linear lowers to a Triton kernel for a T4,
and that `tile_bytes` equals `cost.linear` when one tile covers the output.

The perturbation tests check the closed-form fault energy in `vit_lora_jax/perturb.py` against
the fault injector, and check that the 1/12 break-even rate is exact for uniform cells, holds
within 15% for uniform, normal and Laplace weights, and drops when a matrix has an outlier.

The codebook tests check the fault probabilities and the expected noise in
`vit_lora_jax/codebook.py` against the fault injector, check that moving any recentered value
raises the noise, and check that a codebook built for the wrong fault rate can be worse than
K-means.

The level tests check that the uniform profile in `vit_lora_jax/levels.py` reproduces the existing
fault model, that the sampler follows any channel and never makes an impossible move, that
clustering and fault noise add for every profile, that the closed-form bias and noise match
injected faults, and that one-way drift has a bias share equal to its rate.

The bit-flip tests check the channels in `vit_lora_jax/bitflips.py` by hand and against flips
sampled on the stored words, check that the closed-form noise matches injected flips and that
protecting a bit removes exactly its term, check by brute force over all 8! mappings that natural
binary is optimal for a uniform codebook, and check that heavy tails make the folded code better
and move the costliest bit away from the top.

The ECC tests check that every SECDED code in `vit_lora_jax/ecc.py` corrects all single errors and
detects all double errors, check the transform's syndrome distribution and residual error rates
against enumerating all 2^*n* error patterns of small codes and against encoding and decoding
random data, check the (*n* − 1)*p*² leading term, and check the closed-form weight noise against
flips injected into SECDED-protected bit planes of a clustered matrix.

The repair tests check that both closed-form adapters in `vit_lora_jax/repair.py` reach the
Eckart-Young bound, that each one wins only at its own goal, that they coincide when the inputs
have no preferred direction, and that real fault noise is as hard to compress as random noise.

The sensitivity tests check the per-cell fault moments in `vit_lora_jax/sensitivity.py` against
sampled faults and against `perturb.py`, check the Fisher diagonal against the closed form for
softmax regression, check that the mean KL under small random noise is half the Fisher-weighted
noise, check that protection removes exactly the top-scoring cells and leaves the other faults
untouched, and check that the pure logits function matches the model.

The line tests check that the address maps in `vit_lora_jax/lines.py` put each row-major line on
a kernel row and each column-major line on a column, that stuck lines read one level and list
only the cells that change, that the noise rank never exceeds the rows or columns touched, that
a rank-*n* adapter cancels *n* aligned lines exactly while rank *n* − 1 does not, that a line
straddling two rows costs two ranks, and that a scrambled map makes line failures as hard to
compress as independent faults.

The plot tests check that the figure draws exactly the numbers in `results/` and in the
prediction table, that a LoRA run whose starting accuracy does not match its sweep pattern is
refused, and that rerunning the script gives a byte-identical PNG.

The four result tables above that come from [`results/`](results/) (key results, fault sweep,
predicted drop and LoRA recovery) are generated by `python -m vit_lora_jax.report`, which
rewrites only the text between the `<!-- report:... -->` markers. The report tests run it with
`--check`, so a hand-edited number or a new result file without a regenerated README fails, and
they also check the numbers quoted in the prose, such as the 95% recovery.

The notebook tests read the notebook's code with `ast`, without running it, since it needs a
GPU and CIFAR-10. They check that every name a cell reads is defined by that cell or an earlier
one, that every `from vit_lora_jax... import` names something that exists, that no cell keeps its
own copy of a package function, and that the package is installed with `--no-deps` before the
first import. A deleted definition or a reordered cell then fails here instead of partway
through a Colab run.

`tests/test_pipeline_smoke.py` runs the whole pipeline end to end on a tiny ViT in a few
seconds on CPU: train, cluster, inject a 50% fault pattern, train LoRA with the notebook's
`run_recovery`, and fold. The task is synthetic (the label is which
quadrant of a noise image is brightened), so it needs no dataset download. It checks that
the faults hurt and LoRA recovers most of the loss, that fresh adapters reproduce the faulty
model exactly, that after training every frozen kernel still holds only its codebook values
(the stored cells are never rewritten), and that folding the trained adapters matches the
unmerged model.

## Next steps

- Profile the unmerged-adapter overhead, and time rank 4 against rank 16, to test the roofline
  estimate (memory traffic at batch 256, per-operation cost at batch 1).
- Time `kernel.decode_matmul` on the T4 against decode-then-matmul and the FP32 base layer, at
  batch 1 and 256 and two tile sizes, to see how much of the decode and the re-reads are hidden.
- Plug the level error rates of the lab's CTT device model (the `level-dependent-faults` branch,
  based on MaxNVM chip measurements) into `vit_lora_jax/levels.py`, and rerun the fault sweep
  with them.
- Repeat the LoRA runs with several training seeds and fault patterns.
- Run the per-layer noise table on the trained ViT and the lab's ResNet-18, to see whether
  heavy-tailed layers explain the robustness difference.
- Measure the weight noise and layer output error left by the CIFAR-10 adapters, and try the
  nearest-outputs adapter on the faulty CIFAR-10 model, alone and as a starting point for LoRA.
- Inject bit flips into the trained ViT with each mapping (`bitflips.flip_bits`), with and
  without SECDED on the costliest plane, to see whether the lower weight noise shows up as accuracy.
- Fail whole lines of the trained ViT's kernels (`lines.generate_line_pattern`) and check whether
  trained LoRA, or the nearest-weights adapter, recovers more from them than from the same number
  of independent faults.
- Rerun the fault sweep with recentered codebooks, using the same saved encoding and patterns, to
  see whether lower weight noise gives higher accuracy.

