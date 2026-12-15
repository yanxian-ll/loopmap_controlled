# LoopMap Controlled Study

We reproduce the synthetic experiment in [LoopMap Appendix H](https://arxiv.org/pdf/2612.10865v1#page=15) to measure how far a Transformer can propagate rotations across overlapping views.

## Model

Appendix H describes the experimental setup but leaves some implementation details open. Below we describe our choices for the input encoder, global attention and rotation head.

![Synthetic ring, descriptor and rotation branches, alternating frame and global attention, recurrent fusion and rotation prediction](assets/figures/loop_overview.svg)

**Input.** Each view contains 12 patches. For each patch, we independently L2-normalize its 32-dimensional descriptor and its flattened $3 \times 3$ relative rotation matrix. Two linear layers project these inputs to 128 dimensions each. We concatenate the projections into a 256-dimensional patch token and prepend one learned camera token per view to mark whether it is the reference.

**Attention.** Each block alternates frame attention within a view and global attention across all views. We keep frame attention unchanged and add a descriptor similarity term to the global attention logits before softmax.

$$
s_{ij} = \frac{q_i^\top k_j}{\sqrt{d_h}} + 30\,\hat d_i^\top \hat d_j
$$

Here $\hat d_i$ is the normalized patch descriptor or a zero vector for a camera token. Patches observing the same landmark share a descriptor, even after we shuffle the views and patches. The added term gives these pairs a higher attention score, helping the network find the relative rotations it needs to combine across views.

**Rotation head.** For each view, we concatenate the camera features from the last frame and global attention layers. A single linear layer maps the resulting 512-dimensional vector to the nine entries of a $3 \times 3$ rotation matrix relative to the reference view.

### Model comparison

Each block applies frame attention followed by global attention. Loop L4 reuses the same four blocks across passes and fuses the previous state with the original input before each additional pass.

| Model | Blocks per pass | Training passes | Evaluation passes | Initialization | Training updates | Weights |
|---|---:|---:|---:|---|---:|---|
| L2 | 2 | 1 | 1 | Random | 100,000 | [ZIP](https://github.com/yanxian-ll/loopmap_controlled/releases/download/v0.2.0/single_L2.zip) |
| L4 | 4 | 1 | 1 | Random | 100,000 | [ZIP](https://github.com/yanxian-ll/loopmap_controlled/releases/download/v0.2.0/single_L4.zip) |
| L8 | 8 | 1 | 1 | Random | 100,000 | [ZIP](https://github.com/yanxian-ll/loopmap_controlled/releases/download/v0.2.0/single_L8.zip) |
| L16 | 16 | 1 | 1 | Random | 100,000 | [ZIP](https://github.com/yanxian-ll/loopmap_controlled/releases/download/v0.2.0/single_L16.zip) |
| Loop L4 | 4 | 1–8 (sampled per update) | 1–32 | Trained L4 | 45,000 additional | [ZIP](https://github.com/yanxian-ll/loopmap_controlled/releases/download/v0.2.0/loop_L4.zip) |

## Installation

Use Python 3.10 or newer. Install PyTorch for your hardware first, then run these commands from the repository root.

```bash
python -m pip install -e .
python -m loopmap_controlled --help
```

## Pretrained checkpoints

Download a checkpoint from the [model table](#model-comparison) or [Release v0.2.0](https://github.com/yanxian-ll/loopmap_controlled/releases/tag/v0.2.0). Each archive contains `model.pt`, `config.json` and a training summary. Keep the weights and configuration together. Use [single_L16.zip.sha256](https://github.com/yanxian-ll/loopmap_controlled/releases/download/v0.2.0/single_L16.zip.sha256) to verify L16 and [SHA256SUMS](https://github.com/yanxian-ll/loopmap_controlled/releases/download/v0.2.0/SHA256SUMS) to verify the other archives. The archives omit optimizer state.

To verify and evaluate Loop L4 on both ring sizes, run the following from the repository root.

```bash
base=https://github.com/yanxian-ll/loopmap_controlled/releases/download/v0.2.0
curl -fLO "$base/loop_L4.zip"
curl -fLO "$base/SHA256SUMS"
grep '  loop_L4\.zip$' SHA256SUMS | sha256sum -c -
unzip loop_L4.zip -d results
python -m loopmap_controlled evaluate results/loop_L4/model.pt --out results/loop_L4_v0.2.0 --loops 32
```

## Train and evaluate

Following [Appendix H](https://arxiv.org/pdf/2612.10865v1#page=15), we train each single-pass model for 100,000 steps with AdamW, cosine decay and a peak learning rate of 0.0005. We then fine-tune L4 for 45,000 steps at a peak rate of 0.001, sampling 1–8 passes per step and supervising only the final pass. **Our implementation choices** are to retain AdamW and cosine decay for loop training and use an effective batch size of 64, AdamW betas of (0.9, 0.95), weight decay of 0.05 and a gradient norm limit of 1.0 in both stages.

### Run one model

Each model trains on a single GPU. Choose a command below. Loop L4 requires a trained L4 checkpoint.

```bash
python -m loopmap_controlled train --layers 2  --out results/single_L2
python -m loopmap_controlled train --layers 4  --out results/single_L4
python -m loopmap_controlled train --layers 8  --out results/single_L8
python -m loopmap_controlled train --layers 16 --out results/single_L16

# Loop L4
python -m loopmap_controlled train --layers 4 --pretrained results/single_L4/model.pt --out results/loop_L4
```

To resume an interrupted run, use `python -m loopmap_controlled resume results/single_L4` with the corresponding model directory.

To evaluate a checkpoint, set `model` to its output directory.

```bash
model=results/single_L4
python -m loopmap_controlled evaluate "$model/model.pt" --out "$model/test"
```

### Run all models

Train and evaluate all five models sequentially on one GPU.

```bash
bash scripts/run_hybrid.sh results/full
```

The default evaluation writes `ring_results.png` and `ring_results.md` to the evaluation directory. Loop L4 runs for 32 passes and reports K = 1, 8, 16 and 32. The full run also combines all models in `results/full/dual-bias/`.

## Results

We follow [Appendix H, Figure 8](https://arxiv.org/pdf/2612.10865v1#page=16) and evaluate five sets of 512 rings per size. The table reports the mean radius in hops. A hop counts only if both views are correct in at least 90% of scenes at that hop and every preceding hop.

![Training rings, global attention depth versus radius posed, and per-view accuracy by hop](assets/figures/ring_results.png)

The plots use 65-view rings. The middle panel shows up to 50 global-attention layers (12 passes for Loop L4). Error bars show the range across sets and disappear when all five agree. The right panel compares single-pass models with Loop L4 after 8, 16 and 32 passes. It scores individual views, while the table requires both views at a hop to be correct. Ring 129 tests extrapolation beyond the training range.

<!-- ring-results:start -->

| Model | Paper (65) | Ring 65 | Last / next (65) | Ring 129 | Last / next (129) |
|---|---:|---:|---:|---:|---:|
| L2 | 1 | 1.0 | 100.00% / 56.33% | 1.0 | 100.00% / 52.89% |
| L4 | 3 | 3.0 | 99.84% / 4.38% | 3.0 | 99.92% / 1.09% |
| L8 | 7 | 6.0 | 100.00% / 0.08% | 6.0 | 100.00% / 0.12% |
| L16 | 12 | 15.0 | 97.66% / 53.20% | 15.0 | 94.92% / 43.36% |
| Loop L4 (K=1) | — | 3.0 | 100.00% / 0.00% | 3.0 | 100.00% / 0.04% |
| Loop L4 (K=8) | — | 17.0 | 100.00% / 0.27% | 17.0 | 100.00% / 0.47% |
| Loop L4 (K=16) | — | 32.0 | 100.00% / — | 33.0 | 100.00% / 1.72% |
| Loop L4 (K=32) | — | 32.0 | 100.00% / — | 64.0 | 100.00% / — |

Paper (65) gives the single-pass radii from [Figure 8](https://arxiv.org/pdf/2612.10865v1#page=16). Last / next shows paired accuracy at each set’s last qualifying hop and the following hop, averaged over sets where that hop exists.

<!-- ring-results:end -->

## Citation

```bibtex
@misc{pan2026structurefrommotionloopingfeedforwardtransformer,
      title={Structure-from-Motion by Looping a Feedforward Transformer},
      author={Linfei Pan and Samuel Rota Bulò and Nikhil Keetha and Duncan Zauss and Yuchen Zhang and Manuel Lopez-Antequera and Peter Hedman and Peter Kontschieder and Johannes Schönberger},
      year={2026},
      eprint={2612.10865},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.10865},
}
```

## Acknowledgments

We thank the [LoopMap](https://arxiv.org/abs/2612.10865) authors for sharing their [official implementation](https://github.com/facebookresearch/loopmap). Our experiments follow Appendix H, and we used the official code as a reference for alternating attention and recurrent fusion.
