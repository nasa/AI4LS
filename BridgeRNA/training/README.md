# Continued masked-reconstruction training

Run `python training/masked_reconstruction.py --help` for arguments. Supply
natural `log1p(TPM)` training and validation matrices, the canonical gene manifest,
and disjoint study-group manifests.

The recipe uses 15% random gene masking, a −10 mask token and MSE at masked
positions. It optimizes all backbone parameters with AdamW (learning rate 1e-4,
no weight decay), batch size 1 and gradient clipping at 1. Validation uses fixed
masks, and the checkpoint with the lowest validation loss is saved. Set the seed,
epoch count and output directory explicitly. Mixed precision and a learning-rate
scheduler are not enabled.

For downstream prediction with a frozen backbone, use
`examples/train_prediction_head.py`. It demonstrates one head-training step on
synthetic inputs. Replace these with your labelled data and study-disjoint splits.
