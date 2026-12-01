# Training scope

The release exposes the exact checkpoint architecture and a minimal continued
masked-reconstruction training recipe (`masked_reconstruction.py --help`).
It uses 15% exact-count masking, -10 tokens and MSE only at masked positions.
Study groups must be disjoint. The recipe is newly adapted from the source
objective, not a reproduction of the original distributed training run.

The original configuration records 640,000 training and 160,000 validation
samples, 20 epochs, AdamW learning rate 1e-4 and a 45,593,601-parameter model.
These are run metadata, not a newly audited claim of study-disjoint pretraining.
The historical distributed/streaming loaders, dataset shards, tracking clients,
and scheduler launch scripts were excluded because they rely on private layouts
and legacy imports. `configs/training.json` records selected historical settings.
No training is required for inference. For downstream predictions, start with
`examples/fine_tuning.py`: it fits a linear head while freezing the backbone.
