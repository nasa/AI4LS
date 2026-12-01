"""Strict local and Hugging Face loaders for the native PyTorch checkpoint."""
import json
from pathlib import Path
import torch
from ..model.architecture import ExpressionPerformer, strip_module_prefix
from ..data.preprocessing import vocabulary

REPO_ID = "nasa-compbio/NASA-BridgeRNA-Foundation-Model"

def load_model(checkpoint, config, device="cpu"):
    cfg = json.loads(Path(config).read_text())
    if cfg.get("feature_type") != "flash" or cfg.get("normalization") != "log1p_tpm":
        raise ValueError("Only Flash log1p(TPM) checkpoint configurations are supported")
    n = len(vocabulary())
    if int(cfg["num_genes"]) != n:
        raise ValueError("Configuration does not match the packaged canonical vocabulary")
    model = ExpressionPerformer(num_genes=n, hidden_dim=int(cfg["hidden_dim"]),
        n_heads=int(cfg["num_heads"]), n_layers=int(cfg["num_layers"]),
        ffn_dim=int(cfg["ffn_dim"]), ree_base=float(cfg["ree_base"]),
        mask_token_id=float(cfg["mask_token"]), feature_type=cfg["feature_type"],
        compute_type=cfg["compute_type"], include_species_embedding=bool(cfg["include_species_embedding"]),
        num_species=int(cfg.get("num_species", 2)))
    checkpoint = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(strip_module_prefix(state), strict=True)
    model.to(torch.device(device)).eval()
    return model

def from_pretrained(repo_id=REPO_ID, revision=None, device="cpu", local_files_only=False):
    """Load the future native PyTorch bundle, or the same layout from a local folder.

    The hosted model is not assumed to exist yet. Pin a commit revision for
    reproducible remote use. No trust_remote_code or Transformers dependency.
    """
    root = Path(repo_id)
    if not root.is_dir():
        from huggingface_hub import snapshot_download
        root = Path(snapshot_download(repo_id=repo_id, revision=revision,
            local_files_only=local_files_only,
            allow_patterns=["model.pt", "config.json", "canonical_genes.csv", "preprocessing.json"]))
    import pandas as pd
    supplied = pd.read_csv(root / "canonical_genes.csv").gene_symbol.astype(str).tolist()
    if supplied != vocabulary():
        raise ValueError("Downloaded gene order differs from the installed vocabulary")
    meta = json.loads((root / "preprocessing.json").read_text())
    if meta["model_input"] != "natural log1p(TPM)" or meta["mask_token"] != -10:
        raise ValueError("Unsupported preprocessing metadata")
    return load_model(root / "model.pt", root / "config.json", device=device)
