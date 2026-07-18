"""Train shadow diffusion models (unconditional)."""

import os
import sys
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

torch.set_float32_matmul_precision('high')

_nd_brca = os.path.abspath(os.path.join(
    os.path.dirname(os.path.dirname(os.path.realpath(__file__))),
    "..", "CAMDA25_NoisyDiffusion", "TCGA-BRCA",
))
if _nd_brca not in sys.path:
    sys.path.insert(0, _nd_brca)
from model import EmbeddedDiffusion, DiffusionTrainer

from . import config
from .data_utils import load_challenge_synthetic, fit_quantile_scaler


def build_model(num_classes=None, device=None):
    """Instantiate an EmbeddedDiffusion matching the target config."""
    num_classes = num_classes if num_classes is not None else config.UNCONDITIONAL_NUM_CLASSES
    device = device or config.DEVICE
    model = EmbeddedDiffusion(
        input_dim=config.INPUT_DIM,
        num_classes=num_classes,
        num_timesteps=config.NUM_TIMESTEPS,
        hidden_dims=list(config.HIDDEN_DIMS),
        dropout=config.DROPOUT,
        attn_num_tokens=config.ATTN_NUM_TOKENS,
        attn_num_heads=config.ATTN_NUM_HEADS,
        time_embedding_dim=config.TIME_EMBEDDING_DIM,
        label_embedding_dim=config.LABEL_EMBEDDING_DIM,
        num_groups=config.NUM_GROUPS,
    )
    return model.to(device)


def build_diffusion_trainer(device):
    """Instantiate a DiffusionTrainer matching the target noise schedule."""
    return DiffusionTrainer(
        num_timesteps=config.NUM_TIMESTEPS,
        beta_schedule=config.BETA_SCHEDULE,
        linear_beta_start=config.LINEAR_BETA_START,
        linear_beta_end=config.LINEAR_BETA_END,
        cosine_s=0.008,
        power_sigma_max=1.0,
        power_sigma_min=0.005,
        power_rho_expo=7.0,
        device=device,
    )


def _scaler_path(save_path):
    """Derive the scaler pickle path from the model checkpoint path.

    E.g. .../shadow_split_3.pt  →  .../shadow_split_3_scaler.pkl
    """
    base, _ = os.path.splitext(save_path)
    return base + "_scaler.pkl"


def train_shadow_model(X_train, save_path, split_no, device=None, y_str=None, dataset_name=None):
    """Train a shadow model on the provided data (unconditional, dummy label).

    Parameters
    ----------
    X_train      : np.ndarray (n_samples, 978) – raw unscaled training data
    save_path    : str
    split_no     : int – seed offset
    device       : str
    y_str        : np.ndarray of str, optional – class labels for SMOTE.
                   If provided along with dataset_name, SMOTE is applied
                   before QuantileTransformer (order matters: SMOTE needs
                   Euclidean-valid space, quantile scaling destroys it).
    dataset_name : str, optional – needed to resolve label_list + smote target
                   from config.DATASETS. Inferred from save_path if None.

    Returns
    -------
    model, diff_trainer, scaler
        The scaler is also persisted to <save_path stem>_scaler.pkl so that
        step_extract_features can load the *exact* quantile boundaries the
        shadow model was trained on (including post-SMOTE density shifts).
    """
    device = device or config.DEVICE

    # ── Optional SMOTE ───────────────────────────────────────────────────────
    # Apply BEFORE QuantileTransformer: SMOTE interpolates in raw gene-expression
    # space where Euclidean distance is meaningful. Scaling first would warp
    # the k-NN geometry used by SMOTE and produce invalid synthetic samples.
    if y_str is not None:
        if dataset_name is None:
            dataset_name = os.path.basename(os.path.dirname(save_path))

        try:
            from imblearn.over_sampling import SMOTE
        except ImportError:
            raise ImportError("imbalanced-learn is required for SMOTE. pip install imbalanced-learn")

        ds_cfg      = config.DATASETS[dataset_name]
        label_list  = ds_cfg["label_list"]
        upsample_to = ds_cfg.get("smote_upsample_to", 3000)

        label_map   = {c: i for i, c in enumerate(label_list)}
        y_int_smote = np.array([label_map[l] for l in y_str], dtype=np.int64)

        counts = np.bincount(y_int_smote, minlength=len(label_list))
        sampling_strategy = {
            i: upsample_to for i, c in enumerate(counts) if c < upsample_to
        }

        if sampling_strategy:
            smote = SMOTE(
                sampling_strategy=sampling_strategy,
                random_state=config.SEED + split_no,
                k_neighbors=min(5, counts.min() - 1) if counts.min() > 1 else 1,
            )
            print(f"[shadow split {split_no}] SMOTE: {X_train.shape} ", end="", flush=True)
            X_train, _ = smote.fit_resample(X_train, y_int_smote)
            print(f"→ {X_train.shape}")
        else:
            print(f"[shadow split {split_no}] SMOTE: all classes already >= {upsample_to}, skipping")

    # ── QuantileTransformer (after SMOTE) ────────────────────────────────────
    # FIX: persist this scaler so step_extract_features uses identical quantile
    # boundaries — the post-SMOTE density is what the model's weights expect.
    scaler, X_scaled = fit_quantile_scaler(X_train)

    sc_path = _scaler_path(save_path)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(sc_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  [shadow split {split_no}] scaler saved → {sc_path}")

    y_int = np.full(len(X_train), config.DUMMY_LABEL, dtype=np.int64)
    print(f"[shadow split {split_no}] training samples: {len(X_train)}, dummy label={config.DUMMY_LABEL}")

    # ── DataLoader ───────────────────────────────────────────────────────────
    ds_torch = TensorDataset(
        torch.tensor(X_scaled, dtype=torch.float32),
        torch.tensor(y_int, dtype=torch.long),
    )
    loader = DataLoader(ds_torch, batch_size=config.SHADOW_BATCH_SIZE, shuffle=True)

    # ── Reproducibility ──────────────────────────────────────────────────────
    torch.manual_seed(config.SEED + split_no)
    np.random.seed(config.SEED + split_no)

    # ── Model / optimizer / scheduler ────────────────────────────────────────
    model        = build_model(config.UNCONDITIONAL_NUM_CLASSES, device)
    diff_trainer = build_diffusion_trainer(device)
    optimizer    = torch.optim.AdamW(
        model.parameters(), lr=config.SHADOW_LR, weight_decay=config.SHADOW_LR_WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.SHADOW_LR, epochs=config.SHADOW_EPOCHS,
        steps_per_epoch=len(loader), pct_start=config.SHADOW_LR_PCT_START,
        anneal_strategy=config.SHADOW_LR_ANNEAL_STRATEGY,
        div_factor=config.SHADOW_LR_DIV_FACTOR,
        final_div_factor=config.SHADOW_LR_FINAL_DIV_FACTOR,
    )

    # ── Training loop with early stopping ────────────────────────────────────
    best_loss, no_improve, best_state = float("inf"), 0, None

    for epoch in range(config.SHADOW_EPOCHS):
        model.train()
        total_loss = 0.0
        for X_b, y_b in loader:
            loss = diff_trainer.train_step(
                model, optimizer, X_b, y_b, device,
                dp_noise_multiplier=config.SHADOW_DP_NOISE_MULTIPLIER,
                max_grad_norm=config.SHADOW_MAX_GRAD_NORM,
            )
            scheduler.step()
            total_loss += loss

        avg_loss = total_loss / len(loader)
        if epoch % 10 == 0 or epoch == config.SHADOW_EPOCHS - 1:
            print(f"  [shadow split {split_no}] epoch {epoch:3d}  loss={avg_loss:.6f}")

        if config.SHADOW_EARLY_STOPPING:
            if avg_loss < best_loss - config.SHADOW_EARLY_STOPPING_MIN_DELTA:
                best_loss  = avg_loss
                no_improve = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1
            if no_improve >= config.SHADOW_EARLY_STOPPING_PATIENCE:
                print(f"  [shadow split {split_no}] early stop @ epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    # ── Save model ────────────────────────────────────────────────────────────
    torch.save(model.state_dict(), save_path)
    print(f"  [shadow split {split_no}] saved → {save_path}")

    return model, diff_trainer, scaler


def load_shadow_scaler(save_path):
    """Load the persisted QuantileTransformer for a shadow model checkpoint.

    Parameters
    ----------
    save_path : str
        Path to the shadow model .pt file (same stem, _scaler.pkl suffix).

    Returns
    -------
    sklearn QuantileTransformer
    """
    sc_path = _scaler_path(save_path)
    if not os.path.exists(sc_path):
        raise FileNotFoundError(
            f"Scaler not found: {sc_path}\n"
            "Re-run step_train_shadows (force=True) to regenerate it alongside the model."
        )
    with open(sc_path, "rb") as f:
        return pickle.load(f)


def train_target_proxy(dataset_name, device=None):
    """Train a proxy model on challenge synthetic data (no labels → no SMOTE)."""
    device    = device or config.DEVICE
    X_syn     = load_challenge_synthetic(dataset_name)
    save_dir  = os.path.join(config.SHADOW_MODEL_DIR, dataset_name)
    save_path = os.path.join(save_dir, "target_proxy.pt")
    return train_shadow_model(X_syn, save_path, split_no=0, device=device,
                               y_str=None, dataset_name=None)


def load_shadow_model(dataset_name, split_no, device=None, num_classes=None):
    """Load a saved shadow model. Returns (model, diffusion_trainer)."""
    device      = device or config.DEVICE
    num_classes = num_classes if num_classes is not None else config.UNCONDITIONAL_NUM_CLASSES
    model       = build_model(num_classes, device)
    ckpt        = os.path.join(config.SHADOW_MODEL_DIR, dataset_name, f"shadow_split_{split_no}.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model, build_diffusion_trainer(device)


def load_target_proxy(dataset_name, device=None, num_classes=None):
    """Load a saved target proxy model. Returns (model, diffusion_trainer)."""
    device      = device or config.DEVICE
    num_classes = num_classes if num_classes is not None else config.UNCONDITIONAL_NUM_CLASSES
    model       = build_model(num_classes, device)
    ckpt        = os.path.join(config.SHADOW_MODEL_DIR, dataset_name, "target_proxy.pt")
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()
    return model, build_diffusion_trainer(device)