"""PyTorch Multimodal Fusion, Cross-Modal Reconstruction, and ProvenanceGuard.

SenseFusionNet encodes each modality into a 16-d latent space, substitutes
learned missing-token embeddings when a modality is absent, applies
reliability-weighted attention fusion across modalities, runs a GRU over the
last 20 fused vectors for temporal context, and outputs:
    (a) 5-way hidden machine state logits
    (b) heteroscedastic Gaussian parameters (mean, log_var) per modality
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .schema import (
    MACHINE_STATES,
    MODALITIES,
    MODALITY_FEATURES,
    FusedState,
    ModalityReading,
    ModalityState,
    ModalityStatus,
    Provenance,
    ProvenanceViolationError,
    TaggedValue,
)


class SenseFusionNet(nn.Module):
    """Multimodal reliability-weighted fusion & cross-modal reconstruction network."""

    def __init__(
        self,
        latent_dim: int = 16,
        gru_hidden: int = 32,
        seq_len: int = 20,
        dropout_p: float = 0.18,
        use_reliability_weighting: bool = True,
        use_temporal: bool = True,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.gru_hidden = gru_hidden
        self.seq_len = seq_len
        self.dropout_p = dropout_p
        self.use_reliability_weighting = use_reliability_weighting
        self.use_temporal = use_temporal

        self.encoders = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.missing_tokens = nn.ParameterDict()

        for mod in MODALITIES:
            in_dim = len(MODALITY_FEATURES[mod])
            self.encoders[mod] = nn.Sequential(
                nn.Linear(in_dim, 32),
                nn.LayerNorm(32),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(32, latent_dim),
                nn.LayerNorm(latent_dim),
                nn.GELU(),
            )
            self.decoders[mod] = nn.Sequential(
                nn.Linear(32, 32),
                nn.GELU(),
                nn.Dropout(dropout_p),
                nn.Linear(32, in_dim * 2),
            )
            self.missing_tokens[mod] = nn.Parameter(torch.randn(1, latent_dim) * 0.05)

        self.attn_score = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.Tanh(),
            nn.Linear(16, 1),
        )

        self.gru = nn.GRU(input_size=latent_dim, hidden_size=gru_hidden, batch_first=True)
        self.no_temporal_proj = nn.Linear(latent_dim, gru_hidden)

        self.head_trunk = nn.Sequential(
            nn.Linear(latent_dim + gru_hidden, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout_p),
        )
        self.classifier = nn.Linear(32, len(MACHINE_STATES))

        # Registered normalization statistics (original feature scale)
        for mod in MODALITIES:
            dim = len(MODALITY_FEATURES[mod])
            self.register_buffer(f"norm_mean_{mod}", torch.zeros(dim))
            self.register_buffer(f"norm_std_{mod}", torch.ones(dim))

    def set_norm_stats(self, stats: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> None:
        """Store per-modality mean and std buffers for input normalization."""
        for mod, (mean, std) in stats.items():
            getattr(self, f"norm_mean_{mod}").copy_(torch.as_tensor(mean, dtype=torch.float32))
            getattr(self, f"norm_std_{mod}").copy_(torch.as_tensor(np.maximum(std, 1e-3), dtype=torch.float32))

    def normalize(self, mod: str, x: torch.Tensor) -> torch.Tensor:
        mean = getattr(self, f"norm_mean_{mod}")
        std = getattr(self, f"norm_std_{mod}")
        return (x - mean) / std

    def denormalize(self, mod: str, mean_norm: torch.Tensor, log_var_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = getattr(self, f"norm_mean_{mod}")
        std = getattr(self, f"norm_std_{mod}")
        phys_mean = mean_norm * std + mean
        phys_var = torch.exp(log_var_norm) * (std ** 2)
        return phys_mean, phys_var

    def enable_mc_dropout(self) -> None:
        """Set model to eval mode except Dropout layers for MC Dropout sampling."""
        self.eval()
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.train()

    def forward(
        self,
        inputs: Dict[str, torch.Tensor],
        masks: torch.Tensor,
        reliabilities: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Forward pass on sequence inputs.

        Args:
            inputs: dict mod -> (B, T, D_m) normalized tensors (zeros if masked)
            masks: (B, T, M) binary float tensor (1=present, 0=missing)
            reliabilities: (B, T, M) float tensor in [0, 1]
        """
        first_tensor = next(iter(inputs.values()))
        bsz, seq_len, _ = first_tensor.shape
        if reliabilities is None:
            reliabilities = masks

        latents = []
        logits_list = []

        for idx, mod in enumerate(MODALITIES):
            x_m = inputs[mod].reshape(bsz * seq_len, -1)
            z_enc = self.encoders[mod](x_m).reshape(bsz, seq_len, self.latent_dim)
            miss_tok = self.missing_tokens[mod].unsqueeze(0).expand(bsz, seq_len, self.latent_dim)

            m_i = masks[:, :, idx : idx + 1]
            r_i = reliabilities[:, :, idx : idx + 1]
            eff_r = (m_i * r_i) if self.use_reliability_weighting else m_i

            # Smoothly interpolate toward learned missing token as reliability drops
            z_mod = eff_r * z_enc + (1.0 - eff_r) * miss_tok
            latents.append(z_mod)

            raw_logit = self.attn_score(z_mod)
            if self.use_reliability_weighting:
                rel_bias = torch.log(torch.clamp(eff_r, min=1e-3))
                raw_logit = raw_logit + rel_bias
            else:
                # Still suppress explicitly masked modalities
                raw_logit = raw_logit + torch.log(torch.clamp(m_i, min=1e-3))
            logits_list.append(raw_logit)

        # Stack across modalities: (B, T, M, D)
        latent_stack = torch.stack(latents, dim=2)
        attn_logits = torch.cat(logits_list, dim=-1)  # (B, T, M)
        attn_weights = torch.softmax(attn_logits, dim=-1)  # (B, T, M)
        z_fused = torch.sum(latent_stack * attn_weights.unsqueeze(-1), dim=2)  # (B, T, 16)

        if self.use_temporal:
            gru_out, _ = self.gru(z_fused)
            temporal_ctx = gru_out[:, -1, :]
        else:
            temporal_ctx = F.gelu(self.no_temporal_proj(z_fused[:, -1, :]))

        combined = torch.cat([z_fused[:, -1, :], temporal_ctx], dim=-1)
        rep = self.head_trunk(combined)
        state_logits = self.classifier(rep)

        recon: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        for mod in MODALITIES:
            out_m = self.decoders[mod](rep)
            dim = len(MODALITY_FEATURES[mod])
            mu = out_m[:, :dim]
            log_var = torch.clamp(out_m[:, dim:], min=-6.0, max=4.0)
            recon[mod] = (mu, log_var)

        return {
            "logits": state_logits,
            "recon": recon,
            "attn_weights": attn_weights[:, -1, :],
            "fused_latent": z_fused[:, -1, :],
        }

    @torch.no_grad()
    def predict_cross_modal(
        self,
        raw_inputs_seq: Dict[str, np.ndarray],
        masks_seq: np.ndarray,
        rels_seq: np.ndarray,
        target_mod: str,
        device: torch.device = torch.device("cpu"),
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict expected physical features for `target_mod` using ONLY the other modalities."""
        self.eval()
        mod_idx = MODALITIES.index(target_mod)
        norm_inputs: Dict[str, torch.Tensor] = {}
        for mod in MODALITIES:
            arr = torch.as_tensor(raw_inputs_seq[mod], dtype=torch.float32, device=device).unsqueeze(0)
            arr = torch.nan_to_num(arr, nan=0.0)
            norm_inputs[mod] = self.normalize(mod, arr)

        masks_t = torch.as_tensor(masks_seq, dtype=torch.float32, device=device).unsqueeze(0).clone()
        rels_t = torch.as_tensor(rels_seq, dtype=torch.float32, device=device).unsqueeze(0).clone()

        # Mask out the target modality at the current step (and recent window) so prediction is purely cross-modal
        masks_t[:, -5:, mod_idx] = 0.0
        rels_t[:, -5:, mod_idx] = 0.0
        norm_inputs[target_mod][:, -5:, :] = 0.0

        out = self.forward(norm_inputs, masks_t, rels_t)
        mu_norm, lv_norm = out["recon"][target_mod]
        mu_phys, var_phys = self.denormalize(target_mod, mu_norm, lv_norm)
        return (
            mu_phys.squeeze(0).cpu().numpy().astype(np.float32),
            torch.sqrt(var_phys).squeeze(0).cpu().numpy().astype(np.float32),
        )


def compute_norm_stats(df: pd.DataFrame) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Compute per-modality mean and std from clean columns or raw columns."""
    stats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for mod in MODALITIES:
        cols = [f"clean_{c}" if f"clean_{c}" in df.columns else c for c in MODALITY_FEATURES[mod]]
        mat = df[cols].to_numpy(dtype=np.float32)
        finite = np.isfinite(mat).all(axis=1)
        mat = mat[finite]
        stats[mod] = (mat.mean(axis=0), np.maximum(mat.std(axis=0), 1e-3))
    return stats


def build_sequences(
    df: pd.DataFrame,
    norm_stats: Dict[str, Tuple[np.ndarray, np.ndarray]],
    seq_len: int = 20,
    stride: int = 1,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Build sliding sequence tensors (normalized inputs, masks, labels) from a DataFrame."""
    state_to_idx = {s: i for i, s in enumerate(MACHINE_STATES)}
    n = len(df)
    starts = list(range(0, n - seq_len + 1, stride))

    mod_arrays: Dict[str, np.ndarray] = {}
    mod_valid: List[np.ndarray] = []
    for mod in MODALITIES:
        cols = MODALITY_FEATURES[mod]
        raw = df[cols].to_numpy(dtype=np.float32)
        valid = np.isfinite(raw).all(axis=1).astype(np.float32)
        mean, std = norm_stats[mod]
        normed = np.where(np.isfinite(raw), (raw - mean) / std, 0.0).astype(np.float32)
        mod_arrays[mod] = normed
        mod_valid.append(valid)

    valid_mat = np.stack(mod_valid, axis=-1)  # (N, M)
    labels_arr = np.array([state_to_idx[s] for s in df["true_state"]], dtype=np.int64)

    seq_inputs: Dict[str, List[np.ndarray]] = {m: [] for m in MODALITIES}
    seq_masks: List[np.ndarray] = []
    seq_labels: List[int] = []

    for s in starts:
        e = s + seq_len
        for mod in MODALITIES:
            seq_inputs[mod].append(mod_arrays[mod][s:e])
        seq_masks.append(valid_mat[s:e])
        seq_labels.append(int(labels_arr[e - 1]))

    tensor_inputs = {m: torch.from_numpy(np.stack(seq_inputs[m], axis=0)) for m in MODALITIES}
    tensor_masks = torch.from_numpy(np.stack(seq_masks, axis=0))
    tensor_labels = torch.from_numpy(np.array(seq_labels, dtype=np.int64))
    return tensor_inputs, tensor_masks, tensor_labels


def gaussian_nll(target: torch.Tensor, mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """Elementwise Gaussian negative log-likelihood."""
    return 0.5 * (math.log(2.0 * math.pi) + log_var + ((target - mu) ** 2) / torch.exp(log_var))


def train_fusion_model(
    df_train: pd.DataFrame,
    df_val: Optional[pd.DataFrame] = None,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 2e-3,
    seq_len: int = 20,
    dropout_prob: float = 0.30,
    use_modality_dropout: bool = True,
    use_reliability_weighting: bool = True,
    use_temporal: bool = True,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Tuple[SenseFusionNet, Dict[str, List[float]]]:
    """Train SenseFusionNet with modality dropout and masked reconstruction NLL."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    norm_stats = compute_norm_stats(df_train)
    seq_inputs, seq_masks, seq_labels = build_sequences(df_train, norm_stats, seq_len=seq_len, stride=2)

    model = SenseFusionNet(
        seq_len=seq_len,
        use_reliability_weighting=use_reliability_weighting,
        use_temporal=use_temporal,
    ).to(device)
    model.set_norm_stats(norm_stats)

    n_samples = len(seq_labels)
    dataset = TensorDataset(
        seq_inputs["camera"],
        seq_inputs["audio"],
        seq_inputs["vibration"],
        seq_inputs["temperature"],
        seq_masks,
        seq_labels,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: Dict[str, List[float]] = {"train_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for cam, aud, vib, tmp, msk, y in loader:
            cam, aud, vib, tmp = cam.to(device), aud.to(device), vib.to(device), tmp.to(device)
            msk, y = msk.to(device), y.to(device)
            bsz = y.size(0)

            orig_inputs = {"camera": cam, "audio": aud, "vibration": vib, "temperature": tmp}
            train_mask = msk.clone()
            train_rel = msk.clone()

            if use_modality_dropout:
                # Apply per-sample modality dropout (p=dropout_prob), always keeping >= 1 modality
                drop_draw = torch.from_numpy(
                    (rng.random((bsz, len(MODALITIES))) < dropout_prob).astype(np.float32)
                ).to(device)
                keep_mat = 1.0 - drop_draw
                # Ensure at least 1 observed modality per sample at the final step
                avail_after = (keep_mat * msk[:, -1, :]).sum(dim=1)
                zero_rows = avail_after < 1.0
                if zero_rows.any():
                    for r_idx in torch.where(zero_rows)[0].tolist():
                        avail_cols = torch.where(msk[r_idx, -1, :] > 0.5)[0]
                        chosen = avail_cols[int(rng.integers(0, len(avail_cols)))] if len(avail_cols) > 0 else 0
                        keep_mat[r_idx, chosen] = 1.0

                # Broadcast episode-level mask across recent half of sequence to simulate real outages
                drop_len = int(rng.integers(4, seq_len + 1))
                train_mask[:, -drop_len:, :] = train_mask[:, -drop_len:, :] * keep_mat.unsqueeze(1)
                train_rel[:, -drop_len:, :] = train_mask[:, -drop_len:, :]

                # Also inject partial degradation noise on 12% of samples so reliability weighting learns
                noisy_draw = (torch.rand(bsz, len(MODALITIES), device=device) < 0.12) & (train_mask[:, -1, :] > 0.5)
                for m_idx, mod in enumerate(MODALITIES):
                    if noisy_draw[:, m_idx].any():
                        rows = noisy_draw[:, m_idx]
                        orig_inputs[mod] = orig_inputs[mod].clone()
                        orig_inputs[mod][rows, -drop_len:, :] += torch.randn_like(orig_inputs[mod][rows, -drop_len:, :]) * 3.0
                        train_rel[rows, -drop_len:, m_idx] = 0.15

            masked_inputs = {
                mod: orig_inputs[mod] * train_mask[:, :, idx : idx + 1]
                for idx, mod in enumerate(MODALITIES)
            }

            out = model(masked_inputs, train_mask, train_rel)
            ce_loss = F.cross_entropy(out["logits"], y)

            # Reconstruction Gaussian NLL ONLY on features that were masked out AND truly available
            recon_loss = torch.tensor(0.0, device=device)
            recon_count = 0
            for idx, mod in enumerate(MODALITIES):
                was_avail = msk[:, -1, idx] > 0.5
                was_masked = train_mask[:, -1, idx] < 0.5
                target_sel = was_avail & was_masked
                if target_sel.any():
                    mu, log_var = out["recon"][mod]
                    target_val = orig_inputs[mod][target_sel, -1, :]
                    nll = gaussian_nll(target_val, mu[target_sel], log_var[target_sel]).mean()
                    recon_loss = recon_loss + nll
                    recon_count += 1

            loss = ce_loss + (0.45 * (recon_loss / max(1, recon_count)) if recon_count > 0 else 0.0)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            total_loss += float(loss.item()) * bsz
            preds = out["logits"].argmax(dim=-1)
            correct += int((preds == y).sum().item())
            total += bsz

        scheduler.step()
        history["train_loss"].append(total_loss / max(1, total))
        history["train_acc"].append(correct / max(1, total))

        if df_val is not None:
            val_metrics = evaluate_subsets(model, df_val, seq_len=seq_len, device=device)
            history["val_acc"].append(val_metrics["all_observed"]["accuracy"])

    return model, history


@torch.no_grad()
def evaluate_subsets(
    model: SenseFusionNet,
    df_eval: pd.DataFrame,
    seq_len: int = 20,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Dict[str, Any]]:
    """Evaluate classification accuracy and reconstruction RMSE across every missing-modality subset."""
    model.eval()
    norm_stats = {
        mod: (
            getattr(model, f"norm_mean_{mod}").cpu().numpy(),
            getattr(model, f"norm_std_{mod}").cpu().numpy(),
        )
        for mod in MODALITIES
    }
    seq_inputs, seq_masks, seq_labels = build_sequences(df_eval, norm_stats, seq_len=seq_len, stride=3)
    seq_inputs = {m: v.to(device) for m, v in seq_inputs.items()}
    seq_masks = seq_masks.to(device)
    seq_labels = seq_labels.to(device)

    subsets: List[Tuple[str, List[str]]] = [("all_observed", [])]
    for m in MODALITIES:
        subsets.append((f"missing_{m}", [m]))
    for i in range(len(MODALITIES)):
        for j in range(i + 1, len(MODALITIES)):
            subsets.append((f"missing_{MODALITIES[i]}_{MODALITIES[j]}", [MODALITIES[i], MODALITIES[j]]))
    # Also evaluate single-modality-only to prove non-triviality
    for m in MODALITIES:
        others = [o for o in MODALITIES if o != m]
        subsets.append((f"only_{m}", others))

    results: Dict[str, Dict[str, Any]] = {}
    for name, drop_mods in subsets:
        m_mask = seq_masks.clone()
        m_inputs = {m: seq_inputs[m].clone() for m in MODALITIES}
        for dm in drop_mods:
            idx = MODALITIES.index(dm)
            m_mask[:, :, idx] = 0.0
            m_inputs[dm][:, :, :] = 0.0

        out = model(m_inputs, m_mask, m_mask)
        preds = out["logits"].argmax(dim=-1)
        acc = float((preds == seq_labels).float().mean().item())

        recon_rmse: Dict[str, float] = {}
        for dm in drop_mods:
            mu_norm, lv_norm = out["recon"][dm]
            mu_phys, _ = model.denormalize(dm, mu_norm, lv_norm)
            mean_b, std_b = getattr(model, f"norm_mean_{dm}"), getattr(model, f"norm_std_{dm}")
            true_phys = seq_inputs[dm][:, -1, :] * std_b + mean_b
            # Standardized RMSE (in sigma units) + physical RMSE
            rmse_norm = float(torch.sqrt(torch.mean((mu_norm - seq_inputs[dm][:, -1, :]) ** 2)).item())
            rmse_phys = float(torch.sqrt(torch.mean((mu_phys - true_phys) ** 2)).item())
            recon_rmse[dm] = rmse_norm
            recon_rmse[f"{dm}_phys"] = rmse_phys

        results[name] = {
            "accuracy": acc,
            "dropped": drop_mods,
            "recon_rmse": recon_rmse,
        }
    return results


def save_checkpoint(
    model: SenseFusionNet,
    path: str | Path,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save SenseFusionNet weights, config, and calibration metadata."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": {
            "latent_dim": model.latent_dim,
            "gru_hidden": model.gru_hidden,
            "seq_len": model.seq_len,
            "dropout_p": model.dropout_p,
            "use_reliability_weighting": model.use_reliability_weighting,
            "use_temporal": model.use_temporal,
        },
        "extra": extra or {},
    }
    torch.save(payload, p)


def load_checkpoint(
    path: str | Path,
    device: torch.device = torch.device("cpu"),
) -> Tuple[SenseFusionNet, Dict[str, Any]]:
    """Load SenseFusionNet checkpoint from disk."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = payload["config"]
    model = SenseFusionNet(**cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("extra", {})


class ProvenanceGuard:
    """Enforces honesty boundaries: INFERRED never enters OBSERVED-only paths, and actions are gated."""

    @staticmethod
    def assert_observed(item: Any, context: str = "boundary") -> None:
        """Raise ProvenanceViolationError if any INFERRED data enters an OBSERVED-only boundary."""
        if isinstance(item, ModalityReading):
            if item.provenance == Provenance.INFERRED:
                raise ProvenanceViolationError(
                    f"ProvenanceGuard blocked INFERRED ModalityReading '{item.name}' at {context}."
                )
            return
        if isinstance(item, TaggedValue):
            if item.provenance != Provenance.OBSERVED:
                raise ProvenanceViolationError(
                    f"ProvenanceGuard requires OBSERVED TaggedValue at {context}, got {item.provenance.value}."
                )
            return
        if isinstance(item, dict):
            prov = item.get("provenance")
            if prov in (Provenance.INFERRED, Provenance.INFERRED.value):
                raise ProvenanceViolationError(
                    f"ProvenanceGuard blocked INFERRED dict payload at {context}."
                )

    @staticmethod
    def wrap_value(
        value: Any,
        provenance: Provenance,
        confidence: float,
        sources: List[str],
        lower: Any = None,
        upper: Any = None,
        timestamp: float = 0.0,
    ) -> TaggedValue:
        return TaggedValue(
            value=value,
            provenance=provenance,
            confidence=float(confidence),
            sources=list(sources),
            lower=lower,
            upper=upper,
            timestamp=float(timestamp),
        )

    @staticmethod
    def policy(action: str, fused: FusedState) -> Dict[str, Any]:
        """Evaluate whether a downstream operational action is permitted given current provenance."""
        observed_mods = [
            m
            for m, rec in fused.reconstructed.items()
            if rec.get("provenance") == Provenance.OBSERVED.value
        ]
        inferred_mods = [
            m
            for m, rec in fused.reconstructed.items()
            if rec.get("provenance") == Provenance.INFERRED.value
        ]
        max_prob = max(fused.state_probs.values()) if fused.state_probs else 0.0

        if action == "emergency_stop":
            # Critical physical actuation requires direct OBSERVED visual + vibration verification
            # and a confident non-UNCERTAIN diagnosis.
            has_core_observed = ("vibration" in observed_mods) and ("camera" in observed_mods)
            if fused.state_label == "UNCERTAIN":
                return {
                    "action": action,
                    "allowed": False,
                    "requires": Provenance.OBSERVED.value,
                    "reason": "LOCKED: system state is UNCERTAIN (high entropy); refusing autonomous emergency stop.",
                }
            if not has_core_observed:
                return {
                    "action": action,
                    "allowed": False,
                    "requires": Provenance.OBSERVED.value,
                    "reason": (
                        f"LOCKED: requires OBSERVED core sensors (currently inferred: {inferred_mods}). "
                        "Cannot execute hard shutdown on inferred values alone."
                    ),
                }
            return {
                "action": action,
                "allowed": True,
                "requires": Provenance.OBSERVED.value,
                "reason": f"UNLOCKED: verified by {len(observed_mods)} OBSERVED modalities ({observed_mods}).",
            }

        if action == "flag_for_inspection":
            if fused.state_label == "UNCERTAIN" or max_prob <= 0.70:
                return {
                    "action": action,
                    "allowed": False,
                    "requires": f"{Provenance.INFERRED.value} (conf > 0.70)",
                    "reason": f"LOCKED: confidence {max_prob:.2f} too low or state UNCERTAIN.",
                }
            return {
                "action": action,
                "allowed": True,
                "requires": f"{Provenance.INFERRED.value} (conf > 0.70)",
                "reason": (
                    f"ALLOWED: {fused.state_label} at {max_prob:.0%} confidence "
                    f"({len(observed_mods)} observed, {len(inferred_mods)} inferred)."
                ),
            }

        return {
            "action": action,
            "allowed": True,
            "requires": Provenance.UNAVAILABLE.value,
            "reason": "ALLOWED: telemetry logging accepts all provenance levels.",
        }
