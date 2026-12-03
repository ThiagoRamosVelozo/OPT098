# -*- coding: utf-8 -*-
"""Rede Neural Dual-Branch no Domínio da Frequência com Atenção DIAN (DB-AFDNet / FB-DB-AFDNet).

Implementa a Parte Neural do Thiago fundamentada em Yang et al. (2026)
("Dual-Branch Attention-Based Frequency Domain Network for Cross-Subject SSVEP-BCIs"),
otimizada com operações GEMM nativas (`nn.Linear` equivalentes a convoluções 1x1 sem overhead MKL-DNN
em CPU Windows):
1. Consome o tensor filtrado nas 3 sub-bandas Chebyshev Tipo I (`8–64`, `16–64`, `24–64 Hz`);
2. Aplica FFT com zero-padding (`n_fft = 1250`, resolução `0,2 Hz`, bins `40:320` = `8,0 a 63,8 Hz`),
   separando explicitamente **Parte Real** e **Parte Imaginária**;
3. Blocos **DIAN** (*Dual-branch Interactive Attention Network*):
   - `ChannelAttention`: atenção espacial por eletrodo que aprende a atenuar canais ruidosos;
   - `PSA`: atenção espectral multi-escala (pico harmônico exato vs. vizinhança local de ruído);
   - Decodificadores *Shared* e *Specific* com `SharedAndSpecificLoss`;
4. Validação **Cross-Subject LOSO** (*Leave-One-Subject-Out* estrita, sem vazamento do sujeito-alvo)
   comparando Antes x Depois da limpeza em `9`, `5` e `3` canais e extraindo os pesos de atenção `DIAN`.
"""

from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
torch.backends.mkldnn.enabled = False
torch.set_num_threads(1)


class ChannelAttention(nn.Module):
    """Atenção espacial por canal (DIAN) implementada via GEMM puro (`equiv. Conv1d 1x1`)."""

    def __init__(self, channel: int, reduction: int = 2) -> None:
        super().__init__()
        mid = max(1, channel // reduction)
        self.fc1 = nn.Linear(channel, mid, bias=False)
        self.fc2 = nn.Linear(mid, channel, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, F_bins)
        avg_c = x.mean(dim=-1)  # (B, C)
        att = F.softmax(self.fc2(F.relu(self.fc1(avg_c))), dim=-1).unsqueeze(-1)  # (B, C, 1)
        return x * att + x, att


class PSA(nn.Module):
    """Pyramid Split Attention multi-escala rápida sem overhead MKL-DNN.

    Combina escala fina (pico harmônico exato de `0,2 Hz`) e contraste de vizinhança (`kernel=5`,
    equivalente neural à Narrow-band SNR local), ponderados por Squeeze-and-Excitation + Softmax.
    """

    def __init__(self, channel: int = 16, reduction: int = 2) -> None:
        super().__init__()
        assert channel % 2 == 0
        half = channel // 2
        self.lin_sharp = nn.Linear(half, half)
        self.lin_ctx = nn.Linear(half, half)
        mid = max(2, channel // reduction)
        self.se1 = nn.Linear(channel, mid, bias=False)
        self.se2 = nn.Linear(mid, channel, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, C, F)
        b, c, f_bins = x.size()
        half = c // 2
        x1, x2 = x[:, :half, :], x[:, half:, :]

        # Ramo 1: resolução fina 1x1; Ramo 2: contraste multi-escala contra média de 5 bins vizinhos
        s1 = self.lin_sharp(x1.transpose(1, 2)).transpose(1, 2)
        local_bg = F.avg_pool1d(x2, kernel_size=5, stride=1, padding=2)
        s2 = self.lin_ctx((x2 - 0.5 * local_bg).transpose(1, 2)).transpose(1, 2)

        spc = torch.cat([s1, s2], dim=1)  # (B, C, F)
        se_vec = torch.sigmoid(self.se2(F.relu(self.se1(spc.mean(dim=-1)))))  # (B, C)
        att_s = F.softmax(se_vec.view(b, 2, half), dim=1).unsqueeze(-1)  # (B, 2, half, 1)
        out = (spc.view(b, 2, half, f_bins) * att_s).reshape(b, c, f_bins)
        return out, att_s


class DIANDecoder(nn.Module):
    """Decodificador de ramo espectral: Atenção Espacial por Canal + PSA Multi-escala + Shared/Specific."""

    def __init__(
        self,
        n_channels: int = 9,
        hidden_channels: int = 16,
        out_channels: int = 2,
        freq_bins: int = 280,
        dropout_rate: float = 0.25,
    ) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channel=n_channels, reduction=2)
        self.proj_in = nn.Linear(n_channels, hidden_channels)
        self.norm_in = nn.LayerNorm(hidden_channels)
        self.psa = PSA(channel=hidden_channels, reduction=2)
        self.drop = nn.Dropout(dropout_rate)

        half = hidden_channels // 2
        self.proj_shared = nn.Linear(half, out_channels)
        self.proj_spec = nn.Linear(half, out_channels)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (B, C, F)
        x, ch_att = self.channel_attention(x)
        h = self.drop(F.gelu(self.norm_in(self.proj_in(x.transpose(1, 2))))).transpose(1, 2)  # (B, H, F)
        h, psa_att = self.psa(h)
        h_sh, h_sp = torch.chunk(h, 2, dim=1)  # (B, H/2, F) cada
        sh = F.gelu(self.proj_shared(h_sh.transpose(1, 2)))  # (B, F, out_channels)
        sp = F.gelu(self.proj_spec(h_sp.transpose(1, 2)))    # (B, F, out_channels)
        return sh, sp, ch_att, psa_att


class DBAFDNetSingleBand(nn.Module):
    """Módulo DB-AFDNet para uma sub-banda: Ramos Parte Real + Parte Imaginária (Shared + Specific)."""

    def __init__(
        self,
        n_channels: int = 9,
        freq_bins: int = 280,
        hidden_channels: int = 16,
        out_channels: int = 2,
        dropout_rate: float = 0.25,
        num_classes: int = 40,
    ) -> None:
        super().__init__()
        kw = dict(
            n_channels=n_channels,
            hidden_channels=hidden_channels,
            out_channels=out_channels,
            freq_bins=freq_bins,
            dropout_rate=dropout_rate,
        )
        self.branch_real = DIANDecoder(**kw)
        self.branch_imag = DIANDecoder(**kw)

        flat_dim = 4 * out_channels * freq_bins
        mid_dim = 3 * num_classes
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(flat_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Linear(mid_dim, num_classes),
        )

    def forward(
        self,
        fft_real: torch.Tensor,
        fft_imag: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        sh_r, sp_r, ch_att_r, psa_r = self.branch_real(fft_real)
        sh_i, sp_i, ch_att_i, psa_i = self.branch_imag(fft_imag)
        logits = self.classifier(torch.cat([sh_r, sh_i, sp_r, sp_i], dim=-1))
        return logits, [sp_r, sh_r], [sp_i, sh_i], [ch_att_r, ch_att_i], [psa_r, psa_i]


class FBDBAFDNet(nn.Module):
    """FB-DB-AFDNet completa: funde `n_subbands` módulos DB-AFDNet via pesos aprendíveis por sub-banda."""

    def __init__(
        self,
        n_channels: int = 9,
        n_subbands: int = 3,
        freq_bins: int = 280,
        hidden_channels: int = 16,
        out_channels: int = 2,
        dropout_rate: float = 0.25,
        num_classes: int = 40,
    ) -> None:
        super().__init__()
        self.n_subbands = n_subbands
        self.branches = nn.ModuleList([
            DBAFDNetSingleBand(
                n_channels=n_channels,
                freq_bins=freq_bins,
                hidden_channels=hidden_channels,
                out_channels=out_channels,
                dropout_rate=dropout_rate,
                num_classes=num_classes,
            )
            for _ in range(n_subbands)
        ])
        if n_subbands > 1:
            priors = torch.tensor([math.pow(m, -1.25) + 0.25 for m in range(1, n_subbands + 1)], dtype=torch.float32)
            priors = priors / priors.sum()
            self.subband_weights = nn.Parameter(priors.view(1, n_subbands, 1))
        else:
            self.register_parameter("subband_weights", None)

    def forward(self, spec_ri: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor], List, List, List, List]:
        """Entrada `spec_ri`: `(B, n_subbands, 2, C, freq_bins)` onde eixo 2 = `[Real, Imag]`."""
        branch_logits, real_feats, imag_feats, ch_atts, psa_atts = [], [], [], [], []
        for sb_idx, branch in enumerate(self.branches):
            lg, rf, imf, ca, pa = branch(spec_ri[:, sb_idx, 0], spec_ri[:, sb_idx, 1])
            branch_logits.append(lg)
            real_feats.append(rf)
            imag_feats.append(imf)
            ch_atts.append(ca)
            psa_atts.append(pa)

        if self.subband_weights is not None:
            stacked = torch.stack(branch_logits, dim=1)  # (B, n_sb, num_classes)
            fused = torch.sum(stacked * self.subband_weights, dim=1)
        else:
            fused = branch_logits[0]
        return fused, branch_logits, real_feats, imag_feats, ch_atts, psa_atts


class SharedAndSpecificLoss(nn.Module):
    """Função de perda conjunta de Yang et al. (2026): Cross-Entropy + Sub-bandas + Similaridade DIAN + Ortogonalidade."""

    def __init__(self, label_smoothing: float = 0.05, w_sub: float = 0.25, w_sim: float = 0.15, w_orth: float = 0.15) -> None:
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.w_sub = w_sub
        self.w_sim = w_sim
        self.w_orth = w_orth

    @staticmethod
    def _orth_loss(spec: torch.Tensor, shared: torch.Tensor) -> torch.Tensor:
        s1 = F.normalize(torch.sigmoid(spec.flatten(1)), p=2, dim=1)
        s2 = F.normalize(torch.sigmoid(shared.flatten(1)), p=2, dim=1)
        return torch.mean(torch.abs(torch.sum(s1 * s2, dim=1)))

    def forward(self, model_out: Tuple, targets: torch.Tensor) -> torch.Tensor:
        logits, branch_logits, real_feats, imag_feats, ch_atts, psa_atts = model_out
        loss_cls = self.ce(logits, targets)
        if len(branch_logits) > 1:
            loss_sub = sum(self.ce(bl, targets) for bl in branch_logits) / len(branch_logits)
            loss_cls = loss_cls + self.w_sub * loss_sub

        loss_sim = torch.tensor(0.0, device=logits.device)
        for ca, pa in zip(ch_atts, psa_atts):
            loss_sim = loss_sim + torch.mean((ca[0] - ca[1]) ** 2) + torch.mean((pa[0] - pa[1]) ** 2)

        loss_orth = torch.tensor(0.0, device=logits.device)
        for rf, imf in zip(real_feats, imag_feats):
            loss_orth = loss_orth + self._orth_loss(rf[0], rf[1]) + self._orth_loss(imf[0], imf[1])

        n_sb = max(1, len(real_feats))
        return loss_cls + self.w_sim * (loss_sim / n_sb) + self.w_orth * (loss_orth / n_sb)


def precompute_complex_spectrum(
    X_sb_uV: np.ndarray,
    n_fft: int = 1250,
    bin_start: int = 40,
    bin_end: int = 320,
) -> np.ndarray:
    """Converte `(N, n_subbands, C, T)` em tensor `(N, n_subbands, 2, C, 280)` (`[Real, Imag]`, `8.0-63.8 Hz`).

    Normaliza cada trial globalmente na matriz `(C, T)` da sub-banda para eliminar variações de
    impedância entre sujeitos no treino Cross-Subject LOSO **preservando a razão de potência entre
    canais**, permitindo que o `ChannelAttention` (DIAN) detecte e atenue canais ruidosos.
    """
    X_centered = X_sb_uV - np.mean(X_sb_uV, axis=-1, keepdims=True)
    global_std = np.std(X_centered, axis=(-2, -1), keepdims=True) + 1e-6
    X_norm = X_centered / global_std

    fft_c = np.fft.rfft(X_norm, n=n_fft, axis=-1)[:, :, :, bin_start:bin_end] * (2.0 / X_sb_uV.shape[-1])
    return np.stack([np.real(fft_c), np.imag(fft_c)], axis=2).astype(np.float32)


def _itr_wolpaw(M: int, P: float, T_sec: float) -> float:
    if P <= 1.0 / M or P <= 0.0:
        return 0.0
    if P >= 1.0:
        return float(60.0 * math.log2(M) / T_sec)
    return float(60.0 * (math.log2(M) + P * math.log2(P) + (1.0 - P) * np.log2((1.0 - P) / (M - 1))) / T_sec)


def run_loso_cross_subject(
    subject_spectra: Dict[int, np.ndarray],
    subject_labels: Dict[int, np.ndarray],
    epochs: int = 28,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    weight_decay: float = 1e-3,
    window_s: float = 2.0,
    gaze_shift_s: float = 0.55,
    seed: int = 42,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Executa avaliação Cross-Subject LOSO estrita (treino nos N-1 sujeitos, teste no sujeito inédito)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))

    subs = sorted(subject_spectra.keys())
    sample_arr = subject_spectra[subs[0]]
    _, n_sb, _, n_ch, freq_bins = sample_arr.shape
    num_classes = int(max(y.max() for y in subject_labels.values()) + 1)

    per_sub: Dict[int, Dict[str, float]] = {}
    att_accum: List[np.ndarray] = []

    for test_sub in subs:
        train_subs = [s for s in subs if s != test_sub]
        X_tr_all = np.concatenate([subject_spectra[s] for s in train_subs], axis=0)
        y_tr_all = np.concatenate([subject_labels[s] for s in train_subs], axis=0)

        rng = np.random.default_rng(seed + test_sub)
        perm = rng.permutation(len(y_tr_all))
        n_val = max(num_classes, int(0.10 * len(y_tr_all)))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        X_tr_t = torch.from_numpy(X_tr_all[tr_idx]).to(dev)
        y_tr_t = torch.from_numpy(y_tr_all[tr_idx].astype(np.int64)).to(dev)
        X_val_t = torch.from_numpy(X_tr_all[val_idx]).to(dev)
        y_val_t = torch.from_numpy(y_tr_all[val_idx].astype(np.int64)).to(dev)

        X_te_t = torch.from_numpy(subject_spectra[test_sub]).to(dev)
        y_te_np = subject_labels[test_sub].astype(np.int64)

        model = FBDBAFDNet(
            n_channels=n_ch,
            n_subbands=n_sb,
            freq_bins=freq_bins,
            hidden_channels=16,
            out_channels=2,
            dropout_rate=0.25,
            num_classes=num_classes,
        ).to(dev)
        criterion = SharedAndSpecificLoss(label_smoothing=0.05)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

        best_val_loss = float("inf")
        best_state = None
        n_train = X_tr_t.size(0)

        for _ in range(epochs):
            model.train()
            batch_perm = torch.randperm(n_train, device=dev)
            for b0 in range(0, n_train, batch_size):
                b_idx = batch_perm[b0 : b0 + batch_size]
                optimizer.zero_grad()
                out = model(X_tr_t[b_idx])
                loss = criterion(out, y_tr_t[b_idx])
                loss.backward()
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_out = model(X_val_t)
                v_loss = float(F.cross_entropy(val_out[0], y_val_t).item())
                if v_loss <= best_val_loss:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)

        model.eval()
        with torch.no_grad():
            te_logits, _, _, _, ch_atts, _ = model(X_te_t)
            preds = te_logits.argmax(dim=1).cpu().numpy()
            fold_att = torch.stack([
                0.5 * (ca[0] + ca[1]).mean(dim=0).squeeze(-1)
                for ca in ch_atts
            ], dim=0).mean(dim=0).cpu().numpy()
            att_accum.append(fold_att)

        acc = float(np.mean(preds == y_te_np))
        f1 = float(f1_score(y_te_np, preds, average="macro", zero_division=0))
        itr = _itr_wolpaw(num_classes, acc, window_s + gaze_shift_s)
        per_sub[test_sub] = {
            "acc_pct": acc * 100.0,
            "f1_pct": f1 * 100.0,
            "itr_bpm": itr,
        }
        print(f"    [fold LOSO S{test_sub:02d}, {n_sb}sb, {n_ch}ch] acc={acc*100:5.1f}% | ITR={itr:5.1f} bpm", flush=True)

    accs = np.array([per_sub[s]["acc_pct"] for s in subs], dtype=float)
    itrs = np.array([per_sub[s]["itr_bpm"] for s in subs], dtype=float)
    f1s = np.array([per_sub[s]["f1_pct"] for s in subs], dtype=float)
    mean_att = np.mean(np.stack(att_accum, axis=0), axis=0)

    return {
        "per_subject": per_sub,
        "mean_acc_pct": float(np.mean(accs)),
        "sem_acc_pct": float(np.std(accs, ddof=1) / math.sqrt(max(len(accs), 1))),
        "mean_f1_pct": float(np.mean(f1s)),
        "mean_itr_bpm": float(np.mean(itrs)),
        "channel_attention_weights": mean_att,
    }
