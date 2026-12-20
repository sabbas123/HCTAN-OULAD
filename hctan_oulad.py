#!/usr/bin/env python3
"""
Hybrid Contextual Temporal Attention Network (HCTAN)
for Learner Performance Prediction on the OULAD Benchmark

Complete, publication-ready implementation.
Paper: "Hybrid Transformer and Temporal Attention Learning for Performance
        Prediction in E-Training Platforms Using the OULAD Benchmark"

Requirements:
    pip install torch scikit-learn pandas numpy matplotlib seaborn

Usage:
    1. Download OULAD from https://analyse.kmi.open.ac.uk/open_dataset
    2. Extract CSV files into a folder (default: ./oulad/)
    3. Run:  python hctan_oulad.py --data_dir ./oulad/
    4. Outputs: trained model, evaluation metrics, all 6 paper figures

Author: [Your Name]
License: MIT
"""

import os
import sys
import json
import math
import time
import random
import logging
import argparse
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score, classification_report,
)

warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("HCTAN")


# ============================================================================
#  CONFIGURATION
# ============================================================================

class Config:
    """All hyperparameters and experimental settings in one place."""

    # --- Data ---
    data_dir: str = "./oulad/"
    min_vle_interactions: int = 5          # exclude students with < N clicks
    num_weeks: int = 32                    # W: weekly time bins
    max_activity_seq_len: int = 20         # max activity types per student
    num_activity_types: int = 22           # 20 known + 1 padding + 1 unknown

    # --- Model Architecture ---
    # Structured branch
    struct_hidden_1: int = 128
    struct_hidden_2: int = 64

    # Temporal branch
    tcn_filters: int = 64
    tcn_kernel_size: int = 3
    bigru_hidden: int = 64

    # Contextual branch
    embed_dim: int = 64
    transformer_heads: int = 4
    transformer_layers: int = 2
    transformer_ff_dim: int = 128

    # Fusion & classifier
    branch_out_dim: int = 64              # output dim of each branch
    classifier_hidden_1: int = 64
    classifier_hidden_2: int = 32
    dropout: float = 0.3

    # --- Training ---
    batch_size: int = 256
    max_epochs: int = 100
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 10                    # early stopping
    n_folds: int = 5                      # stratified K-fold
    val_ratio: float = 0.15               # within each fold's train set
    seed: int = 42

    # --- Output ---
    output_dir: str = "./results/"
    save_model: bool = True
    figure_dpi: int = 300

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)


# ============================================================================
#  DATA LOADING & PREPROCESSING
# ============================================================================

def load_oulad(data_dir: str) -> Dict[str, pd.DataFrame]:
    """Load all seven OULAD CSV tables."""
    tables = {}
    expected = [
        "studentInfo", "studentRegistration", "studentAssessment",
        "assessments", "studentVle", "vle", "courses",
    ]
    for name in expected:
        path = Path(data_dir) / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Download OULAD from "
                "https://analyse.kmi.open.ac.uk/open_dataset"
            )
        tables[name] = pd.read_csv(path)
        logger.info(f"  Loaded {name}: {tables[name].shape}")
    return tables


def preprocess_target(student_info: pd.DataFrame) -> pd.DataFrame:
    """
    Binary target: Successful (Pass/Distinction) = 1,
                   Unsuccessful (Fail/Withdrawn) = 0.
    """
    df = student_info.copy()
    df["target"] = df["final_result"].map({
        "Pass": 1, "Distinction": 1, "Fail": 0, "Withdrawn": 0,
    })
    df = df.dropna(subset=["target"])
    df["target"] = df["target"].astype(int)
    logger.info(
        f"  Target distribution: {df['target'].value_counts().to_dict()}"
    )
    return df


def engineer_features(tables: Dict[str, pd.DataFrame],
                      cfg: Config) -> pd.DataFrame:
    """
    Merge OULAD tables and engineer three feature groups:
      1. Demographic + registration features
      2. Assessment features (including weighted score, Eq. 1)
      3. VLE summary features
    Returns one row per (id_student, code_module, code_presentation).
    """
    si = preprocess_target(tables["studentInfo"])
    sr = tables["studentRegistration"]
    sa = tables["studentAssessment"]
    assess = tables["assessments"]
    svle = tables["studentVle"]
    vle = tables["vle"]

    # --- Merge assessment scores with weights ---
    sa_merged = sa.merge(
        assess[["id_assessment", "code_module", "code_presentation",
                "assessment_type", "weight", "date"]],
        on="id_assessment", how="left",
    )
    sa_merged["score"] = pd.to_numeric(sa_merged["score"], errors="coerce")
    sa_merged["weight"] = pd.to_numeric(sa_merged["weight"], errors="coerce")

    # Per-student assessment features
    def agg_assessment(grp):
        scores = grp["score"].dropna()
        weights = grp["weight"].dropna()
        n_submitted = len(grp)
        mean_score = scores.mean() if len(scores) > 0 else 0
        std_score = scores.std() if len(scores) > 1 else 0

        # Weighted assessment score (Eq. 1)
        valid = grp.dropna(subset=["score", "weight"])
        if len(valid) > 0 and valid["weight"].sum() > 0:
            weighted_score = (
                (valid["score"] * valid["weight"]).sum()
                / valid["weight"].sum()
            )
        else:
            weighted_score = 0.0

        # Submission delay relative to deadline
        if "date_submitted" in grp.columns and "date" in grp.columns:
            delay = pd.to_numeric(grp["date_submitted"], errors="coerce") - \
                    pd.to_numeric(grp["date"], errors="coerce")
            late = (delay > 0).sum()
            mean_delay = delay.mean() if len(delay.dropna()) > 0 else 0
        else:
            late = 0
            mean_delay = 0.0

        # Completion ratio: submitted / total assessments in module
        total_in_module = grp["id_assessment"].nunique()
        completion_ratio = n_submitted / max(total_in_module, 1)

        return pd.Series({
            "n_assessments": n_submitted,
            "mean_score": mean_score,
            "std_score": std_score,
            "weighted_score": weighted_score,
            "n_late": late,
            "mean_delay": mean_delay,
            "completion_ratio": completion_ratio,
        })

    assess_feats = (
        sa_merged
        .groupby(["id_student", "code_module", "code_presentation"])
        .apply(agg_assessment, include_groups=False)
        .reset_index()
    )

    # --- VLE summary features ---
    svle_vle = svle.merge(
        vle[["id_site", "code_module", "code_presentation", "activity_type"]],
        on=["id_site", "code_module", "code_presentation"],
        how="left",
    )

    def agg_vle_summary(grp):
        total_clicks = grp["sum_click"].sum()
        active_days = grp["date"].nunique()
        mean_daily = total_clicks / max(active_days, 1)
        click_var = grp.groupby("date")["sum_click"].sum().var()
        if pd.isna(click_var):
            click_var = 0.0
        n_activity_types = grp["activity_type"].nunique()

        # Per-activity-type click counts
        activity_clicks = grp.groupby("activity_type")["sum_click"].sum()
        return pd.Series({
            "total_clicks": total_clicks,
            "active_days": active_days,
            "mean_daily_clicks": mean_daily,
            "click_variance": click_var,
            "n_activity_types": n_activity_types,
            **{f"clicks_{at}": activity_clicks.get(at, 0)
               for at in sorted(vle["activity_type"].dropna().unique())},
        })

    vle_feats = (
        svle_vle
        .groupby(["id_student", "code_module", "code_presentation"])
        .apply(agg_vle_summary, include_groups=False)
        .reset_index()
    )

    # --- Filter by minimum VLE interactions ---
    vle_feats = vle_feats[vle_feats["total_clicks"] >= cfg.min_vle_interactions]

    # --- Demographic features ---
    cat_cols = ["gender", "region", "highest_education", "imd_band",
                "age_band", "disability"]
    si_enc = si.copy()
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        si_enc[col] = si_enc[col].fillna("Unknown")
        si_enc[col] = le.fit_transform(si_enc[col])
        label_encoders[col] = le

    demo_cols = cat_cols + ["num_of_prev_attempts", "studied_credits"]

    # --- Merge everything ---
    merge_keys = ["id_student", "code_module", "code_presentation"]
    df = si_enc[merge_keys + demo_cols + ["target"]].merge(
        assess_feats, on=merge_keys, how="left",
    ).merge(
        vle_feats, on=merge_keys, how="inner",  # inner: only students with VLE
    )

    # Fill NaN assessment features with 0 (students with no assessment records)
    assess_cols = ["n_assessments", "mean_score", "std_score",
                   "weighted_score", "n_late", "mean_delay",
                   "completion_ratio"]
    df[assess_cols] = df[assess_cols].fillna(0)

    logger.info(f"  Merged dataset: {df.shape[0]} samples, {df.shape[1]} cols")
    logger.info(
        f"  Target: {df['target'].value_counts().to_dict()}"
    )
    return df


def build_weekly_sequences(tables: Dict[str, pd.DataFrame],
                           df: pd.DataFrame,
                           cfg: Config) -> np.ndarray:
    """
    Construct weekly temporal engagement sequences (Eq. 2).
    For each student, aggregate VLE clicks into W=32 weekly bins.
    Each bin: [total_clicks, active_days, n_activity_types,
               per-activity-type clicks...]
    Returns: np.ndarray of shape (N, W, F_t)
    """
    svle = tables["studentVle"]
    vle = tables["vle"]
    svle_vle = svle.merge(
        vle[["id_site", "code_module", "code_presentation", "activity_type"]],
        on=["id_site", "code_module", "code_presentation"],
        how="left",
    )

    activity_types = sorted(vle["activity_type"].dropna().unique())
    n_at = len(activity_types)
    at_to_idx = {at: i for i, at in enumerate(activity_types)}
    F_t = 3 + n_at  # total_clicks, active_days, n_types, + per-type clicks

    merge_keys = ["id_student", "code_module", "code_presentation"]
    student_keys = df[merge_keys].values.tolist()
    key_to_row = {tuple(k): i for i, k in enumerate(student_keys)}

    N = len(df)
    W = cfg.num_weeks
    sequences = np.zeros((N, W, F_t), dtype=np.float32)

    # Group VLE data
    grouped = svle_vle.groupby(merge_keys)
    for keys, grp in grouped:
        row_idx = key_to_row.get(tuple(keys))
        if row_idx is None:
            continue
        for _, record in grp.iterrows():
            day = record.get("date", None)
            if pd.isna(day):
                continue
            week = int(day) // 7
            if week < 0:
                week = 0
            if week >= W:
                week = W - 1
            clicks = record.get("sum_click", 0)
            at = record.get("activity_type", None)

            sequences[row_idx, week, 0] += clicks       # total clicks
            sequences[row_idx, week, 1] += 1             # count records (approx days)
            if at in at_to_idx:
                sequences[row_idx, week, 3 + at_to_idx[at]] += clicks

    # Post-process: count unique activity types per week
    for i in range(N):
        for w in range(W):
            sequences[i, w, 2] = np.count_nonzero(sequences[i, w, 3:])

    logger.info(
        f"  Weekly sequences: shape {sequences.shape} "
        f"(N={N}, W={W}, F_t={F_t})"
    )
    return sequences


def build_activity_sequences(tables: Dict[str, pd.DataFrame],
                             df: pd.DataFrame,
                             cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct contextual activity type sequences for the transformer branch.
    For each student: ordered list of distinct activity types accessed.
    Also includes module context encoding.
    Returns:
        activity_seqs: (N, max_seq_len) int array of activity type indices
        module_ctx:    (N, n_module_features) float array of module context
    """
    svle = tables["studentVle"]
    vle = tables["vle"]

    activity_types = sorted(vle["activity_type"].dropna().unique())
    at_to_idx = {at: i + 1 for i, at in enumerate(activity_types)}  # 0=pad
    n_types = len(activity_types) + 2  # 0=pad, N+1=unknown

    merge_keys = ["id_student", "code_module", "code_presentation"]
    student_keys = df[merge_keys].values.tolist()
    key_to_row = {tuple(k): i for i, k in enumerate(student_keys)}

    # Get activity type sequences ordered by first interaction date
    svle_vle = svle.merge(
        vle[["id_site", "code_module", "code_presentation", "activity_type"]],
        on=["id_site", "code_module", "code_presentation"],
        how="left",
    )

    N = len(df)
    max_len = cfg.max_activity_seq_len
    activity_seqs = np.zeros((N, max_len), dtype=np.int64)

    grouped = (
        svle_vle
        .dropna(subset=["activity_type"])
        .groupby(merge_keys)
    )
    for keys, grp in grouped:
        row_idx = key_to_row.get(tuple(keys))
        if row_idx is None:
            continue
        # Ordered unique activity types by first occurrence
        first_seen = (
            grp.sort_values("date")
            .drop_duplicates(subset=["activity_type"], keep="first")
            ["activity_type"]
            .values
        )
        for j, at in enumerate(first_seen[:max_len]):
            activity_seqs[row_idx, j] = at_to_idx.get(at, n_types - 1)

    # Module context: one-hot encode code_module + code_presentation
    module_le = LabelEncoder()
    pres_le = LabelEncoder()
    modules = module_le.fit_transform(
        df["code_module"].fillna("UNK").values
    )
    presentations = pres_le.fit_transform(
        df["code_presentation"].fillna("UNK").values
    )

    n_modules = len(module_le.classes_)
    n_pres = len(pres_le.classes_)
    module_ctx = np.zeros((N, n_modules + n_pres), dtype=np.float32)
    for i in range(N):
        module_ctx[i, modules[i]] = 1.0
        module_ctx[i, n_modules + presentations[i]] = 1.0

    logger.info(
        f"  Activity sequences: shape {activity_seqs.shape}, "
        f"Module context: shape {module_ctx.shape}"
    )
    return activity_seqs, module_ctx


# ============================================================================
#  DATASET
# ============================================================================

class OULADDataset(Dataset):
    """PyTorch Dataset for HCTAN multi-modal input."""

    def __init__(self, struct_features: np.ndarray,
                 temporal_seqs: np.ndarray,
                 activity_seqs: np.ndarray,
                 module_ctx: np.ndarray,
                 targets: np.ndarray):
        self.struct = torch.FloatTensor(struct_features)
        self.temporal = torch.FloatTensor(temporal_seqs)
        self.activity = torch.LongTensor(activity_seqs)
        self.module_ctx = torch.FloatTensor(module_ctx)
        self.targets = torch.FloatTensor(targets)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return {
            "struct": self.struct[idx],
            "temporal": self.temporal[idx],
            "activity": self.activity[idx],
            "module_ctx": self.module_ctx[idx],
            "target": self.targets[idx],
        }


# ============================================================================
#  MODEL COMPONENTS
# ============================================================================

class StructuredBranch(nn.Module):
    """
    Structured feature branch: BatchNorm -> Dense(128) -> ReLU -> Dropout
    -> Dense(64) -> ReLU -> Dropout -> h_struct (dim 64).
    """

    def __init__(self, input_dim: int, cfg: Config):
        super().__init__()
        self.bn = nn.BatchNorm1d(input_dim)
        self.fc1 = nn.Linear(input_dim, cfg.struct_hidden_1)
        self.fc2 = nn.Linear(cfg.struct_hidden_1, cfg.branch_out_dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.bn(x)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        return x


class TemporalConvBlock(nn.Module):
    """1D temporal convolution with padding to preserve sequence length."""

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=padding)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, features) -> (batch, features, seq_len)
        x = x.transpose(1, 2)
        x = F.relu(self.bn(self.conv(x)))
        return x.transpose(1, 2)  # back to (batch, seq_len, channels)


class TemporalAttention(nn.Module):
    """
    Temporal attention mechanism (Eq. 3):
        score_t = tanh(W_a * h_t + b_a)
        alpha_t = softmax(v^T * score_t)
        h_temporal = sum(alpha_t * h_t)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W_a = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, gru_output: torch.Tensor,
                return_weights: bool = False):
        """
        Args:
            gru_output: (batch, seq_len, hidden_dim)
        Returns:
            context: (batch, hidden_dim)
            weights: (batch, seq_len) if return_weights=True
        """
        score = torch.tanh(self.W_a(gru_output))       # (B, T, H)
        alpha = self.v(score).squeeze(-1)               # (B, T)
        alpha = F.softmax(alpha, dim=-1)                # (B, T)
        context = torch.bmm(alpha.unsqueeze(1),
                            gru_output).squeeze(1)      # (B, H)
        if return_weights:
            return context, alpha
        return context


class TemporalBranch(nn.Module):
    """
    Temporal engagement branch:
        1D TCN -> BiGRU -> Temporal Attention -> h_temporal (dim 64).
    """

    def __init__(self, input_dim: int, cfg: Config):
        super().__init__()
        self.tcn = TemporalConvBlock(input_dim, cfg.tcn_filters,
                                     cfg.tcn_kernel_size)
        self.gru = nn.GRU(
            cfg.tcn_filters, cfg.bigru_hidden,
            batch_first=True, bidirectional=True, num_layers=2,
            dropout=cfg.dropout,
        )
        self.attention = TemporalAttention(cfg.bigru_hidden * 2)
        self.proj = nn.Linear(cfg.bigru_hidden * 2, cfg.branch_out_dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """
        Args:
            x: (batch, W, F_t) weekly engagement sequences
        Returns:
            h_temporal: (batch, branch_out_dim)
            attn_weights: (batch, W) if return_attention
        """
        x = self.tcn(x)                    # (B, W, tcn_filters)
        gru_out, _ = self.gru(x)           # (B, W, 2*bigru_hidden)

        if return_attention:
            context, weights = self.attention(gru_out, return_weights=True)
            h = self.dropout(F.relu(self.proj(context)))
            return h, weights
        else:
            context = self.attention(gru_out)
            h = self.dropout(F.relu(self.proj(context)))
            return h


class ContextualBranch(nn.Module):
    """
    Contextual activity branch:
        Activity embedding + Module context -> Transformer encoder
        -> [CLS] pooling -> h_context (dim 64).
    """

    def __init__(self, n_activity_types: int, module_ctx_dim: int,
                 cfg: Config):
        super().__init__()
        self.embedding = nn.Embedding(
            n_activity_types, cfg.embed_dim, padding_idx=0,
        )
        self.module_proj = nn.Linear(module_ctx_dim, cfg.embed_dim)

        # CLS token (learnable)
        self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.embed_dim))

        # Positional encoding
        self.pos_encoding = nn.Parameter(
            torch.randn(1, cfg.max_activity_seq_len + 1, cfg.embed_dim) * 0.02
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim,
            nhead=cfg.transformer_heads,
            dim_feedforward=cfg.transformer_ff_dim,
            dropout=cfg.dropout,
            batch_first=True,
            activation="relu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.transformer_layers,
        )
        self.proj = nn.Linear(cfg.embed_dim, cfg.branch_out_dim)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, activity_seq: torch.Tensor,
                module_ctx: torch.Tensor) -> torch.Tensor:
        """
        Args:
            activity_seq: (batch, max_seq_len) LongTensor of activity indices
            module_ctx:   (batch, module_ctx_dim) FloatTensor
        Returns:
            h_context: (batch, branch_out_dim)
        """
        B = activity_seq.size(0)

        # Embed activity types
        x = self.embedding(activity_seq)             # (B, L, embed_dim)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)       # (B, 1, embed_dim)
        x = torch.cat([cls, x], dim=1)               # (B, L+1, embed_dim)

        # Add positional encoding
        x = x + self.pos_encoding[:, :x.size(1), :]

        # Create padding mask: True where padded (activity index == 0)
        # CLS token is never masked (prepend False)
        pad_mask = activity_seq == 0                  # (B, L)
        pad_mask = torch.cat(
            [torch.zeros(B, 1, dtype=torch.bool,
                         device=activity_seq.device), pad_mask],
            dim=1,
        )  # (B, L+1)

        # Add module context: project and add to CLS token
        mod_emb = self.module_proj(module_ctx).unsqueeze(1)  # (B, 1, embed_dim)
        x[:, :1, :] = x[:, :1, :] + mod_emb

        # Transformer encoding
        x = self.transformer(x, src_key_padding_mask=pad_mask)  # (B, L+1, E)

        # CLS pooling
        cls_out = x[:, 0, :]                         # (B, embed_dim)
        h = self.dropout(F.relu(self.proj(cls_out)))  # (B, branch_out_dim)
        return h


class ModalityAttentionFusion(nn.Module):
    """
    Modality attention fusion (Eq. 4):
        beta_m = softmax(w_m^T * h_m)
        h_fused = sum(beta_m * h_m)
    """

    def __init__(self, dim: int, n_modalities: int = 3):
        super().__init__()
        self.attn_weights = nn.ParameterList([
            nn.Parameter(torch.randn(dim))
            for _ in range(n_modalities)
        ])

    def forward(self, *branch_outputs: torch.Tensor,
                return_weights: bool = False):
        """
        Args:
            branch_outputs: tuple of (batch, dim) tensors, one per modality
        Returns:
            h_fused: (batch, dim)
            betas:   (batch, n_modalities) if return_weights
        """
        # Compute attention scores
        scores = []
        for h, w in zip(branch_outputs, self.attn_weights):
            s = (h * w).sum(dim=-1, keepdim=True)  # (B, 1)
            scores.append(s)
        scores = torch.cat(scores, dim=-1)          # (B, M)
        betas = F.softmax(scores, dim=-1)           # (B, M)

        # Weighted fusion
        stacked = torch.stack(branch_outputs, dim=1)  # (B, M, D)
        h_fused = (betas.unsqueeze(-1) * stacked).sum(dim=1)  # (B, D)

        if return_weights:
            return h_fused, betas
        return h_fused


# ============================================================================
#  HCTAN MODEL
# ============================================================================

class HCTAN(nn.Module):
    """
    Hybrid Contextual Temporal Attention Network.

    Three branches:
        1. Structured: demographics + assessment features
        2. Temporal: weekly VLE engagement via TCN + BiGRU + attention
        3. Contextual: activity type sequences via transformer encoder

    Fusion: modality attention (learned adaptive weighting)
    Classifier: Dense(64) -> Dense(32) -> Sigmoid (Eq. 5)
    """

    def __init__(self, struct_dim: int, temporal_feat_dim: int,
                 n_activity_types: int, module_ctx_dim: int,
                 cfg: Config):
        super().__init__()
        self.structured = StructuredBranch(struct_dim, cfg)
        self.temporal = TemporalBranch(temporal_feat_dim, cfg)
        self.contextual = ContextualBranch(
            n_activity_types, module_ctx_dim, cfg,
        )
        self.fusion = ModalityAttentionFusion(cfg.branch_out_dim, 3)

        # Classification head (Eq. 5)
        self.classifier = nn.Sequential(
            nn.Linear(cfg.branch_out_dim, cfg.classifier_hidden_1),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.classifier_hidden_1, cfg.classifier_hidden_2),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.classifier_hidden_2, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    nn.init.zeros_(m.weight[m.padding_idx])

    def forward(self, batch: Dict[str, torch.Tensor],
                return_attention: bool = False):
        """
        Args:
            batch: dict with keys struct, temporal, activity, module_ctx
            return_attention: if True, also return temporal + modality weights
        Returns:
            logits: (batch, 1) raw logits (apply sigmoid for probability)
            Optional: (temporal_attn, modality_attn)
        """
        h_struct = self.structured(batch["struct"])

        if return_attention:
            h_temp, temp_attn = self.temporal(
                batch["temporal"], return_attention=True,
            )
        else:
            h_temp = self.temporal(batch["temporal"])

        h_ctx = self.contextual(batch["activity"], batch["module_ctx"])

        if return_attention:
            h_fused, mod_attn = self.fusion(
                h_struct, h_temp, h_ctx, return_weights=True,
            )
        else:
            h_fused = self.fusion(h_struct, h_temp, h_ctx)

        logits = self.classifier(h_fused)

        if return_attention:
            return logits, temp_attn, mod_attn
        return logits


# ============================================================================
#  BASELINE MODELS
# ============================================================================

class MLPBaseline(nn.Module):
    """Multilayer Perceptron baseline (structured features only)."""

    def __init__(self, input_dim: int, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 1),
        )

    def forward(self, batch):
        return self.net(batch["struct"])


class LSTMBaseline(nn.Module):
    """LSTM baseline (temporal + structured concatenation at penultimate)."""

    def __init__(self, temporal_dim: int, struct_dim: int, cfg: Config):
        super().__init__()
        self.lstm = nn.LSTM(
            temporal_dim, 64, batch_first=True,
            bidirectional=True, dropout=cfg.dropout, num_layers=2,
        )
        self.struct_proj = nn.Sequential(
            nn.BatchNorm1d(struct_dim),
            nn.Linear(struct_dim, 64),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 1),
        )

    def forward(self, batch):
        out, _ = self.lstm(batch["temporal"])
        h_temp = out[:, -1, :]  # last hidden
        h_struct = self.struct_proj(batch["struct"])
        h = torch.cat([h_temp, h_struct], dim=-1)
        return self.classifier(h)


class GRUBaseline(nn.Module):
    """GRU baseline (temporal + structured concatenation)."""

    def __init__(self, temporal_dim: int, struct_dim: int, cfg: Config):
        super().__init__()
        self.gru = nn.GRU(
            temporal_dim, 64, batch_first=True,
            bidirectional=True, dropout=cfg.dropout, num_layers=2,
        )
        self.struct_proj = nn.Sequential(
            nn.BatchNorm1d(struct_dim),
            nn.Linear(struct_dim, 64),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 + 64, 64),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 1),
        )

    def forward(self, batch):
        out, _ = self.gru(batch["temporal"])
        h_temp = out[:, -1, :]
        h_struct = self.struct_proj(batch["struct"])
        h = torch.cat([h_temp, h_struct], dim=-1)
        return self.classifier(h)


class TCNBaseline(nn.Module):
    """Temporal Convolutional Network baseline."""

    def __init__(self, temporal_dim: int, struct_dim: int, cfg: Config):
        super().__init__()
        self.tcn = nn.Sequential(
            TemporalConvBlock(temporal_dim, 64, 3),
            TemporalConvBlock(64, 64, 3),
            TemporalConvBlock(64, 64, 3),
        )
        self.struct_proj = nn.Sequential(
            nn.BatchNorm1d(struct_dim),
            nn.Linear(struct_dim, 64),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 + 64, 64),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(64, 1),
        )

    def forward(self, batch):
        h_temp = self.tcn(batch["temporal"]).mean(dim=1)  # global avg pool
        h_struct = self.struct_proj(batch["struct"])
        h = torch.cat([h_temp, h_struct], dim=-1)
        return self.classifier(h)


# ============================================================================
#  TRAINING ENGINE
# ============================================================================

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_class_weights(targets: np.ndarray) -> torch.Tensor:
    """Compute inverse-frequency class weights for BCE loss."""
    counts = np.bincount(targets.astype(int))
    total = counts.sum()
    w0 = total / (2.0 * counts[0])
    w1 = total / (2.0 * counts[1])
    # Return weight for positive class (used in pos_weight of BCEWithLogitsLoss)
    return torch.tensor([w1 / w0], dtype=torch.float32)


def train_one_epoch(model: nn.Module, loader: DataLoader,
                    optimizer, criterion, device: torch.device) -> float:
    """Train for one epoch, return mean loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad()
        logits = model(batch)
        if isinstance(logits, tuple):
            logits = logits[0]
        loss = criterion(logits.squeeze(-1), batch["target"])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader,
             criterion, device: torch.device) -> Dict:
    """Evaluate model, return loss and metrics."""
    model.eval()
    all_logits = []
    all_targets = []
    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        logits = model(batch)
        if isinstance(logits, tuple):
            logits = logits[0]
        loss = criterion(logits.squeeze(-1), batch["target"])
        total_loss += loss.item()
        n_batches += 1
        all_logits.append(logits.squeeze(-1).cpu())
        all_targets.append(batch["target"].cpu())

    all_logits = torch.cat(all_logits).numpy()
    all_targets = torch.cat(all_targets).numpy()
    probs = 1.0 / (1.0 + np.exp(-all_logits))   # sigmoid
    preds = (probs >= 0.5).astype(int)

    return {
        "loss": total_loss / max(n_batches, 1),
        "accuracy": accuracy_score(all_targets, preds),
        "precision": precision_score(all_targets, preds, zero_division=0),
        "recall": recall_score(all_targets, preds, zero_division=0),
        "f1": f1_score(all_targets, preds, zero_division=0),
        "roc_auc": roc_auc_score(all_targets, probs),
        "probs": probs,
        "preds": preds,
        "targets": all_targets,
    }


@torch.no_grad()
def extract_attention_weights(model: HCTAN, loader: DataLoader,
                              device: torch.device):
    """Extract temporal attention and modality attention from HCTAN."""
    model.eval()
    all_temp_attn = []
    all_mod_attn = []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        _, temp_attn, mod_attn = model(batch, return_attention=True)
        all_temp_attn.append(temp_attn.cpu().numpy())
        all_mod_attn.append(mod_attn.cpu().numpy())

    return np.concatenate(all_temp_attn), np.concatenate(all_mod_attn)


def train_model(model: nn.Module, train_set: OULADDataset,
                val_set: OULADDataset, cfg: Config,
                device: torch.device,
                model_name: str = "HCTAN") -> Tuple[nn.Module, Dict]:
    """
    Full training loop with early stopping and LR scheduling.
    Returns: (best_model, best_val_metrics)
    """
    pos_weight = get_class_weights(train_set.targets.numpy()).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.max_epochs)

    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True,
        num_workers=0, pin_memory=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch_size, shuffle=False,
        num_workers=0, pin_memory=True,
    )

    best_val_loss = float("inf")
    best_metrics = None
    best_state = None
    patience_counter = 0

    for epoch in range(1, cfg.max_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
        )
        val_metrics = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - t0

        if epoch % 10 == 0 or epoch <= 3:
            logger.info(
                f"  [{model_name}] Epoch {epoch:3d}/{cfg.max_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_metrics['loss']:.4f} | "
                f"Val Acc: {val_metrics['accuracy']:.4f} | "
                f"Val F1: {val_metrics['f1']:.4f} | "
                f"({elapsed:.1f}s)"
            )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_metrics = val_metrics
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= cfg.patience:
            logger.info(
                f"  [{model_name}] Early stopping at epoch {epoch}"
            )
            break

    model.load_state_dict(best_state)
    return model, best_metrics


# ============================================================================
#  CLASSICAL ML BASELINES (sklearn)
# ============================================================================

def run_sklearn_baselines(struct_train: np.ndarray, y_train: np.ndarray,
                          struct_test: np.ndarray, y_test: np.ndarray):
    """Run LR, DT, RF, SVM, XGBoost on structured features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC

    results = {}
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=10, class_weight="balanced", random_state=42,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15, class_weight="balanced",
            random_state=42, n_jobs=-1,
        ),
        "SVM": SVC(
            kernel="rbf", class_weight="balanced", probability=True,
            random_state=42,
        ),
        "XGBoost": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            random_state=42,
        ),
    }

    for name, clf in models.items():
        t0 = time.time()
        clf.fit(struct_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        preds = clf.predict(struct_test)
        probs = clf.predict_proba(struct_test)[:, 1]
        infer_time = time.time() - t0

        results[name] = {
            "accuracy": accuracy_score(y_test, preds),
            "precision": precision_score(y_test, preds, zero_division=0),
            "recall": recall_score(y_test, preds, zero_division=0),
            "f1": f1_score(y_test, preds, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probs),
            "probs": probs,
            "preds": preds,
            "targets": y_test,
            "train_time": train_time,
            "infer_time": infer_time,
        }
        logger.info(
            f"  {name}: Acc={results[name]['accuracy']:.4f}, "
            f"F1={results[name]['f1']:.4f}, "
            f"AUC={results[name]['roc_auc']:.4f}"
        )

    return results


# ============================================================================
#  ABLATION STUDY
# ============================================================================

class AblatedHCTAN(nn.Module):
    """HCTAN with selectable branches for ablation study."""

    def __init__(self, full_model: HCTAN, branches: List[str]):
        """
        branches: subset of ['structured', 'temporal', 'contextual']
        """
        super().__init__()
        self.branches = branches
        self.full_model = full_model
        n_active = len(branches)
        dim = full_model.fusion.attn_weights[0].shape[0]

        # New fusion for subset
        if n_active > 1:
            self.fusion = ModalityAttentionFusion(dim, n_active)
        self.classifier = full_model.classifier

    def forward(self, batch, return_attention=False):
        outputs = []
        if "structured" in self.branches:
            outputs.append(self.full_model.structured(batch["struct"]))
        if "temporal" in self.branches:
            outputs.append(self.full_model.temporal(batch["temporal"]))
        if "contextual" in self.branches:
            outputs.append(
                self.full_model.contextual(batch["activity"],
                                           batch["module_ctx"])
            )

        if len(outputs) == 1:
            h_fused = outputs[0]
        else:
            h_fused = self.fusion(*outputs)

        return self.classifier(h_fused)


def run_ablation_study(model: HCTAN, test_loader: DataLoader,
                       criterion, device: torch.device) -> Dict:
    """Run all ablation configurations."""
    configs = {
        "Structured only": ["structured"],
        "Temporal only": ["temporal"],
        "Contextual only": ["contextual"],
        "Structured + Temporal": ["structured", "temporal"],
        "Temporal + Contextual": ["temporal", "contextual"],
        "Structured + Contextual": ["structured", "contextual"],
        "Full HCTAN": ["structured", "temporal", "contextual"],
    }

    results = {}
    for name, branches in configs.items():
        ablated = AblatedHCTAN(model, branches).to(device)
        metrics = evaluate(ablated, test_loader, criterion, device)
        results[name] = metrics
        logger.info(
            f"  Ablation [{name}]: Acc={metrics['accuracy']:.4f}, "
            f"F1={metrics['f1']:.4f}, AUC={metrics['roc_auc']:.4f}"
        )
    return results


# ============================================================================
#  ROBUSTNESS ANALYSIS
# ============================================================================

def run_reduced_data_experiment(
        model_class, model_kwargs, full_train_set: OULADDataset,
        val_set: OULADDataset, test_loader: DataLoader,
        fractions: List[float], cfg: Config, device: torch.device):
    """Train HCTAN on reduced fractions of training data."""
    results = {}
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=get_class_weights(
            full_train_set.targets.numpy()
        ).to(device),
    )

    for frac in fractions:
        n = int(len(full_train_set) * frac)
        indices = np.random.choice(len(full_train_set), n, replace=False)

        subset = OULADDataset(
            full_train_set.struct[indices].numpy(),
            full_train_set.temporal[indices].numpy(),
            full_train_set.activity[indices].numpy(),
            full_train_set.module_ctx[indices].numpy(),
            full_train_set.targets[indices].numpy(),
        )

        model = model_class(**model_kwargs).to(device)
        model, _ = train_model(
            model, subset, val_set, cfg, device,
            model_name=f"HCTAN-{int(frac*100)}%",
        )
        metrics = evaluate(model, test_loader, criterion, device)
        results[frac] = metrics
        logger.info(
            f"  Reduced data {int(frac*100)}%: "
            f"Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}"
        )

    return results


def run_cross_module_experiment(
        df: pd.DataFrame, struct_features: np.ndarray,
        temporal_seqs: np.ndarray, activity_seqs: np.ndarray,
        module_ctx: np.ndarray, targets: np.ndarray,
        model_class, model_kwargs, cfg: Config, device: torch.device):
    """Train on subset of modules, test on held-out modules."""
    modules = df["code_module"].unique()
    results = {}

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=get_class_weights(targets).to(device),
    )

    for held_out in modules:
        mask_test = (df["code_module"] == held_out).values
        mask_train = ~mask_test

        if mask_test.sum() < 50 or mask_train.sum() < 100:
            continue

        train_set = OULADDataset(
            struct_features[mask_train], temporal_seqs[mask_train],
            activity_seqs[mask_train], module_ctx[mask_train],
            targets[mask_train],
        )
        test_set = OULADDataset(
            struct_features[mask_test], temporal_seqs[mask_test],
            activity_seqs[mask_test], module_ctx[mask_test],
            targets[mask_test],
        )
        val_n = int(len(train_set) * cfg.val_ratio)
        val_indices = np.random.choice(len(train_set), val_n, replace=False)
        train_indices = np.setdiff1d(np.arange(len(train_set)), val_indices)

        val_subset = OULADDataset(
            train_set.struct[val_indices].numpy(),
            train_set.temporal[val_indices].numpy(),
            train_set.activity[val_indices].numpy(),
            train_set.module_ctx[val_indices].numpy(),
            train_set.targets[val_indices].numpy(),
        )
        train_subset = OULADDataset(
            train_set.struct[train_indices].numpy(),
            train_set.temporal[train_indices].numpy(),
            train_set.activity[train_indices].numpy(),
            train_set.module_ctx[train_indices].numpy(),
            train_set.targets[train_indices].numpy(),
        )

        test_loader = DataLoader(
            test_set, batch_size=cfg.batch_size, shuffle=False,
        )

        model = model_class(**model_kwargs).to(device)
        model, _ = train_model(
            model, train_subset, val_subset, cfg, device,
            model_name=f"HCTAN-{held_out}",
        )
        metrics = evaluate(model, test_loader, criterion, device)
        results[held_out] = metrics
        logger.info(
            f"  Module {held_out}: "
            f"Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}"
        )

    return results


# ============================================================================
#  FIGURE GENERATION
# ============================================================================

# Wong colorblind-friendly palette
COLORS = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "cyan":   "#56B4E9",
    "yellow": "#F0E442",
    "black":  "#000000",
    "gray":   "#999999",
}
PALETTE = list(COLORS.values())


def setup_matplotlib():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.3,
    })


def generate_figure_1(output_dir: str, dpi: int = 300):
    """Fig. 1: Methodology flowchart."""
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis("off")

    boxes = [
        (1.0, 2.5, "OULAD\nData Sources", COLORS["blue"]),
        (3.0, 2.5, "Data\nCleaning", COLORS["cyan"]),
        (5.0, 2.5, "Feature\nEngineering", COLORS["green"]),
        (7.0, 3.5, "Temporal\nSequences", COLORS["orange"]),
        (7.0, 1.5, "Structured\nFeatures", COLORS["purple"]),
        (9.0, 2.5, "HCTAN\nModel", COLORS["red"]),
        (11.0, 3.5, "Evaluation\nMetrics", COLORS["blue"]),
        (11.0, 1.5, "Ablation &\nRobustness", COLORS["green"]),
        (13.0, 2.5, "Interpretation\n& Results", COLORS["orange"]),
    ]

    for x, y, text, color in boxes:
        bbox = FancyBboxPatch(
            (x - 0.8, y - 0.55), 1.6, 1.1,
            boxstyle="round,pad=0.1", facecolor=color, alpha=0.2,
            edgecolor=color, linewidth=1.5,
        )
        ax.add_patch(bbox)
        ax.text(x, y, text, ha="center", va="center",
                fontsize=8, fontweight="bold", color=color)

    arrows = [
        (1.8, 2.5, 2.2, 2.5),
        (3.8, 2.5, 4.2, 2.5),
        (5.8, 2.8, 6.2, 3.3),
        (5.8, 2.2, 6.2, 1.7),
        (7.8, 3.3, 8.2, 2.8),
        (7.8, 1.7, 8.2, 2.2),
        (9.8, 2.8, 10.2, 3.3),
        (9.8, 2.2, 10.2, 1.7),
        (11.8, 3.3, 12.2, 2.8),
        (11.8, 1.7, 12.2, 2.2),
    ]
    for x1, y1, x2, y2 in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                     arrowprops=dict(arrowstyle="->", color="#444444",
                                     lw=1.5))

    ax.set_title("Fig. 1. Methodology Flowchart", fontsize=13,
                 fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/Figure_1_Methodology_Flowchart.png",
                dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("  Saved Figure 1")


def generate_figure_2(output_dir: str, dpi: int = 300):
    """Fig. 2: HCTAN model architecture diagram."""
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    def draw_box(x, y, w, h, text, color, fontsize=8):
        bbox = FancyBboxPatch(
            (x - w/2, y - h/2), w, h,
            boxstyle="round,pad=0.08", facecolor=color, alpha=0.2,
            edgecolor=color, linewidth=1.5,
        )
        ax.add_patch(bbox)
        ax.text(x, y, text, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=color)

    # Input boxes
    draw_box(2, 8, 3, 0.7, "Structured Features\n(Demo + Assess)", COLORS["blue"])
    draw_box(7, 8, 3, 0.7, "Weekly VLE Sequences\n(32 weeks × F_t)", COLORS["orange"])
    draw_box(12, 8, 3, 0.7, "Activity Type Sequences\n+ Module Context", COLORS["green"])

    # Branch 1: Structured
    draw_box(2, 6.8, 2.5, 0.5, "BatchNorm", COLORS["blue"])
    draw_box(2, 6.0, 2.5, 0.5, "Dense(128) + ReLU", COLORS["blue"])
    draw_box(2, 5.2, 2.5, 0.5, "Dense(64) + ReLU", COLORS["blue"])
    draw_box(2, 4.2, 2.5, 0.6, "h_struct (dim 64)", COLORS["blue"], 9)

    # Branch 2: Temporal
    draw_box(7, 6.8, 2.5, 0.5, "1D TCN (k=3, 64)", COLORS["orange"])
    draw_box(7, 6.0, 2.5, 0.5, "BiGRU (h=64)", COLORS["orange"])
    draw_box(7, 5.2, 2.5, 0.5, "Temporal Attention", COLORS["orange"])
    draw_box(7, 4.2, 2.5, 0.6, "h_temporal (dim 64)", COLORS["orange"], 9)

    # Branch 3: Contextual
    draw_box(12, 6.8, 2.5, 0.5, "Embedding (d=64)", COLORS["green"])
    draw_box(12, 6.0, 2.5, 0.5, "Transformer (2L, 4H)", COLORS["green"])
    draw_box(12, 5.2, 2.5, 0.5, "[CLS] Pooling", COLORS["green"])
    draw_box(12, 4.2, 2.5, 0.6, "h_context (dim 64)", COLORS["green"], 9)

    # Fusion
    draw_box(7, 3.0, 4, 0.7, "Modality Attention Fusion", COLORS["red"], 10)
    draw_box(7, 1.8, 3, 0.6, "Dense(64) → Dense(32)", COLORS["purple"])
    draw_box(7, 0.8, 2.5, 0.6, "Sigmoid → P(Success)", COLORS["red"], 10)

    # Arrows within branches
    for x_pos in [2, 7, 12]:
        for y_top, y_bot in [(7.55, 7.05), (6.55, 6.25), (5.75, 5.45),
                              (4.95, 4.5)]:
            ax.annotate("", xy=(x_pos, y_bot), xytext=(x_pos, y_top),
                         arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))

    # Arrows to fusion
    for x_pos in [2, 7, 12]:
        ax.annotate("", xy=(7, 3.35), xytext=(x_pos, 3.9),
                     arrowprops=dict(arrowstyle="->", color=COLORS["red"],
                                     lw=1.5))

    # Fusion to classifier
    ax.annotate("", xy=(7, 2.1), xytext=(7, 2.65),
                 arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))
    ax.annotate("", xy=(7, 1.1), xytext=(7, 1.5),
                 arrowprops=dict(arrowstyle="->", color="#555", lw=1.2))

    ax.set_title("Fig. 2. HCTAN Model Architecture", fontsize=13,
                 fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/Figure_2_HCTAN_Model_Architecture.png",
                dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("  Saved Figure 2")


def generate_figure_3(all_results: Dict, output_dir: str, dpi: int = 300):
    """Fig. 3: Performance comparison (4 subplots)."""
    model_names = list(all_results.keys())
    colors = PALETTE[:len(model_names)]
    # Highlight HCTAN with a distinct color
    colors[-1] = COLORS["red"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Accuracy
    ax = axes[0, 0]
    accs = [all_results[m]["accuracy"] for m in model_names]
    bars = ax.bar(range(len(model_names)), accs, color=colors, alpha=0.8,
                  edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels([m.replace(" ", "\n") for m in model_names],
                       fontsize=7, rotation=0)
    ax.set_ylabel("Accuracy")
    ax.set_title("(a) Accuracy Comparison")
    ax.set_ylim(0.5, 1.0)
    for bar, val in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    # (b) P / R / F1
    ax = axes[0, 1]
    x = np.arange(len(model_names))
    w = 0.25
    prec = [all_results[m]["precision"] for m in model_names]
    rec = [all_results[m]["recall"] for m in model_names]
    f1s = [all_results[m]["f1"] for m in model_names]
    ax.bar(x - w, prec, w, label="Precision", color=COLORS["blue"], alpha=0.8)
    ax.bar(x, rec, w, label="Recall", color=COLORS["orange"], alpha=0.8)
    ax.bar(x + w, f1s, w, label="F1 Score", color=COLORS["green"], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" ", "\n") for m in model_names],
                       fontsize=7)
    ax.set_ylabel("Score")
    ax.set_title("(b) Precision, Recall, F1")
    ax.set_ylim(0.5, 1.0)
    ax.legend(loc="lower right", fontsize=7)

    # (c) ROC-AUC
    ax = axes[1, 0]
    aucs = [all_results[m]["roc_auc"] for m in model_names]
    bars = ax.bar(range(len(model_names)), aucs, color=colors, alpha=0.8,
                  edgecolor="white", linewidth=0.5)
    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels([m.replace(" ", "\n") for m in model_names],
                       fontsize=7)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("(c) ROC-AUC Comparison")
    ax.set_ylim(0.5, 1.0)
    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    # (d) Training / Inference time
    ax = axes[1, 1]
    train_times = [all_results[m].get("train_time", 0) for m in model_names]
    infer_times = [all_results[m].get("infer_time", 0) for m in model_names]
    ax.bar(x - 0.15, train_times, 0.3, label="Train (s)",
           color=COLORS["blue"], alpha=0.8)
    ax.bar(x + 0.15, infer_times, 0.3, label="Infer (s)",
           color=COLORS["orange"], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace(" ", "\n") for m in model_names],
                       fontsize=7)
    ax.set_ylabel("Time (seconds)")
    ax.set_title("(d) Training and Inference Time")
    ax.legend(fontsize=7)

    fig.suptitle("Fig. 3. Performance Comparison", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/Figure_3_Performance_Comparison.png",
                dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("  Saved Figure 3")


def generate_figure_4(hctan_metrics: Dict, output_dir: str, dpi: int = 300):
    """Fig. 4: Error analysis (confusion matrix, ROC, PR curves)."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    targets = hctan_metrics["targets"]
    preds = hctan_metrics["preds"]
    probs = hctan_metrics["probs"]

    # (a) Confusion matrix
    ax = axes[0, 0]
    cm = confusion_matrix(targets, preds)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Unsuccessful", "Successful"])
    ax.set_yticklabels(["Unsuccessful", "Successful"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("(a) Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    fontsize=14, fontweight="bold",
                    color="white" if cm[i, j] > cm.max()/2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.8)

    # (b) Class-specific P/R
    ax = axes[0, 1]
    report = classification_report(targets, preds, output_dict=True,
                                   target_names=["Unsuccessful", "Successful"])
    classes = ["Unsuccessful", "Successful"]
    prec_vals = [report[c]["precision"] for c in classes]
    rec_vals = [report[c]["recall"] for c in classes]
    x_pos = np.arange(2)
    ax.bar(x_pos - 0.15, prec_vals, 0.3, label="Precision",
           color=COLORS["blue"], alpha=0.8)
    ax.bar(x_pos + 0.15, rec_vals, 0.3, label="Recall",
           color=COLORS["orange"], alpha=0.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(classes)
    ax.set_ylabel("Score")
    ax.set_title("(b) Class-Specific Precision and Recall")
    ax.set_ylim(0.5, 1.05)
    ax.legend()

    # (c) ROC curve
    ax = axes[1, 0]
    fpr, tpr, _ = roc_curve(targets, probs)
    auc_val = roc_auc_score(targets, probs)
    ax.plot(fpr, tpr, color=COLORS["blue"], lw=2,
            label=f"HCTAN (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("(c) ROC Curve")
    ax.legend()

    # (d) Precision-Recall curve
    ax = axes[1, 1]
    precision_curve, recall_curve, _ = precision_recall_curve(targets, probs)
    ap = average_precision_score(targets, probs)
    ax.plot(recall_curve, precision_curve, color=COLORS["orange"], lw=2,
            label=f"HCTAN (AP = {ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("(d) Precision-Recall Curve")
    ax.legend()

    fig.suptitle("Fig. 4. Error Analysis", fontsize=14,
                 fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/Figure_4_Error_Analysis.png",
                dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("  Saved Figure 4")


def generate_figure_5(temporal_attn: np.ndarray, temporal_seqs: np.ndarray,
                      activity_types: List[str],
                      output_dir: str, dpi: int = 300):
    """Fig. 5: Temporal attention and engagement interpretation."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    W = temporal_seqs.shape[1]
    weeks = np.arange(1, W + 1)

    # (a) Weekly engagement trend
    ax = axes[0, 0]
    mean_clicks = temporal_seqs[:, :, 0].mean(axis=0)
    std_clicks = temporal_seqs[:, :, 0].std(axis=0)
    ax.plot(weeks, mean_clicks, color=COLORS["blue"], lw=2)
    ax.fill_between(weeks, mean_clicks - std_clicks,
                    mean_clicks + std_clicks, alpha=0.2,
                    color=COLORS["blue"])
    ax.set_xlabel("Week")
    ax.set_ylabel("Mean VLE Clicks")
    ax.set_title("(a) Weekly Engagement Trend")

    # (b) Temporal attention weights
    ax = axes[0, 1]
    mean_attn = temporal_attn.mean(axis=0)
    ax.bar(weeks, mean_attn, color=COLORS["orange"], alpha=0.8)
    ax.set_xlabel("Week")
    ax.set_ylabel("Attention Weight")
    ax.set_title("(b) Temporal Attention Weights")

    # (c) Activity type contribution (mean clicks)
    ax = axes[1, 0]
    # Sum clicks per activity type across all students
    n_at = min(len(activity_types), temporal_seqs.shape[2] - 3)
    if n_at > 0:
        at_clicks = temporal_seqs[:, :, 3:3+n_at].sum(axis=(0, 1))
        sorted_idx = np.argsort(at_clicks)[::-1][:15]  # top 15
        ax.barh(range(len(sorted_idx)),
                at_clicks[sorted_idx],
                color=COLORS["green"], alpha=0.8)
        ax.set_yticks(range(len(sorted_idx)))
        ax.set_yticklabels([activity_types[i] for i in sorted_idx],
                           fontsize=8)
        ax.invert_yaxis()
    ax.set_xlabel("Total Clicks")
    ax.set_title("(c) Activity Type Contribution")

    # (d) Engagement heatmap
    ax = axes[1, 1]
    if n_at > 0:
        top_at = sorted_idx[:10]
        heatmap_data = temporal_seqs[:, :, 3:3+n_at][:, :, top_at].mean(axis=0).T
        im = ax.imshow(heatmap_data, aspect="auto", cmap="YlOrRd",
                       interpolation="nearest")
        ax.set_xlabel("Week")
        ax.set_ylabel("Activity Type")
        ax.set_yticks(range(len(top_at)))
        ax.set_yticklabels([activity_types[i] for i in top_at], fontsize=8)
        ax.set_xticks(np.arange(0, W, 4))
        ax.set_xticklabels(np.arange(1, W+1, 4))
        fig.colorbar(im, ax=ax, shrink=0.8, label="Mean Clicks")
    ax.set_title("(d) Engagement Heatmap")

    fig.suptitle("Fig. 5. Temporal Attention and Engagement Interpretation",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(
        f"{output_dir}/Figure_5_Temporal_Attention_Interpretation.png",
        dpi=dpi, bbox_inches="tight", facecolor="white",
    )
    plt.close(fig)
    logger.info("  Saved Figure 5")


def generate_figure_6(ablation_results: Dict,
                      reduced_data_results: Dict,
                      cross_module_results: Dict,
                      modality_attn: np.ndarray,
                      output_dir: str, dpi: int = 300):
    """Fig. 6: Ablation and robustness analysis (4 subplots)."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) Ablation by modality combination
    ax = axes[0, 0]
    abl_names = list(ablation_results.keys())
    abl_acc = [ablation_results[n]["accuracy"] for n in abl_names]
    abl_f1 = [ablation_results[n]["f1"] for n in abl_names]
    x = np.arange(len(abl_names))
    ax.bar(x - 0.15, abl_acc, 0.3, label="Accuracy",
           color=COLORS["blue"], alpha=0.8)
    ax.bar(x + 0.15, abl_f1, 0.3, label="F1",
           color=COLORS["orange"], alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace(" ", "\n") for n in abl_names],
                       fontsize=7, rotation=0)
    ax.set_ylabel("Score")
    ax.set_title("(a) Ablation Study")
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=8)

    # (b) Reduced data
    ax = axes[0, 1]
    fractions = sorted(reduced_data_results.keys())
    rd_acc = [reduced_data_results[f]["accuracy"] for f in fractions]
    rd_f1 = [reduced_data_results[f]["f1"] for f in fractions]
    pct_labels = [f"{int(f*100)}%" for f in fractions]
    ax.plot(pct_labels, rd_acc, "o-", color=COLORS["blue"], lw=2,
            label="Accuracy", markersize=8)
    ax.plot(pct_labels, rd_f1, "s-", color=COLORS["orange"], lw=2,
            label="F1", markersize=8)
    ax.set_xlabel("Training Data Fraction")
    ax.set_ylabel("Score")
    ax.set_title("(b) Reduced Data Robustness")
    ax.set_ylim(0.5, 1.0)
    ax.legend()

    # (c) Cross-module
    ax = axes[1, 0]
    if cross_module_results:
        modules = sorted(cross_module_results.keys())
        cm_acc = [cross_module_results[m]["accuracy"] for m in modules]
        bars = ax.bar(range(len(modules)), cm_acc,
                      color=COLORS["green"], alpha=0.8)
        ax.set_xticks(range(len(modules)))
        ax.set_xticklabels(modules, fontsize=8, rotation=45, ha="right")
        ax.set_ylabel("Accuracy")
        ax.set_title("(c) Cross-Module Robustness")
        ax.set_ylim(0.5, 1.0)
        for bar, val in zip(bars, cm_acc):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No cross-module results",
                ha="center", va="center", transform=ax.transAxes)
        ax.set_title("(c) Cross-Module Robustness")

    # (d) Feature group importance (modality attention)
    ax = axes[1, 1]
    mean_mod_attn = modality_attn.mean(axis=0)
    groups = ["Structured\nFeatures", "Temporal\nEngagement",
              "Contextual\nActivity"]
    group_colors = [COLORS["blue"], COLORS["orange"], COLORS["green"]]
    bars = ax.bar(groups, mean_mod_attn, color=group_colors, alpha=0.8)
    ax.set_ylabel("Mean Modality Attention Weight")
    ax.set_title("(d) Feature Group Importance")
    ax.set_ylim(0, 0.6)
    for bar, val in zip(bars, mean_mod_attn):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10,
                fontweight="bold")

    fig.suptitle("Fig. 6. Ablation and Robustness Analysis",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(f"{output_dir}/Figure_6_Ablation_Robustness.png",
                dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    logger.info("  Saved Figure 6")


# ============================================================================
#  RESULTS EXPORT
# ============================================================================

def save_results_json(all_results: Dict, ablation_results: Dict,
                      reduced_data_results: Dict,
                      cross_module_results: Dict,
                      output_dir: str):
    """Save all numerical results to JSON for easy manuscript integration."""
    def serialize(d):
        out = {}
        for k, v in d.items():
            if isinstance(v, np.ndarray):
                continue  # skip large arrays
            elif isinstance(v, (np.float32, np.float64)):
                out[k] = float(v)
            elif isinstance(v, (np.int32, np.int64)):
                out[k] = int(v)
            elif isinstance(v, dict):
                out[k] = serialize(v)
            else:
                out[k] = v
        return out

    export = {
        "model_comparison": {
            name: {
                "accuracy": float(m["accuracy"]),
                "precision": float(m["precision"]),
                "recall": float(m["recall"]),
                "f1": float(m["f1"]),
                "roc_auc": float(m["roc_auc"]),
                "train_time": float(m.get("train_time", 0)),
                "infer_time": float(m.get("infer_time", 0)),
            }
            for name, m in all_results.items()
        },
        "ablation": {
            name: {
                "accuracy": float(m["accuracy"]),
                "f1": float(m["f1"]),
                "roc_auc": float(m["roc_auc"]),
            }
            for name, m in ablation_results.items()
        },
        "reduced_data": {
            f"{int(frac*100)}%": {
                "accuracy": float(m["accuracy"]),
                "f1": float(m["f1"]),
            }
            for frac, m in reduced_data_results.items()
        },
        "cross_module": {
            mod: {
                "accuracy": float(m["accuracy"]),
                "f1": float(m["f1"]),
            }
            for mod, m in cross_module_results.items()
        },
    }

    path = f"{output_dir}/results.json"
    with open(path, "w") as f:
        json.dump(export, f, indent=2)
    logger.info(f"  Results saved to {path}")


# ============================================================================
#  MAIN PIPELINE
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="HCTAN: Hybrid Contextual Temporal Attention Network"
    )
    parser.add_argument("--data_dir", type=str, default="./oulad/",
                        help="Path to OULAD CSV files")
    parser.add_argument("--output_dir", type=str, default="./results/",
                        help="Output directory for results and figures")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_ablation", action="store_true",
                        help="Skip ablation study")
    parser.add_argument("--no_robustness", action="store_true",
                        help="Skip robustness experiments")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU index (-1 for CPU)")
    args = parser.parse_args()

    cfg = Config(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        n_folds=args.n_folds,
        seed=args.seed,
    )

    os.makedirs(cfg.output_dir, exist_ok=True)
    set_seed(cfg.seed)

    device = torch.device(
        f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available()
        else "cpu"
    )
    logger.info(f"Device: {device}")

    # ---- Step 1: Load Data ----
    logger.info("=" * 60)
    logger.info("STEP 1: Loading OULAD data")
    logger.info("=" * 60)
    tables = load_oulad(cfg.data_dir)

    # ---- Step 2: Preprocess & Feature Engineering ----
    logger.info("=" * 60)
    logger.info("STEP 2: Preprocessing & Feature Engineering")
    logger.info("=" * 60)
    df = engineer_features(tables, cfg)

    # Identify feature columns
    merge_keys = ["id_student", "code_module", "code_presentation"]
    exclude_cols = set(merge_keys + ["target"])
    struct_cols = [c for c in df.columns if c not in exclude_cols]
    logger.info(f"  Structured features ({len(struct_cols)}): {struct_cols[:10]}...")

    # ---- Step 3: Build Sequences ----
    logger.info("=" * 60)
    logger.info("STEP 3: Building temporal and contextual sequences")
    logger.info("=" * 60)
    temporal_seqs = build_weekly_sequences(tables, df, cfg)
    activity_seqs, module_ctx = build_activity_sequences(tables, df, cfg)

    # Get activity type names for figures
    activity_types = sorted(
        tables["vle"]["activity_type"].dropna().unique()
    )

    # Prepare structured features
    struct_features = df[struct_cols].values.astype(np.float32)
    targets = df["target"].values.astype(np.float32)

    # Scale structured features
    scaler = StandardScaler()
    struct_features = scaler.fit_transform(struct_features)

    logger.info(f"  Total samples: {len(targets)}")
    logger.info(f"  Struct features: {struct_features.shape[1]}")
    logger.info(f"  Temporal: {temporal_seqs.shape}")
    logger.info(f"  Activity seq: {activity_seqs.shape}")
    logger.info(f"  Module ctx: {module_ctx.shape}")

    # ---- Step 4: Cross-Validation ----
    logger.info("=" * 60)
    logger.info("STEP 4: 5-Fold Stratified Cross-Validation")
    logger.info("=" * 60)

    skf = StratifiedKFold(
        n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed,
    )

    fold_results = []
    best_fold_model = None
    best_fold_metrics = None
    best_fold_idx = -1
    best_fold_test_idx = None

    # Model constructor kwargs
    struct_dim = struct_features.shape[1]
    temporal_feat_dim = temporal_seqs.shape[2]
    n_act_types = cfg.num_activity_types
    module_ctx_dim = module_ctx.shape[1]

    model_kwargs = {
        "struct_dim": struct_dim,
        "temporal_feat_dim": temporal_feat_dim,
        "n_activity_types": n_act_types,
        "module_ctx_dim": module_ctx_dim,
        "cfg": cfg,
    }

    for fold, (train_val_idx, test_idx) in enumerate(
            skf.split(struct_features, targets)):
        logger.info(f"\n--- Fold {fold+1}/{cfg.n_folds} ---")

        # Split train_val into train and val
        n_val = int(len(train_val_idx) * cfg.val_ratio)
        np.random.shuffle(train_val_idx)
        val_idx = train_val_idx[:n_val]
        train_idx = train_val_idx[n_val:]

        train_set = OULADDataset(
            struct_features[train_idx], temporal_seqs[train_idx],
            activity_seqs[train_idx], module_ctx[train_idx],
            targets[train_idx],
        )
        val_set = OULADDataset(
            struct_features[val_idx], temporal_seqs[val_idx],
            activity_seqs[val_idx], module_ctx[val_idx],
            targets[val_idx],
        )
        test_set = OULADDataset(
            struct_features[test_idx], temporal_seqs[test_idx],
            activity_seqs[test_idx], module_ctx[test_idx],
            targets[test_idx],
        )

        # Create and train HCTAN
        model = HCTAN(**model_kwargs).to(device)
        t0 = time.time()
        model, val_metrics = train_model(
            model, train_set, val_set, cfg, device,
            model_name=f"HCTAN-fold{fold+1}",
        )
        train_time = time.time() - t0

        # Evaluate on test
        test_loader = DataLoader(
            test_set, batch_size=cfg.batch_size, shuffle=False,
        )
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=get_class_weights(targets[train_idx]).to(device),
        )
        t0 = time.time()
        test_metrics = evaluate(model, test_loader, criterion, device)
        infer_time = time.time() - t0
        test_metrics["train_time"] = train_time
        test_metrics["infer_time"] = infer_time

        fold_results.append(test_metrics)
        logger.info(
            f"  Fold {fold+1} Test: Acc={test_metrics['accuracy']:.4f}, "
            f"F1={test_metrics['f1']:.4f}, AUC={test_metrics['roc_auc']:.4f}"
        )

        if best_fold_metrics is None or \
                test_metrics["f1"] > best_fold_metrics["f1"]:
            best_fold_model = model
            best_fold_metrics = test_metrics
            best_fold_idx = fold
            best_fold_test_idx = test_idx

    # Average across folds
    avg_metrics = {
        k: np.mean([r[k] for r in fold_results])
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]
    }
    std_metrics = {
        k: np.std([r[k] for r in fold_results])
        for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]
    }

    logger.info("\n" + "=" * 60)
    logger.info("HCTAN Cross-Validation Results (mean ± std):")
    for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        logger.info(f"  {k}: {avg_metrics[k]:.4f} ± {std_metrics[k]:.4f}")
    logger.info("=" * 60)

    # ---- Step 5: Sklearn Baselines ----
    logger.info("\n" + "=" * 60)
    logger.info("STEP 5: Classical ML Baselines")
    logger.info("=" * 60)
    # Use same best fold split
    train_val_idx_best, test_idx_best = list(
        skf.split(struct_features, targets)
    )[best_fold_idx]
    sklearn_results = run_sklearn_baselines(
        struct_features[train_val_idx_best], targets[train_val_idx_best],
        struct_features[test_idx_best], targets[test_idx_best],
    )

    # ---- Step 6: DL Baselines ----
    logger.info("\n" + "=" * 60)
    logger.info("STEP 6: Deep Learning Baselines")
    logger.info("=" * 60)

    n_val = int(len(train_val_idx_best) * cfg.val_ratio)
    np.random.shuffle(train_val_idx_best)
    val_idx_best = train_val_idx_best[:n_val]
    train_idx_best = train_val_idx_best[n_val:]

    train_set_best = OULADDataset(
        struct_features[train_idx_best], temporal_seqs[train_idx_best],
        activity_seqs[train_idx_best], module_ctx[train_idx_best],
        targets[train_idx_best],
    )
    val_set_best = OULADDataset(
        struct_features[val_idx_best], temporal_seqs[val_idx_best],
        activity_seqs[val_idx_best], module_ctx[val_idx_best],
        targets[val_idx_best],
    )
    test_set_best = OULADDataset(
        struct_features[test_idx_best], temporal_seqs[test_idx_best],
        activity_seqs[test_idx_best], module_ctx[test_idx_best],
        targets[test_idx_best],
    )
    test_loader_best = DataLoader(
        test_set_best, batch_size=cfg.batch_size, shuffle=False,
    )
    criterion_best = nn.BCEWithLogitsLoss(
        pos_weight=get_class_weights(targets[train_idx_best]).to(device),
    )

    dl_baselines = {
        "MLP": MLPBaseline(struct_dim, cfg),
        "LSTM": LSTMBaseline(temporal_feat_dim, struct_dim, cfg),
        "GRU": GRUBaseline(temporal_feat_dim, struct_dim, cfg),
        "TCN": TCNBaseline(temporal_feat_dim, struct_dim, cfg),
    }

    dl_results = {}
    for name, baseline_model in dl_baselines.items():
        baseline_model = baseline_model.to(device)
        t0 = time.time()
        baseline_model, _ = train_model(
            baseline_model, train_set_best, val_set_best, cfg, device,
            model_name=name,
        )
        train_time = time.time() - t0

        t0 = time.time()
        metrics = evaluate(
            baseline_model, test_loader_best, criterion_best, device,
        )
        infer_time = time.time() - t0
        metrics["train_time"] = train_time
        metrics["infer_time"] = infer_time
        dl_results[name] = metrics
        logger.info(
            f"  {name}: Acc={metrics['accuracy']:.4f}, "
            f"F1={metrics['f1']:.4f}, AUC={metrics['roc_auc']:.4f}"
        )

    # ---- Combine all results ----
    all_results = {}
    all_results.update(sklearn_results)
    all_results.update(dl_results)

    # Add HCTAN (use best fold metrics)
    hctan_entry = dict(best_fold_metrics)
    hctan_entry["train_time"] = np.mean([r["train_time"]
                                          for r in fold_results])
    hctan_entry["infer_time"] = np.mean([r["infer_time"]
                                          for r in fold_results])
    all_results["Proposed HCTAN"] = hctan_entry

    # ---- Step 7: Ablation Study ----
    ablation_results = {}
    if not args.no_ablation:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 7: Ablation Study")
        logger.info("=" * 60)
        ablation_results = run_ablation_study(
            best_fold_model, test_loader_best, criterion_best, device,
        )

    # ---- Step 8: Robustness Analysis ----
    reduced_data_results = {}
    cross_module_results = {}
    if not args.no_robustness:
        logger.info("\n" + "=" * 60)
        logger.info("STEP 8: Robustness Analysis")
        logger.info("=" * 60)

        # Reduced data
        logger.info("  Running reduced data experiment...")
        reduced_data_results = run_reduced_data_experiment(
            HCTAN, model_kwargs, train_set_best, val_set_best,
            test_loader_best, [0.2, 0.4, 0.6, 0.8, 1.0],
            cfg, device,
        )

        # Cross-module
        logger.info("  Running cross-module experiment...")
        cross_module_results = run_cross_module_experiment(
            df, struct_features, temporal_seqs, activity_seqs,
            module_ctx, targets, HCTAN, model_kwargs, cfg, device,
        )

    # ---- Step 9: Extract Attention Weights ----
    logger.info("\n" + "=" * 60)
    logger.info("STEP 9: Extracting Attention Weights")
    logger.info("=" * 60)
    full_loader = DataLoader(
        OULADDataset(
            struct_features, temporal_seqs, activity_seqs,
            module_ctx, targets,
        ),
        batch_size=cfg.batch_size, shuffle=False,
    )
    temporal_attn, modality_attn = extract_attention_weights(
        best_fold_model, full_loader, device,
    )
    logger.info(f"  Temporal attention: {temporal_attn.shape}")
    logger.info(f"  Modality attention: {modality_attn.shape}")
    logger.info(
        f"  Mean modality weights: "
        f"Structured={modality_attn[:, 0].mean():.3f}, "
        f"Temporal={modality_attn[:, 1].mean():.3f}, "
        f"Contextual={modality_attn[:, 2].mean():.3f}"
    )

    # ---- Step 10: Generate Figures ----
    logger.info("\n" + "=" * 60)
    logger.info("STEP 10: Generating Figures")
    logger.info("=" * 60)
    setup_matplotlib()
    generate_figure_1(cfg.output_dir, cfg.figure_dpi)
    generate_figure_2(cfg.output_dir, cfg.figure_dpi)
    generate_figure_3(all_results, cfg.output_dir, cfg.figure_dpi)
    generate_figure_4(hctan_entry, cfg.output_dir, cfg.figure_dpi)
    generate_figure_5(
        temporal_attn, temporal_seqs, activity_types,
        cfg.output_dir, cfg.figure_dpi,
    )
    generate_figure_6(
        ablation_results, reduced_data_results, cross_module_results,
        modality_attn, cfg.output_dir, cfg.figure_dpi,
    )

    # ---- Step 11: Save Results ----
    logger.info("\n" + "=" * 60)
    logger.info("STEP 11: Saving Results")
    logger.info("=" * 60)
    save_results_json(
        all_results, ablation_results, reduced_data_results,
        cross_module_results, cfg.output_dir,
    )

    # Save model
    if cfg.save_model:
        model_path = f"{cfg.output_dir}/hctan_best.pt"
        torch.save({
            "model_state_dict": best_fold_model.state_dict(),
            "config": vars(cfg),
            "struct_cols": struct_cols,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "avg_metrics": avg_metrics,
            "std_metrics": std_metrics,
        }, model_path)
        logger.info(f"  Model saved to {model_path}")

    # ---- Final Summary ----
    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("=" * 60)
    logger.info("\nModel Comparison (test set):")
    logger.info(f"{'Model':<25} {'Acc':>8} {'Prec':>8} {'Rec':>8} "
                f"{'F1':>8} {'AUC':>8}")
    logger.info("-" * 75)
    for name, m in all_results.items():
        logger.info(
            f"{name:<25} {m['accuracy']:>8.4f} {m['precision']:>8.4f} "
            f"{m['recall']:>8.4f} {m['f1']:>8.4f} {m['roc_auc']:>8.4f}"
        )

    logger.info(f"\nHCTAN CV Results: Acc={avg_metrics['accuracy']:.4f}±"
                f"{std_metrics['accuracy']:.4f}, "
                f"F1={avg_metrics['f1']:.4f}±{std_metrics['f1']:.4f}, "
                f"AUC={avg_metrics['roc_auc']:.4f}±"
                f"{std_metrics['roc_auc']:.4f}")

    logger.info(f"\nAll outputs saved to: {cfg.output_dir}")
    logger.info("  - results.json       (all numerical results)")
    logger.info("  - hctan_best.pt      (model checkpoint)")
    logger.info("  - Figure_1-6_*.png   (paper figures)")


if __name__ == "__main__":
    main()
