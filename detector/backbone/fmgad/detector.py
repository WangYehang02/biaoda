import math
import os
import time
import tqdm
import torch
import torch.nn as nn
from typing import Optional, Tuple

from torch_geometric.transforms import BaseTransform
from torch_geometric.utils import to_dense_adj
from sklearn.metrics import auc, precision_recall_curve
from pygod.metric.metric import (
    eval_roc_auc,
    eval_average_precision,
    eval_recall_at_k,
    eval_precision_at_k,
)

from pygod.utils import load_data

from fmgad.graph_ops import add_virtual_knn_edges, smooth_scores_by_graph
from fmgad.losses import conditional_flow_matching_loss, flow_matching_loss
from fmgad.models import (
    FlowMatchingModel,
    GraphAE,
    MLPFlowMatching,
    sample_flow_matching,
    sample_flow_matching_free,
)
from fmgad.residuals import compute_dual_residuals_with_degree
from fmgad.scoring import calibrate_polarity_consensus_rank, compute_local_prior, softmax_with_temperature


class _GateParams(nn.Module):
    """Learnable gate for fusing local vs global residual by node degree."""

    def __init__(self, bias: float = 2.0, sharpness: float = 1.0):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(bias, dtype=torch.float32))
        self._raw_sharpness = nn.Parameter(torch.tensor(sharpness, dtype=torch.float32))

    @property
    def sharpness(self):
        return torch.nn.functional.softplus(self._raw_sharpness)


class ResFlowGAD(BaseTransform):
    """Graph anomaly detection via AE latent, dual residual, flow matching, reconstruction error."""

    def __init__(
        self,
        name: str = "FMGAD",
        hid_dim: Optional[int] = None,
        ae_epochs: int = 300,
        diff_epochs: int = 800,
        patience: int = 100,
        lr: float = 0.005,
        wd: float = 0.0,
        weight: float = 1.0,
        sample_steps: int = 1,
        ae_dropout: float = 0.3,
        ae_lr: float = 0.01,
        ae_alpha: float = 0.8,
        use_proto: bool = True,
        profile_efficiency: bool = False,
        proto_alpha: float = 0.01,
        residual_scale: float = 10.0,
        gate_bias: float = 2.0,
        gate_sharpness: float = 1.0,
        verbose: bool = True,
        use_virtual_neighbors: bool = True,
        virtual_degree_threshold: int = 5,
        virtual_k: int = 5,
        use_score_smoothing: bool = True,
        score_smoothing_alpha: float = 0.3,
        flow_t_sampling: str = "logit_normal",
        ensemble_score: bool = True,
        num_trial: int = 3,
        exp_tag: Optional[str] = None,
        polarity_enabled: bool = True,
        polarity_consensus_threshold: float = 0.70,
        polarity_consensus_score_weight: float = 0.95,
        proto_mode: str = "global",
        peer_prototype_weight: float = 0.0,
        peer_prototype_mode: str = "role",
        polarity_mode: str = "legacy",
        residual_mode: str = "legacy",
        residual_target: str = "full",
        residual_loss_weight: float = 1.0,
        corrected_flow: bool = False,
    ):
        self.name = name
        self.corrected_flow = bool(corrected_flow)
        self._flow_statistics = None
        self.num_trial = num_trial
        self.hid_dim = hid_dim
        self.ae_epochs = ae_epochs
        self.diff_epochs = diff_epochs
        self.patience = patience
        self.lr = lr
        self.wd = wd
        self.weight = weight
        self.sample_steps = sample_steps
        self.verbose = verbose
        self.use_proto = bool(use_proto)
        self.profile_efficiency = bool(profile_efficiency)
        self.proto_alpha = proto_alpha
        if proto_mode not in {"global", "neighbor"}:
            raise ValueError(f"Unknown prototype mode: {proto_mode}")
        self.proto_mode = proto_mode
        if not 0 <= peer_prototype_weight <= 1:
            raise ValueError("peer_prototype_weight must lie in [0, 1]")
        self.peer_prototype_weight = peer_prototype_weight
        if peer_prototype_mode not in {"role", "role_and_neighbors"}:
            raise ValueError(f"Unknown peer_prototype_mode: {peer_prototype_mode}")
        self.peer_prototype_mode = peer_prototype_mode
        self._node_prototypes = None
        if residual_mode not in {"legacy", "stable"} or residual_target not in {"full", "zero"}:
            raise ValueError(f"Unknown residual configuration: {residual_mode}, {residual_target}")
        if not math.isfinite(residual_loss_weight) or residual_loss_weight < 0:
            raise ValueError("residual_loss_weight must be finite and nonnegative")
        self.residual_mode = residual_mode
        self.residual_target = residual_target
        self.residual_scale = 1.0 if residual_mode == "stable" else residual_scale
        self.residual_loss_weight = residual_loss_weight
        self.gate_module = _GateParams(bias=gate_bias, sharpness=gate_sharpness)
        self.use_virtual_neighbors = use_virtual_neighbors
        self.virtual_degree_threshold = virtual_degree_threshold
        self.virtual_k = virtual_k
        self.use_score_smoothing = bool(use_score_smoothing)
        self.score_smoothing_alpha = score_smoothing_alpha
        self.flow_t_sampling = flow_t_sampling
        self.ensemble_score = ensemble_score
        self.exp_tag = exp_tag
        self.polarity_enabled = bool(polarity_enabled)
        if polarity_mode not in {"legacy", "geometry"}:
            raise ValueError(f"Unknown polarity_mode: {polarity_mode}")
        self.polarity_mode = polarity_mode
        self.polarity_consensus_threshold = float(polarity_consensus_threshold)
        self.polarity_consensus_score_weight = float(polarity_consensus_score_weight)
        if not 0.0 <= self.polarity_consensus_score_weight <= 1.0:
            raise ValueError("polarity_consensus_score_weight must be in [0, 1]")
        self._local_prior_probe = None  # type: Optional[torch.Tensor]
        self._geometry_state = None
        self._geometry_decisions = []
        self._last_polarity_diag = None

        self.ae_dropout = ae_dropout
        self.ae_lr = ae_lr
        self.ae_alpha = ae_alpha

        self.ae = None  # type: Optional[GraphAE]
        self.dm = None  # type: Optional[FlowMatchingModel]
        self.dm_proto = None  # type: Optional[FlowMatchingModel]
        self.proto = None  # type: Optional[torch.Tensor]

        self.cos = nn.CosineSimilarity(dim=1, eps=1e-6)
        self.timesteps = 100

    def _prepare_polarity(self, data) -> None:
        self._last_polarity_diag = None
        self._local_prior_probe = None
        self._geometry_state = None
        self._geometry_decisions = []
        if not self.polarity_enabled:
            return
        if self.polarity_mode == "geometry":
            from fmgad.geometry_polarity import prepare_geometry

            self._geometry_state = prepare_geometry(
                data.x.detach().cpu().numpy(), data.edge_index.detach().cpu().numpy()
            )
        else:
            self._local_prior_probe = compute_local_prior(data.x.cpu(), data.edge_index.cpu())

    def _apply_score_polarity_adapter(self, score: torch.Tensor) -> torch.Tensor:
        if not self.polarity_enabled:
            return score
        if self.polarity_mode == "geometry":
            from fmgad.geometry_polarity import score_geometry

            if self._geometry_state is None:
                raise RuntimeError("Prepare polarity for the input graph before scoring")
            values, self._last_polarity_diag = score_geometry(
                score.detach().cpu().numpy(), self._geometry_state
            )
            self._geometry_decisions.append(self._last_polarity_diag["decision"])
            return torch.as_tensor(values, device=score.device)
        if self._local_prior_probe is None:
            return score
        probes = [self._local_prior_probe.to(score.device)]
        out, _flipped, diag = calibrate_polarity_consensus_rank(
            score,
            probes,
            agreement_threshold=self.polarity_consensus_threshold,
            score_weight=self.polarity_consensus_score_weight,
        )
        self._last_polarity_diag = diag
        return out

    def _load_dataset(self, dset: str):
        """PyGOD graph anomaly datasets: books / disney / enron / reddit / weibo."""
        return load_data(dset)

    def _final_score(self, score: torch.Tensor, data) -> torch.Tensor:
        calibrated = self._apply_score_polarity_adapter(score)
        if self.peer_prototype_weight == 0:
            return calibrated
        from fmgad.peer_prototypes import peer_conditioned_score

        values = peer_conditioned_score(
            data.x.detach().cpu().numpy(),
            data.edge_index.detach().cpu().numpy(),
            torch.nan_to_num(calibrated.detach().cpu(), nan=0., posinf=0., neginf=0.).numpy(),
            weight=self.peer_prototype_weight,
            mode=self.peer_prototype_mode,
        )
        return torch.as_tensor(values, device=score.device)

    def _ensure_save_dir(self, dset: str):
        # Default checkpoints under cwd/models; set FMGAD_MODEL_ROOT to redirect to a large disk.
        model_root = os.environ.get("FMGAD_MODEL_ROOT", os.path.join(os.getcwd(), "models"))
        save_dir = os.path.join(model_root, dset, "full_batch")
        os.makedirs(save_dir, exist_ok=True)
        return save_dir

    def _build_z(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return z = [h; scaled fused residual], h, and fused residual."""
        h = self.ae.encode(x, edge_index)
        dev = h.device
        if self.use_virtual_neighbors and getattr(self, "virtual_degree_threshold", 5) is not None:
            edge_index = add_virtual_knn_edges(
                edge_index, h,
                self.virtual_degree_threshold,
                getattr(self, "virtual_k", 5),
                dev,
            )

        r_global, r_local, deg = compute_dual_residuals_with_degree(
            h, edge_index, stable=self.residual_mode == "stable",
        )
        bias = self.gate_module.bias.to(dev)
        sharpness = self.gate_module.sharpness.to(dev)
        alpha = torch.sigmoid((deg - bias) * sharpness)
        r_fused = alpha * r_local + (1.0 - alpha) * r_global
        r_final = r_fused * self.residual_scale
        if self.residual_target == "zero":
            r_final = torch.zeros_like(r_final)
        z = torch.cat([h, r_final], dim=1)
        return z, h, r_final

    @torch.no_grad()
    def _prepare_node_prototypes(self, data) -> None:
        """Compress the real-neighbor latent means into shared node prototypes."""
        from sklearn.cluster import KMeans

        was_training = self.ae.training
        self.ae.eval()
        try:
            x = data.x.cuda().float()
            edge_index = data.edge_index.cuda()
            h = self._normalize_clip(self.ae.encode(x, edge_index))
        finally:
            self.ae.train(was_training)

        src, dst = edge_index
        non_self = src != dst
        src, dst = src[non_self], dst[non_self]
        neighbor_sum = torch.zeros_like(h).index_add_(0, dst, h[src])
        degree = torch.bincount(dst, minlength=h.size(0))
        connected = degree > 0
        global_mean = h.mean(dim=0, keepdim=True)
        prototypes = global_mean.expand_as(h).clone()
        if connected.any():
            # Shrink sparse neighborhood estimates toward the graph-wide mean.
            neighbor_mean = (neighbor_sum[connected] + 3 * global_mean) / (degree[connected, None] + 3)
            groups = KMeans(n_clusters=min(8, neighbor_mean.size(0)), n_init=5, random_state=0)
            labels = groups.fit_predict(neighbor_mean.cpu().numpy())
            centers = torch.as_tensor(groups.cluster_centers_, device=h.device, dtype=h.dtype)
            prototypes[connected] = centers[torch.as_tensor(labels, device=h.device)]
        self._node_prototypes = prototypes

    def _prototype_context(self) -> torch.Tensor:
        if self.proto_mode == "neighbor":
            return self._node_prototypes
        return self.proto.unsqueeze(0) if self.proto.dim() == 1 else self.proto.mean(dim=0, keepdim=True)

    def forward(self, dset: str, *, graph=None, predict_only=False):
        def _sync_cuda() -> None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        self.dataset = dset
        data = self._load_dataset(dset) if graph is None else graph
        if predict_only and (self.num_trial != 1 or self.ensemble_score):
            raise ValueError("Single-trial prediction requires num_trial=1 and ensemble_score=False")
        num_nodes = int(getattr(data, "num_nodes", data.x.size(0)))
        num_edges = int(data.edge_index.size(1)) if hasattr(data, "edge_index") else 0
        num_features = int(data.x.size(1)) if hasattr(data, "x") and data.x.dim() == 2 else 0
        train_time_sec = None
        inference_time_sec = None
        peak_gpu_mem_mb = None
        peak_gpu_reserved_mb = None
        num_parameters = None
        if bool(getattr(self, "profile_efficiency", False)):
            if torch.cuda.is_available():
                _sync_cuda()
                torch.cuda.reset_peak_memory_stats()
            train_time_sec = 0.0
            inference_time_sec = 0.0
        if self.polarity_enabled and self.verbose:
            print(f"Preparing {self.polarity_mode} polarity calibration...", flush=True)
        self._prepare_polarity(data)
        if self.hid_dim is None:
            self.hid_dim = max(1, 2 ** int(math.log2(data.x.size(1)) - 1))

        # AE
        self.ae = GraphAE(in_dim=data.num_node_features, hid_dim=self.hid_dim, dropout=self.ae_dropout).cuda()
        save_dir = self._ensure_save_dir(dset)
        ae_path = os.path.join(
            save_dir,
            f"ae_drop{self.ae_dropout}_lr{self.ae_lr}_alpha{self.ae_alpha}_hid{self.hid_dim}",
        )
        # Avoid multiple processes writing the same checkpoint path when sharing an exp_tag.
        run_tag = self.exp_tag if self.exp_tag else f"run_{os.getpid()}_{int(time.time() * 1000)}"
        _tag_suffix = os.environ.get("FMGAD_RUN_TAG_SUFFIX", "").strip()
        if _tag_suffix:
            run_tag = f"{run_tag}_{_tag_suffix}"
        if (self.residual_mode, self.residual_target, self.residual_loss_weight) != ("legacy", "full", 1.0):
            run_tag += f"_residual_{self.residual_mode}_{self.residual_target}_w{self.residual_loss_weight}"
        ae_path = os.path.join(ae_path, run_tag)
        os.makedirs(ae_path, exist_ok=True)

        if bool(getattr(self, "profile_efficiency", False)):
            _sync_cuda()
            _t_train = time.perf_counter()
        ae_ckpt = self._train_ae_once(data, ae_path)
        if bool(getattr(self, "profile_efficiency", False)):
            _sync_cuda()
            train_time_sec += time.perf_counter() - _t_train
        if self.verbose:
            print(f"loading AE checkpoint: {ae_ckpt:04d}")
        ae_dict = torch.load(os.path.join(ae_path, f"{ae_ckpt}.pt"))
        self.ae.load_state_dict(ae_dict["state_dict"])
        self.gate_module = self.gate_module.to(next(self.ae.parameters()).device)
        self._prepare_flow_coordinates(data)
        if self.use_proto and self.proto_mode == "neighbor":
            self._prepare_node_prototypes(data)

        # 2) trials
        num_trial = getattr(self, "num_trial", 3)
        dm_auc, dm_ap, dm_rec, dm_auprc, dm_f1 = [], [], [], [], []

        for _ in tqdm.tqdm(range(num_trial)):
            # z_dim = 2*hid_dim
            z_dim = 2 * self.hid_dim

            # Free-flow model: cond_dim=None => zero context vector.
            velocity_free = MLPFlowMatching(d_in=z_dim, dim_t=512, cond_dim=None).cuda()
            self.dm = FlowMatchingModel(velocity_fn=velocity_free, hid_dim=z_dim).cuda()
            if bool(getattr(self, "profile_efficiency", False)):
                _sync_cuda()
                _t_train = time.perf_counter()
            proto_h = self._train_dm_free(data, ae_path)
            if bool(getattr(self, "profile_efficiency", False)):
                _sync_cuda()
                train_time_sec += time.perf_counter() - _t_train

            dm_dict = torch.load(os.path.join(ae_path, "dm_self.pt"))
            self.dm.load_state_dict(dm_dict["state_dict"])
            if "gate_state" in dm_dict:
                self.gate_module.load_state_dict(dm_dict["gate_state"])
            self.proto = dm_dict["prototype"]  # [hid_dim]

            if bool(getattr(self, "use_proto", True)):
                # Proto model: cond_dim = hid_dim (condition on prototype in h-space).
                velocity_proto = MLPFlowMatching(d_in=z_dim, dim_t=512, cond_dim=self.hid_dim).cuda()
                self.dm_proto = FlowMatchingModel(velocity_fn=velocity_proto, hid_dim=z_dim).cuda()
                if bool(getattr(self, "profile_efficiency", False)):
                    _sync_cuda()
                    _t_train = time.perf_counter()
                self._train_dm_proto(data, ae_path)
                if bool(getattr(self, "profile_efficiency", False)):
                    _sync_cuda()
                    train_time_sec += time.perf_counter() - _t_train
                dm_proto_dict = torch.load(os.path.join(ae_path, "proto_dm_self.pt"))
                self.dm_proto.load_state_dict(dm_proto_dict["state_dict"])
                if bool(getattr(self, "profile_efficiency", False)):
                    _sync_cuda()
                    _t_infer = time.perf_counter()
                ret = self.sample(self.dm_proto, self.dm, data, predict_only=predict_only)
                if bool(getattr(self, "profile_efficiency", False)):
                    _sync_cuda()
                    inference_time_sec += time.perf_counter() - _t_infer
            else:
                # Hard no-proto: no prototype-conditioned branch in training/inference.
                self.dm_proto = None
                self.proto = None
                if bool(getattr(self, "profile_efficiency", False)):
                    _sync_cuda()
                    _t_infer = time.perf_counter()
                ret = self.sample(None, self.dm, data, predict_only=predict_only)
                if bool(getattr(self, "profile_efficiency", False)):
                    _sync_cuda()
                    inference_time_sec += time.perf_counter() - _t_infer
            if predict_only:
                return ret
            if len(ret) == 6:
                auc_this, ap_this, rec_this, auprc_this, f1_this, scores = ret
                if not hasattr(self, "_ensemble_scores"):
                    self._ensemble_scores = []
                self._ensemble_scores.append(scores)
            else:
                auc_this, ap_this, rec_this, auprc_this, f1_this = ret
            dm_auc.append(auc_this)
            dm_ap.append(ap_this)
            dm_rec.append(rec_this)
            dm_auprc.append(auprc_this)
            dm_f1.append(f1_this)

        if getattr(self, "ensemble_score", False) and hasattr(self, "_ensemble_scores") and len(self._ensemble_scores) > 0:
            # Average scores across trials, then compute metrics once on the mean score.
            stacked = torch.stack(self._ensemble_scores)  # [num_trial, N]
            mean_scores = stacked.mean(dim=0)  # [N]
            if torch.isnan(mean_scores).any() or torch.isinf(mean_scores).any():
                mean_scores = torch.nan_to_num(mean_scores, nan=0.0, posinf=0.0, neginf=0.0)
            mean_scores = self._final_score(mean_scores, data)

            y_eval = data.y  # evaluation labels only (after all score / polarity steps)

            pyg_auc = eval_roc_auc(y_eval, mean_scores)
            pyg_ap = eval_average_precision(y_eval, mean_scores)
            pyg_rec = eval_recall_at_k(y_eval, mean_scores, int(y_eval.sum()))
            pyg_prec = eval_precision_at_k(y_eval, mean_scores, int(y_eval.sum()))

            y_np = y_eval.cpu().numpy()
            p, r, _ = precision_recall_curve(y_np, mean_scores.cpu().numpy())
            pyg_auprc = auc(r, p)
            pyg_f1 = 2 * pyg_prec * pyg_rec / (pyg_prec + pyg_rec) if (pyg_prec + pyg_rec) > 0 else 0.0
            dm_auc = torch.tensor([float(pyg_auc)])
            dm_ap = torch.tensor([float(pyg_ap)])
            dm_rec = torch.tensor([float(pyg_rec)])
            dm_auprc = torch.tensor([float(pyg_auprc)])
            dm_f1 = torch.tensor([float(pyg_f1)])
            # Optional: keep final scores for label-free selection (CSM).
            self._last_scores = mean_scores.detach().cpu()
            del self._ensemble_scores
        else:
            dm_auc = torch.tensor(dm_auc)
            dm_ap = torch.tensor(dm_ap)
            dm_rec = torch.tensor(dm_rec)
            dm_auprc = torch.tensor(dm_auprc)
            dm_f1 = torch.tensor(dm_f1)

        print(
            "Final AUC: {:.4f}±{:.4f} ({:.4f})\t"
            "Final AP: {:.4f}±{:.4f} ({:.4f})\t"
            "Final Recall: {:.4f}±{:.4f} ({:.4f})\t"
            "Final AUPRC: {:.4f}±{:.4f} ({:.4f})\t"
            "Final F1@k: {:.4f}±{:.4f} ({:.4f})".format(
                torch.mean(dm_auc),
                torch.std(dm_auc),
                torch.max(dm_auc),
                torch.mean(dm_ap),
                torch.std(dm_ap),
                torch.max(dm_ap),
                torch.mean(dm_rec),
                torch.std(dm_rec),
                torch.max(dm_rec),
                torch.mean(dm_auprc),
                torch.std(dm_auprc),
                torch.max(dm_auprc),
                torch.mean(dm_f1),
                torch.std(dm_f1),
                torch.max(dm_f1),
            )
        )

        if bool(getattr(self, "profile_efficiency", False)):
            _sync_cuda()
            if torch.cuda.is_available():
                peak_gpu_mem_mb = float(torch.cuda.max_memory_allocated() / 1024.0 / 1024.0)
                peak_gpu_reserved_mb = float(torch.cuda.max_memory_reserved() / 1024.0 / 1024.0)
            param_count = 0
            modules_for_count = [self.ae, self.dm, self.gate_module]
            if getattr(self, "dm_proto", None) is not None:
                modules_for_count.append(self.dm_proto)
            for mod in modules_for_count:
                if mod is not None:
                    param_count += int(sum(p.numel() for p in mod.parameters()))
            num_parameters = int(param_count)

        out = {
            "auc_mean": float(torch.mean(dm_auc)),
            "auc_std": float(torch.std(dm_auc)),
            "ap_mean": float(torch.mean(dm_ap)),
            "ap_std": float(torch.std(dm_ap)),
            "rec_mean": float(torch.mean(dm_rec)),
            "rec_std": float(torch.std(dm_rec)),
            "auprc_mean": float(torch.mean(dm_auprc)),
            "auprc_std": float(torch.std(dm_auprc)),
            "f1_mean": float(torch.mean(dm_f1)),
            "f1_std": float(torch.std(dm_f1)),
            "polarity_enabled": self.polarity_enabled,
            "polarity_mode": self.polarity_mode,
            "polarity_diagnostics": self._last_polarity_diag,
        }
        if self.polarity_enabled and self.polarity_mode == "geometry":
            out["checkpoint_dir"] = os.path.abspath(ae_path)
            out["polarity_trial_decisions"] = list(self._geometry_decisions)
            out["polarity_all_raw_constant"] = bool(self._geometry_decisions) and all(
                decision == "reference_fallback" for decision in self._geometry_decisions
            )
        if os.environ.get("FMGAD_SAVE_SCORES", "0") == "1" and getattr(self, "_last_scores", None) is not None:
            out["scores"] = [float(x) for x in self._last_scores.reshape(-1).tolist()]
        if bool(getattr(self, "profile_efficiency", False)):
            out.update(
                {
                    "profile_efficiency": True,
                    "train_time_sec": float(train_time_sec) if train_time_sec is not None else None,
                    "inference_time_sec": float(inference_time_sec) if inference_time_sec is not None else None,
                    "peak_gpu_mem_mb": peak_gpu_mem_mb,
                    "peak_gpu_reserved_mb": peak_gpu_reserved_mb,
                    "num_parameters": num_parameters,
                    "num_nodes": num_nodes,
                    "num_edges": num_edges,
                    "num_features": num_features,
                    "sample_steps": int(self.sample_steps),
                }
            )
        return out

    def _train_ae_once(self, data, ae_path: str) -> int:
        if os.environ.get("FMGAD_REUSE_CHECKPOINTS", "0") == "1":
            epochs = [
                int(name[:-3])
                for name in os.listdir(ae_path)
                if name.endswith(".pt") and name[:-3].isdigit()
            ]
            if epochs:
                best_epoch = max(epochs)
                if self.verbose:
                    print(f"Reusing AE checkpoint: {best_epoch:04d}")
                return best_epoch
        if self.verbose:
            print("Training autoencoder...")

        optimizer = torch.optim.Adam(self.ae.parameters(), lr=self.ae_lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

        best_loss = float("inf")
        best_epoch = 0
        patience = 0

        x = data.x.cuda().to(torch.float32)
        edge_index = data.edge_index.cuda()
        s = to_dense_adj(edge_index, max_num_nodes=x.size(0))[0].cuda()

        for epoch in range(1, self.ae_epochs + 1):
            self.ae.train()
            optimizer.zero_grad()

            x_, s_, _ = self.ae(x, edge_index)
            score = self.ae.loss_func(x, x_, s, s_, self.ae_alpha)
            loss = torch.mean(score)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.ae.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                best_epoch = epoch
                patience = 0
                torch.save({"state_dict": self.ae.state_dict()}, os.path.join(ae_path, f"{best_epoch}.pt"))
            else:
                patience += 1
                if patience >= self.patience:
                    if self.verbose:
                        print("AE early stopping")
                    break

            if self.verbose and epoch % 50 == 0:
                print(f"AE Epoch {epoch:04d} loss={loss.item():.6f}")

        if best_epoch <= 0:
            raise RuntimeError("Autoencoder did not produce a finite training checkpoint")
        return best_epoch

    @torch.no_grad()
    def _prepare_flow_coordinates(self, data):
        """Fix the encoder, gate and scale used by both corrected flow targets."""
        self._flow_statistics = None
        if not self.corrected_flow:
            return
        self.ae.eval()
        self.ae.requires_grad_(False)
        self.gate_module.requires_grad_(False)
        z, _, _ = self._build_z(data.x.cuda().float(), data.edge_index.cuda())
        values = z.double()
        shifted = values - values[:1]
        center = shifted.mean(dim=0, keepdim=True)
        scale = shifted.std(dim=0, keepdim=True, unbiased=len(z) > 1) + 1e-8
        self._flow_statistics = ((values[:1] + center).detach(), scale.detach())

    def _normalize_clip(self, inputs: torch.Tensor) -> torch.Tensor:
        x, _, _ = self._normalize_clip_with_stats(inputs)
        return x

    def _normalize_clip_with_stats(self, inputs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.corrected_flow and self._flow_statistics is not None and inputs.size(1) == 2 * self.hid_dim:
            mean, scale = self._flow_statistics
            normalized = ((inputs.double() - mean) / scale).clamp(-10., 10.)
            return normalized.to(inputs.dtype), mean, scale
        if self.residual_mode == "stable":
            values = inputs.double()
            offset = values[:1]
            shifted = values - offset
            center = shifted.mean(dim=0, keepdim=True)
            std = shifted.std(dim=0, keepdim=True, unbiased=inputs.size(0) > 1) + 1e-8
            normalized = ((shifted - center) / std).clamp(-10.0, 10.0)
            return normalized.to(inputs.dtype), (offset + center).to(inputs.dtype), std.to(inputs.dtype)
        mean = inputs.mean(dim=0, keepdim=True)
        std = inputs.std(dim=0, keepdim=True) + 1e-8
        x = (inputs - mean) / std
        x = torch.clamp(x, -10.0, 10.0)
        return x, mean, std

    def _denormalize(self, normed: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return (normed.double() * std + mean).to(normed.dtype)

    def _train_dm_free(self, data, ae_path: str) -> torch.Tensor:
        dm_path = os.path.join(ae_path, "dm_self.pt")
        if os.environ.get("FMGAD_REUSE_CHECKPOINTS", "0") == "1" and os.path.exists(dm_path):
            state = torch.load(dm_path, map_location="cpu")
            if self.verbose:
                print("Reusing FM free checkpoint")
            return state.get("prototype")

        if self.verbose:
            print("Training FM free model...")

        fm_lr = self.lr * 0.5
        params = list(self.dm.parameters()) + [p for p in self.gate_module.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=fm_lr, weight_decay=self.wd)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

        best_loss = float("inf")
        patience = 0
        proto_h = None
        with torch.no_grad():
            x0 = data.x.cuda().to(torch.float32)
            e0 = data.edge_index.cuda()
            _, h0, _ = self._build_z(x0, e0)
            proto_h_init = torch.mean(h0, dim=0).detach()

        for epoch in range(self.diff_epochs):
            x = data.x.cuda().to(torch.float32)
            edge_index = data.edge_index.cuda()
            z, h, r_final = self._build_z(x, edge_index)

            z = self._normalize_clip(z)
            if torch.isnan(z).any() or torch.isinf(z).any():
                continue

            graph_context = torch.zeros(1, z.shape[1], device=z.device)
            loss = flow_matching_loss(
                self.dm.velocity_fn, z, graph_context, reduction="mean",
                residual_loss_weight=self.residual_loss_weight,
            )
            if torch.isnan(loss) or torch.isinf(loss):
                continue

            with torch.no_grad():
                noise = torch.randn_like(z)
                reconstructed = sample_flow_matching(self.dm.velocity_fn, noise, num_steps=10, proto=None, proto_alpha=None)
                if torch.isnan(reconstructed).any() or torch.isinf(reconstructed).any():
                    reconstructed = z.clone()
                recon_h = reconstructed[:, : self.hid_dim]

            if epoch == 0:
                proto_h = torch.mean(z[:, :self.hid_dim] if self.corrected_flow else h, dim=0).detach()
            else:
                proto_expanded = proto_h.unsqueeze(0)
                s_v = self.cos(proto_expanded, recon_h)
                weight = softmax_with_temperature(s_v, t=5).reshape(1, -1)
                proto_h = torch.mm(weight, recon_h).squeeze(0).detach()

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            optimizer.step()
            scheduler.step()

            if self.verbose and epoch % 20 == 0:
                print(f"FM-free Epoch {epoch:04d} loss={loss.item():.6f}")

            if loss.item() < best_loss:
                best_loss = loss.item()
                patience = 0
                save_dict = {
                    "state_dict": self.dm.state_dict(),
                    "prototype": proto_h,
                    "gate_state": self.gate_module.state_dict(),
                }
                torch.save(save_dict, os.path.join(ae_path, "dm_self.pt"))
            else:
                patience += 1
                if patience >= self.patience:
                    if self.verbose:
                        print("FM-free early stopping")
                    break

        if not os.path.exists(dm_path):
            if self.corrected_flow:
                raise RuntimeError("Free flow did not produce a finite training checkpoint")
            proto_fallback = proto_h if proto_h is not None else proto_h_init
            save_dict = {
                "state_dict": self.dm.state_dict(),
                "prototype": proto_fallback,
                "gate_state": self.gate_module.state_dict(),
            }
            torch.save(save_dict, dm_path)
            if self.verbose:
                print("FM-free: fallback save")

        return proto_h

    def _train_dm_proto(self, data, ae_path: str):
        proto_path = os.path.join(ae_path, "proto_dm_self.pt")
        if os.environ.get("FMGAD_REUSE_CHECKPOINTS", "0") == "1" and os.path.exists(proto_path):
            if self.verbose:
                print("Reusing FM proto checkpoint")
            return
        if self.verbose:
            print("Training FM proto model...")

        fm_lr = self.lr * 0.5
        params_proto = list(self.dm_proto.parameters()) + [p for p in self.gate_module.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params_proto, lr=fm_lr, weight_decay=self.wd)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)

        best_loss = float("inf")
        patience = 0

        for epoch in range(self.diff_epochs):
            x = data.x.cuda().to(torch.float32)
            edge_index = data.edge_index.cuda()
            z, _, _ = self._build_z(x, edge_index)
            z = self._normalize_clip(z)
            if torch.isnan(z).any() or torch.isinf(z).any():
                continue

            proto_context = self._prototype_context()
            loss = conditional_flow_matching_loss(
                self.dm_proto.velocity_fn,
                z,
                proto_context,
                t_sampling=self.flow_t_sampling,
                reduction="mean",
                proto_alpha=self.proto_alpha if self.corrected_flow or self.proto_mode == "neighbor" else None,
                residual_loss_weight=self.residual_loss_weight,
            )

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_proto, 0.5)
            optimizer.step()
            scheduler.step()

            if self.verbose and epoch % 20 == 0:
                print(f"FM-proto Epoch {epoch:04d} loss={loss.item():.6f}")

            if loss.item() < best_loss:
                best_loss = loss.item()
                patience = 0
                torch.save({"state_dict": self.dm_proto.state_dict()}, os.path.join(ae_path, "proto_dm_self.pt"))
            else:
                patience += 1
                if patience >= self.patience:
                    if self.verbose:
                        print("FM-proto early stopping")
                    break

        if not os.path.exists(proto_path):
            if self.corrected_flow:
                raise RuntimeError("Conditional flow did not produce a finite training checkpoint")
            torch.save({"state_dict": self.dm_proto.state_dict()}, proto_path)
            if self.verbose:
                print("FM-proto: fallback save")

    def sample(self, proto_model, free_model, data, *, predict_only=False):
        self.ae.eval()
        if proto_model is not None:
            proto_model.eval()
        free_model.eval()

        proto_net = proto_model.velocity_fn if proto_model is not None else None
        free_net = free_model.velocity_fn

        x = data.x.cuda().to(torch.float32)
        edge_index = data.edge_index.cuda()

        z_data, _, _ = self._build_z(x, edge_index)
        z0, coordinate_mean, coordinate_scale = self._normalize_clip_with_stats(z_data)
        # Decouple inference randomness from training duration / early stopping.
        # The same trained checkpoint must produce the same score regardless
        # of how many random numbers were consumed during training.
        inference_seed = int(os.environ.get("FMGAD_INFERENCE_SEED", "1729"))
        noise_gen = torch.Generator(device=z0.device)
        noise_gen.manual_seed(inference_seed)
        noise = torch.randn(z0.shape, device=z0.device, dtype=z0.dtype, generator=noise_gen)

        proto_context = None
        if bool(getattr(self, "use_proto", True)) and self.proto is not None:
            proto_context = self._prototype_context()

        s = to_dense_adj(edge_index, max_num_nodes=x.size(0))[0].cuda()

        num_steps = max(1, int(self.sample_steps))
        if bool(getattr(self, "use_proto", True)) and proto_net is not None and proto_context is not None:
            reconstructed = sample_flow_matching_free(
                proto_net,
                free_net,
                noise,
                num_steps,
                proto=proto_context,
                proto_alpha=self.proto_alpha,
                weight=self.weight,
            )
        else:
            # Hard no-proto: free-only velocity branch for inference.
            reconstructed = sample_flow_matching(
                free_net,
                noise,
                num_steps=num_steps,
                proto=None,
                proto_alpha=None,
            )

        if self.corrected_flow:
            reconstructed = self._denormalize(reconstructed, coordinate_mean, coordinate_scale)
        h_hat = reconstructed[:, : self.hid_dim]
        x_, s_ = self.ae.decode(h_hat, edge_index)
        score_recon = self.ae.loss_func(x, x_, s, s_, self.ae_alpha)

        raw_score = score_recon
        score = raw_score

        if getattr(self, "use_score_smoothing", False) and edge_index.numel() > 0:
            score = smooth_scores_by_graph(score, edge_index, self.score_smoothing_alpha, score.device)

        if predict_only:
            return score.detach().cpu(), self._final_score(score, data).detach().cpu()
        if not bool(getattr(self, "ensemble_score", False)):
            score = self._final_score(score, data)

        # Ground-truth labels: evaluation only (must not affect score path above).
        y_eval = data.y.bool()

        scores_cpu = score.detach().cpu()
        if torch.isnan(scores_cpu).any() or torch.isinf(scores_cpu).any():
            scores_cpu = torch.nan_to_num(scores_cpu, nan=0.0, posinf=0.0, neginf=0.0)
        pyg_auc = eval_roc_auc(y_eval, scores_cpu)
        pyg_ap = eval_average_precision(y_eval, scores_cpu)
        pyg_rec = eval_recall_at_k(y_eval, scores_cpu, int(y_eval.sum()))
        pyg_prec = eval_precision_at_k(y_eval, scores_cpu, int(y_eval.sum()))
        p, r, _ = precision_recall_curve(y_eval.numpy(), scores_cpu.numpy())
        pyg_auprc = auc(r, p)

        if (pyg_prec + pyg_rec) > 0:
            f1_at_k = 2 * pyg_prec * pyg_rec / (pyg_prec + pyg_rec)
        else:
            f1_at_k = 0.0

        if self.verbose:
            print(
                "steps:{},pyg_AUC: {:.4f}, pyg_AP: {:.4f}, pyg_Recall: {:.4f}, F1@k: {:.4f}, AUPRC: {:.4f}".format(
                    num_steps, pyg_auc, pyg_ap, pyg_rec, f1_at_k, pyg_auprc
                )
            )

        if getattr(self, "ensemble_score", False):
            return float(pyg_auc), float(pyg_ap), float(pyg_rec), float(pyg_auprc), float(f1_at_k), scores_cpu.clone()
        return float(pyg_auc), float(pyg_ap), float(pyg_rec), float(pyg_auprc), float(f1_at_k)
