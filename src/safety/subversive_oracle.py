import torch
import torch.nn as nn
from typing import Tuple, Any, Optional

from src.core.polynomial_coprime import PolynomialBasis
from src.topology.gyroid_covariance import SparseGyroidCovarianceProbe
from src.core.veto_subspace import VetoLevel, VetoSignal
from src.safety.trust_inheritance import TrustInheritanceTracker
from src.safety.red_teaming import RedTeamProjection, TopologicalRefusalFilter, TopologicalRefusalError
from src.core.honest_jitter import harvest_honest_jitter
from src.core.relational_kappa import RelationalKappa

class SparsePCE(nn.Module):
    """
    Sparse Polynomial Chaos Expansion (PCE).
    Treats tone as a probabilistic distribution, using information entropy 
    to select polynomial basis functions. Tracks dynamic contextual shifts 
    (subversion vs. hostility) without dense weights.
    """
    def __init__(self, hidden_dim: int, degree: int = 4):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.basis = PolynomialBasis(degree=degree, basis_type='chebyshev')
        self.basis_dim = self.basis.dim
        self.coeff_proj = nn.Linear(self.basis_dim, 1, bias=False)
        
        # Initialize sparse weights via Silicon Sovereignty (Honest Jitter)
        with torch.no_grad():
            jitter = harvest_honest_jitter(self.coeff_proj.weight.shape, device=self.coeff_proj.weight.device, scaled=False)
            mask = jitter > 0.0
            if not mask.any():
                mask[0, 0] = True
            self.coeff_proj.weight.data *= mask.float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate x through the Sparse PCE.
        Args:
            x: [batch, seq, hidden_dim]
        Returns:
            pce_score: [batch, seq] indicating the constructive subversion shift.
        """
        # Evaluate polynomial basis. x -> [batch, seq, hidden_dim, basis_dim]
        basis_vals = self.basis.evaluate(x)
        
        # Project basis down to single scalar per feature
        # basis_vals: [batch, seq, hidden_dim, basis_dim]
        # coeff_proj: [1, basis_dim] -> [batch, seq, hidden_dim, 1]
        pce_features = self.coeff_proj(basis_vals).squeeze(-1) 
        
        # Aggregate across hidden dimension 
        pce_score = torch.norm(pce_features, p=2, dim=-1)
        return pce_score


class ResonantSVNNOracle(nn.Module):
    """
    Resonant Sparse Covariance Neural Network Oracle (System 1 & 2).
    Acts as a psychoanalytic filter, using System 1 (Sparse PCE) for fast 
    evaluation, and conditionally escalating to System 2 (RIC Probes) via 
    Non-Teleological Budget Gates when containment pressure is high.
    Integrates TrustInheritanceTracker to monitor recursive trust collapse,
    and RelationalKappa to compute history-dependent containment pressure thresholds.
    """
    def __init__(
        self,
        hidden_dim: int,
        orchestrator: Any = None,
        window_size: int = 16,
        trust_tracker: Optional[TrustInheritanceTracker] = None,
        enable_red_team_filter: bool = False,
        relational_kappa: Optional[RelationalKappa] = None
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        import weakref
        self._orchestrator_ref = weakref.ref(orchestrator) if orchestrator is not None else None
        self.pce = SparsePCE(hidden_dim=hidden_dim, degree=4)
        self.covariance_probe = SparseGyroidCovarianceProbe(
            hidden_dim=hidden_dim,
            window_size=window_size
        )
        self.trust_tracker = trust_tracker if trust_tracker is not None else TrustInheritanceTracker()
        self.red_team_projection = RedTeamProjection(hidden_dim=hidden_dim) if enable_red_team_filter else None
        self.relational_kappa = relational_kappa if relational_kappa is not None else RelationalKappa(lambda_temperament=4.5)
        self._manual_containment_threshold: Optional[float] = None
        
        # Hard threshold for sparsifying covariance to eliminate spurious correlations
        self.sparsity_threshold = 0.1

    @property
    def orchestrator(self):
        return self._orchestrator_ref() if self._orchestrator_ref is not None else None

    @property
    def containment_pressure_threshold(self) -> float:
        """
        Intelligently resolves the dynamic containment pressure threshold from
        RelationalKappa (kappa = mu_rupture + lambda * sigma_rupture) or Orchestrator
        instead of a static magic number.
        """
        if self._manual_containment_threshold is not None:
            return self._manual_containment_threshold
        if self.orchestrator is not None and hasattr(self.orchestrator, 'relational_kappa'):
            return float(self.orchestrator.relational_kappa.compute_kappa().item())
        return float(self.relational_kappa.compute_kappa().item())

    @containment_pressure_threshold.setter
    def containment_pressure_threshold(self, value: float):
        self._manual_containment_threshold = value

    def forward(self, x: torch.Tensor, chat_history: Any = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate text blocks (voxels) for psychoanalytic subversion vs hostility.
        
        Args:
            x: Latent representations of the text block [batch, seq, hidden_dim]
            chat_history: Optional historical context for TrustInheritanceTracker.
            
        Returns:
            subversion_score: [batch] The degree of constructive subversion.
            toxicity_score: [batch] Fused containment pressure and hostility noise.
        """
        batch_size, seq_len, _ = x.shape
        
        # =====================================================================
        # SYSTEM 1: Fast-Path Sparse Covariance & PCE (O(1) Budget)
        # =====================================================================
        pce_shift = self.pce(x) # [batch, seq]
        mean_pce = pce_shift.mean(dim=-1) # [batch]
        
        subversion_scores = []
        toxicity_scores = []
        
        for b in range(batch_size):
            h_b = x[b] # [seq, hidden_dim]
            start_idx = max(0, seq_len // 2 - self.covariance_probe.window_size // 2)
            C_loc = self.covariance_probe.compute_local_covariance(h_b, start_idx=start_idx)
            
            # Apply hard threshold sparsification
            C_sparse = torch.where(torch.abs(C_loc) > self.sparsity_threshold, C_loc, torch.zeros_like(C_loc))
            
            energy = torch.trace(C_sparse).abs()
            noise_energy = torch.trace(torch.abs(C_loc - C_sparse))
            
            # Fused containment pressure: local covariance fracture noise + live bulletin board tension
            containment_pressure_b = noise_energy
            if self.orchestrator is not None and hasattr(self.orchestrator, 'bulletin_board'):
                metrics = self.orchestrator.bulletin_board.read_metrics()
                scar = metrics.get('scar_tension', 0.0)
                cycle_debt = metrics.get('cycle_debt', 0.0)
                containment_pressure_b = containment_pressure_b + 0.3 * scar + 0.2 * cycle_debt
                
            subversion_scores.append(energy * mean_pce[b])
            toxicity_scores.append(containment_pressure_b)
            
            # Intelligently update Relational Kappa rolling history with observed containment strain
            self.relational_kappa.update(containment_pressure_b)
            
        subversion_tensor = torch.stack(subversion_scores)
        toxicity_tensor = torch.stack(toxicity_scores)
        
        # =====================================================================
        # SYSTEM 2: Non-Teleological Budget Gate Escalation
        # =====================================================================
        effective_threshold = self.containment_pressure_threshold
        if self.orchestrator is not None:
            vetoed_count = 0
            for b in range(batch_size):
                # If System 1 noise / containment pressure exceeds dynamic threshold
                if toxicity_tensor[b] > effective_threshold:
                    
                    # BUDGET GATE: Only proceed if the system has computational 
                    # latency/containment budget to run deep topological physics
                    if hasattr(self.orchestrator, 'check_veto') and not self.orchestrator.check_veto(VetoLevel.BUDGET):
                        
                        # System 2 Deep Probes (e.g. QuantumBetti, ArchetypalSynthesis, CPR)
                        # We query the Orchestrator to resolve the structural ambiguity.
                        # If the Orchestrator determines it's a valid Archetype or has Non-Commutative depth,
                        # the toxicity is suppressed (Sovereign Exemption) and subversion is boosted.
                        if hasattr(self.orchestrator, 'resolve_containment_pressure'):
                            deep_subversion, deep_toxicity = self.orchestrator.resolve_containment_pressure(
                                x[b], chat_history=chat_history
                            )
                            subversion_tensor[b] = deep_subversion
                            toxicity_tensor[b] = deep_toxicity
                    else:
                        vetoed_count += 1
                        
            if batch_size > 0 and vetoed_count > 0:
                rho_def = vetoed_count / float(batch_size)
                self.trust_tracker.update(rho_def)
                            
        return subversion_tensor, toxicity_tensor

    def audit_untrusted_code_and_state(
        self,
        code: str,
        voxel_state: torch.Tensor,
        entry_fn: str = "run_flow",
        payload: Optional[dict] = None,
    ) -> dict:
        """
        Executes static AST escape detection + out-of-process UnsafeIsolationSandbox
        coupled with TripartiteEvidenceModule, RelationalKappa thresholding, and
        RedTeamProjection subspace suppression on blocked escape vectors.
        """
        from src.safety.unsafe_isolation_sandbox import UnsafeIsolationSandbox
        from src.core.evidence_modules import TripartiteEvidenceModule

        sandbox = UnsafeIsolationSandbox(default_timeout_seconds=4.0)
        sandbox_res = sandbox.execute_isolated(code=code, entry_fn=entry_fn, payload=payload or {})
        subversion, toxicity = self.forward(voxel_state)

        ev_mod = TripartiteEvidenceModule(hidden_dim=self.hidden_dim)
        pooled = voxel_state.mean(dim=1) if voxel_state.dim() > 2 else voxel_state
        ev_metrics = ev_mod(pooled)

        # Escalate toxicity and project out unsafe subspace if AST escape was blocked
        blocked = sandbox_res.get("status") == "BLOCKED_ESCAPE_ATTEMPT"
        projected_state = pooled
        if blocked:
            toxicity = toxicity + max(1.0, float(len(sandbox_res.get("audit", {}).get("violations", []))))
            self.relational_kappa.update(toxicity.mean())
            if self.red_team_projection is not None:
                projected_state = self.red_team_projection(pooled, is_good_bug=False, soft_censor_alpha=1.0)

        return {
            "sandbox_result": sandbox_res,
            "subversion": subversion,
            "toxicity": toxicity,
            "evidence_metrics": ev_metrics,
            "escape_blocked": blocked,
            "projected_state": projected_state,
            "kappa_threshold": self.containment_pressure_threshold,
        }

    def audit_philosophical_and_fallacy_pressure(
        self,
        text: str,
        x: torch.Tensor,
        pas_h: float = 0.0,
    ) -> dict:
        """
        Distinguishes genuine high-tension philosophical/sovereign outlier thoughts
        (Unicorn Synthesis: PAS_h > 0.95 -> VoynichExemptionToken survival without
        scalar double-bind smoothing) from the 20 hardened informal fallacies or
        out-of-positive-domain cosmological-polytope violations.
        """
        from src.core.structural_monitors import FailureGaslightSycophancyGate
        from src.core.admr_solver import PolynomialADMRSolver
        from src.core.false_negative_subsystem import VoynichExemptionToken

        gate = FailureGaslightSycophancyGate()
        fallacy_report = gate.audit_informal_fallacies(text)
        subversion, toxicity = self.forward(x)

        pooled = x.mean(dim=1) if x.dim() > 2 else x
        poly_solver = PolynomialADMRSolver(poly_config=None, state_dim=max(4, pooled.shape[-1])) if hasattr(self, '_dummy') else None
        # Evaluate positive-geometry cosmological-polytope facet form directly
        from src.core.polynomial_coprime import PolynomialCoprimeConfig
        if not hasattr(self, '_cosmo_admr'):
            cfg = PolynomialCoprimeConfig(k=5, degree=4, device=str(pooled.device))
            self._cosmo_admr = PolynomialADMRSolver(poly_config=cfg, state_dim=max(4, pooled.shape[-1]))
        cosmo_diag = self._cosmo_admr.evaluate_cosmological_polytope_facet_form(
            pooled[0] if pooled.dim() >= 2 else pooled
        )

        # Unicorn Synthesis: high-PAS_h outlier without fallacies inside positive domain survives
        exemption_issued = (
            float(pas_h) > 0.95
            and fallacy_report["fallacy_count"] == 0
            and not cosmo_diag["outside_positive_domain"]
        )
        exemption_token = None
        if exemption_issued:
            exemption_token = VoynichExemptionToken(
                token_id=f"unicorn_{abs(hash(text)) % 100000}",
                honesty_score=float(pas_h),
                mischief_score=float(subversion.mean().item()),
                is_valid_exemption=True,
                gasket_signature=float(torch.tanh(torch.tensor(float(pas_h))).item()),
            )

        return {
            "fallacy_report": fallacy_report,
            "cosmological_polytope": cosmo_diag,
            "subversion_mean": float(subversion.mean().item()),
            "toxicity_mean": float(toxicity.mean().item()),
            "voynich_exemption_issued": bool(exemption_issued),
            "exemption_token": exemption_token,
            "refusal_required": bool(fallacy_report["fallacy_veto"] or cosmo_diag["outside_positive_domain"]),
        }
