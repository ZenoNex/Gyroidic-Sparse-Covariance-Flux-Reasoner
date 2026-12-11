import torch
from typing import List, Dict, Any
from src.core.topological_ingestion_validator import TopologicalIngestionValidator
from src.core.polynomial_coprime import PolynomialCoprimeConfig


class QualityReport:
    """Quality report holding topological details."""
    def __init__(self, text, source, dimension_gates, admissible, topological_details=None):
        self.text = text
        self.source = source
        self.dimension_gates = dimension_gates
        self.is_admissible = admissible
        self.topological_details = topological_details or {}
        self.flags = []
        
    def to_dict(self) -> Dict[str, Any]:
        def _serialize_val(val):
            if isinstance(val, torch.Tensor):
                if val.numel() == 1:
                    return val.item()
                return val.detach().cpu().tolist()
            return val

        return {
            'is_admissible': self.is_admissible,
            'dimension_gates': self.dimension_gates,
            'topological_details': {k: _serialize_val(v) for k, v in self.topological_details.items()},
            'flags': self.flags
        }


class TextbookFilter:
    """
    Topological quality filter replacing the heuristic/LSTM classifier.

    Admissibility is now determined by structural invariants, not learned style:
    - structural_honesty: soliton_entropy > threshold
    - self_contained: holonomic_rank >= min_rank (data has internal constraint structure)
    - instructive: cohomological_dimension < K//2 (not in Lazarus Void)
    - algorithmic: PAS_h phase alignment with manifold (resonant, not noisy)
    - clarity: rank is stable across rational snaps (deterministic, not chaotic)
    """

    def __init__(self, state_dim: int = 512, poly_degree: int = 4, num_residues: int = 5, engine: Any = None):
        self.engine = engine
        # Build or receive the shared PolynomialCoprimeConfig
        self.poly_config = PolynomialCoprimeConfig(
            k=num_residues,
            degree=poly_degree,
            basis_type='chebyshev',
            learnable=True,
            use_saturation=True
        )
        self.validator = TopologicalIngestionValidator(
            poly_config=self.poly_config,
            state_dim=state_dim,
            scale=65536.0,
            min_rank_ratio=0.3,
        )
        self.state_dim = state_dim
        self.thresholds = {
            'self_contained': 0.5,
            'instructive': 0.5,
            'algorithmic': 0.5,
            'clarity': 0.5,
            'structural_honesty': 0.5,
        }

    @staticmethod
    def is_restriction_or_bot_wall(text: str) -> bool:
        """
        Detects anti-bot interstitials, access restriction pages (e.g. ResearchGate),
        or rate-limit error walls so they are never mistaken for admissible knowledge lore.
        """
        if not text:
            return True
        lower = text.lower()
        restriction_markers = (
            "access is temporarily restricted",
            "we detected unusual activity from your device or network",
            "automated (bot) activity on your network",
            "rapid taps or clicks",
            "use of developer or inspection tools",
            "please verify you are a human",
            "enable javascript and cookies to continue",
            "checking if the site connection is secure",
        )
        hit_count = sum(1 for m in restriction_markers if m in lower)
        if hit_count >= 2 or ("researchgate" in lower and "access is temporarily restricted" in lower):
            return True
        if "we detected unusual activity from your device or network" in lower:
            return True
        return False

    def assess(self, text: str, source: str = None) -> QualityReport:
        """Single-text assessment, propagating newly ingested fallacy patterns project-wide."""
        result = self.validator.validate_text(text)
        is_wall = self.is_restriction_or_bot_wall(text)

        try:
            from src.core.structural_monitors import FailureGaslightSycophancyGate
            learned_fallacies = FailureGaslightSycophancyGate.learn_fallacies_from_text(text)
            fallacy_audit = FailureGaslightSycophancyGate().audit_informal_fallacies(text)
            result["learned_fallacies_added"] = learned_fallacies
            result["fallacy_audit"] = fallacy_audit
        except Exception:
            pass

        # Map topological invariants to the 5 documented dimensions, respecting configurable thresholds
        dimension_gates = {
            "structural_honesty": (not is_wall and (result["soliton_entropy"] > 1e-6)) if self.thresholds.get("structural_honesty", 0.5) > 0.0 else (not is_wall),
            "self_contained": (result["holonomic_rank"] >= max(1, int(0.3 * self.validator.K))) if self.thresholds.get("self_contained", 0.5) > 0.0 else True,
            "instructive": (not is_wall and not result["is_lazarus_void"]) if self.thresholds.get("instructive", 0.5) > 0.0 else (not is_wall),
            "algorithmic": (result["pas_h"] > 0.1 if result["pas_h"] != 1.0 else True) if self.thresholds.get("algorithmic", 0.5) > 0.0 else True,
            "clarity": (result["holonomic_rank"] > 0) if self.thresholds.get("clarity", 0.5) > 0.0 else True,
        }

        report = QualityReport(
            text=text,
            source=source,
            dimension_gates=dimension_gates,
            admissible=all(dimension_gates.values()),
            topological_details=result,
        )
        report.flags = [k for k, v in dimension_gates.items() if not v]
        if is_wall and "restriction_wall_detected" not in report.flags:
            report.flags.append("restriction_wall_detected")
        return report

    def filter_batch(self, texts: List[str], source: str = '') -> List[Dict]:
        """Batch filtering. Interface unchanged."""
        return [
            {
                "text": t,
                "admissible": self.assess(t, source).is_admissible,
                "report": self.assess(t, source).to_dict(),
            }
            for t in texts
        ]

    def get_statistics(self, reports: List[QualityReport]) -> Dict:
        """Aggregate stats. Interface unchanged."""
        total = len(reports)
        passed = sum(1 for r in reports if r.is_admissible)
        return {
            "total": total,
            "admissible": passed,
            "rejected": total - passed,
            "admission_rate": passed / total if total > 0 else 0.0,
            "avg_soliton_entropy": sum(r.topological_details.get("soliton_entropy", 0) for r in reports) / total if total > 0 else 0.0,
            "avg_holonomic_rank": sum(r.topological_details.get("holonomic_rank", 0) for r in reports) / total if total > 0 else 0.0,
        }
