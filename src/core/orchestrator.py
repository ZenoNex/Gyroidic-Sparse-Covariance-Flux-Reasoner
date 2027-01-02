"""
Universal System Orchestrator: The Equation-Object Driver.

Coordinates the transition between 'Play' (Goo) and 'Seriousness' (Prickles)
using logical primitives:
- phi: non-dominant co-presence (Love Vector)
- mod: truth branching (CRT)
- bot: discrete rupture (Failure Token)
- Psi: orientation-reversal (Gluing)

RIC-SRI Integration (Equations 1-10):
- Fibonacci Resonance Entropy (Eq 1.2)
- CPR Condition (Eq 7)
- Integrated Emergence Condition (Eq 10)
"""

import torch
import torch.nn as nn
import math
from typing import Dict, Tuple, Optional, Any, List, Union, Callable

from src.core.love_vector import LoveVector
from src.core.failure_token import FailureToken, RuptureFunctional
from src.core.gluing_operator import GluingOperator
import torch.nn.functional as F
from src.core.honest_jitter import harvest_honest_jitter
from src.core.unknowledge_flux import EntropicMischiefProbe, NostalgicLeakFunctional
from src.core.non_ergodic_entropy import HybridLassoQuantizer
from src.topology.hyper_ring import RecurrentHyperRingConnectivity
from src.core.fgrt_primitives import FibonacciResonanceEntropy, CoherentPrimeResonance
from src.core.polychoron_quantization import Polychoron600Quantizer
from src.core.deflagration_scout import OmipedialDeflagrator
from src.core.erosion_filter import TopologicalErosionFBM
from src.core.valence_drive import ValenceFunctional
from src.core.leontief_governor import LeontiefGovernor
from src.core.collapse_poisoner import CollapsePathPoisoner
from src.core.spectral_coherence_repair import SpectralCoherenceCorrector, BezoutCoefficientRefresh, apply_energy_based_stabilization
from src.core.number_theoretic_stabilizer import NumberTheoreticStabilizer, create_number_theoretic_stabilizer

from src.core.structural_monitors import AntiScalingMonitor, MetaInfraIntraMonitor, FailureGaslightSycophancyGate
from src.core.jspace_pca_mapper import JSpacePCAMapper
from src.core.federated_router import OpenRouterClient, FederatedNetworkMonitor
from src.models.introspection_head import IntrospectionHead
from src.safety.trust_inheritance import TrustInheritanceTracker
from src.safety.red_teaming import RedTeamProjection, TopologicalRefusalFilter
from src.core.quantum_tda import QuantumBettiApproximator
from src.core.audience_mapping import AudienceProjection
from src.core.bulletin_board import BulletinBoard
from src.core.noncommutativity_curvature import NonCommutativityCurvature
from src.core.manifold_time import TwoCopsSchedule
from src.core.archetype_engines import ArchetypalSynthesisEngine
from src.models.modular_attention import ModularAttention, ModularTransformerLayer
from src.topology.gyroid_covariance import SparseGyroidCovarianceProbe
from src.models.diegetic_heads import AutoeclecticResponderHead, DataAssociationLayer
from src.surrogates.calm_predictor import CALM
from src.core.polynomial_coprime import PolynomialCoprimeConfig
from src.core.hardware_monitor import has_compute_affordance, ComputeAffordanceType


class GeneralUserAliasTracker(nn.Module):
    """
    Tracks and biases the topology to understand and preserve general user human aliases
    and any non-human AI archetypes they inspire.
    """
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        # Projector for user alias resonance
        self.alias_projector = nn.Linear(dim, dim)
        # Projector for inspired AI archetypes resonance
        self.archetype_projector = nn.Linear(dim, dim)
        
    def forward(self, state: torch.Tensor, is_alias_active: bool, is_archetype_active: bool) -> torch.Tensor:
        delta = torch.zeros_like(state)
        if is_alias_active:
            delta = delta + 0.1 * self.alias_projector(state)
        if is_archetype_active:
            delta = delta + 0.1 * self.archetype_projector(state)
        return state + delta


class UniversalOrchestrator(nn.Module):
    """
    Holistic governor of the Gyroidic Sparse Covariance Flux Reasoner.
    """
    def __init__(
        self,
        dim: int = 32,
        fossil_threshold: float = 0.8,
        mischief_threshold: float = 0.5,
        play_volition_ratio: float = 0.15,
        device: Optional[Union[str, torch.device]] = None,
        hidden_dim: Optional[int] = None,
        lightweight: Optional[bool] = None,
    ):
        super().__init__()
        import os as _os
        self.lightweight = (_os.environ.get("Sovereign_Disable_Background", "0") == "1") if lightweight is None else bool(lightweight)
        self.dim = hidden_dim if hidden_dim is not None else dim
        self.fossil_threshold = fossil_threshold
        self.mischief_threshold = mischief_threshold
        self.play_volition_ratio = play_volition_ratio

        # Compute Affordance Governance
        from src.core.hardware_monitor import (
            has_compute_affordance,
            get_affordance_gauges,
            get_compute_affordance_telemetry,
            get_thermal_affordance,
            ComputeAffordanceType,
            audit_windows_task_scheduling,
            govern_task_priority,
            get_scheduler_telemetry
        )
        self.check_affordance = has_compute_affordance
        self.get_affordance_gauges = get_affordance_gauges
        self.get_affordance_telemetry = get_compute_affordance_telemetry
        self.audit_windows_task_scheduling = audit_windows_task_scheduling
        self.govern_task_priority = govern_task_priority
        self.get_scheduler_telemetry = get_scheduler_telemetry
        
        # Dynamical phase transition thresholds (previously hardcoded)
        self.theta_L = 0.85
        self.epsilon_drift = 0.05
        self.mu_CI = 0.1
        self.micro_steps = 8 # Default N micro-steps
        
        # 1. Logical Primitives
        self.love = LoveVector(dim)
        
        # Archetype Generation: Nostalgic Leak (_l: H -> R^{D+1})
        self.nostalgic_leak = NostalgicLeakFunctional(fossil_dim=dim)
        # Subspace Projection: Isolate archetype concealment to prevent aggressive logic corruption
        self.leak_projector = nn.Linear(1, dim)
        with torch.no_grad():
            nn.init.orthogonal_(self.leak_projector.weight)
            self.leak_projector.bias.zero_()
        
        # Bulletin Board for Fast/Slow cop force exchange
        self.bulletin_board = BulletinBoard(size=dim)
        self.curvature_engine = NonCommutativityCurvature(dim=dim)
        self.schedule = TwoCopsSchedule(macro_steps=self.micro_steps)
        
        # Buffer for internal shadow logs (ouroboros ingestion loop)
        self.shadow_logs = []
        
        # --- V3.127 MANDATORY ALIGNMENT ---
        with torch.no_grad():
            l_data = self.love.L.data
            self.love.L.data = (l_data / l_data.norm().clamp(min=1e-8)) * 3.127
            print(f'--- [ALIGNMENT] Love Vector Anchored: {self.love.L.norm():.3f} ---')
        self.gluer = GluingOperator(dim)
        self.rupture_fn = RuptureFunctional()
        
        # Topological Gyrocompass (Convexity shield & True North locator)
        from src.core.topological_gyrocompass import TopologicalGyrocompass
        self.gyrocompass = TopologicalGyrocompass(state_dim=dim, love_dim=max(1, dim // 4), device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        
        # 2. Hyper-Ring: Non-Euclidean Neural Connectivity
        # We treat 'num_polytopes' as a constant or based on K
        self.hyper_ring = RecurrentHyperRingConnectivity(num_polytopes=5)
        
        # 2. Dynamics & Asymptotics
        self.mischief_probe = EntropicMischiefProbe()
        self.quantizer = Polychoron600Quantizer()
        from src.core.context_aware_quantizer import ContextAwareQuantizer
        self.caq = ContextAwareQuantizer(dim=dim, max_depth=33)
        self._last_boundary_state = None
        from src.core.feature_preservation import FeaturePreservationProjection
        self.feature_preservation = FeaturePreservationProjection(dim=dim)
        
        from src.topology.unknowledge_domain import ParadoxHardeningGate
        self.paradox_gate = ParadoxHardeningGate()
        
        # Canonical Spectral Coherence Repair & Bezout CRT Refresh
        self.spectral_corrector = SpectralCoherenceCorrector()
        self.bezout_refresh = BezoutCoefficientRefresh(num_functionals=5, poly_degree=12)
        self.number_theoretic_stabilizer = NumberTheoreticStabilizer(state_dim=self.dim)
        
        self.deflagrator = OmipedialDeflagrator()
        
        # 2b. Valence Drive (Manifold Hunger)
        # Closes the severed nerve: DeflagrationScout -> ValenceFunctional -> ADMR
        self.valence = ValenceFunctional(decay=0.99, hunger_scale=1.0)
        self.valence_functional = self.valence  # Canonical alias for governor resolution
        
        # 2c. Leontief Governance (Cascading Cost Check)
        # Computes (I-A)^{-1} from ADMR transition matrices to verify
        # supply-chain feasibility before committing resources.
        self.leontief = LeontiefGovernor(state_dim=dim, neumann_terms=12)
        
        # 2d. Cycle Debt Tracker (Topological Boredom)
        self.stress_tester = CollapsePathPoisoner(hidden_dim=dim, cycle_history_size=100)
        
        # 2e. Topological Yield & Approximation (Phase 4 Integration)
        from src.topology.approximate_ph import ApproximatePHProbe
        from src.core.relational_kappa import RelationalKappa
        from src.core.non_dual_coin import TripsodicLedger, CerumenPotWallet, ChernSimonsValidator
        
        self.approx_ph = ApproximatePHProbe(signature_size=min(10, dim))
        self.relational_kappa = RelationalKappa()
        
        # Economic Topology / Yield Stress
        self.tripsodic_ledger = TripsodicLedger(base_volume=1000.0)
        _device = torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = _device
        self.sys1_wallet = CerumenPotWallet(dim=dim, device=_device)
        self.sys2_wallet = CerumenPotWallet(dim=dim, device=_device)
        self.chern_simons_validator = ChernSimonsValidator(yield_criteria=2.5)
        
        # Phase 6: Topographical memory via FBM erosion
        self.erosion_filter = TopologicalErosionFBM(octaves=4, persistence=0.6)
        
        # Agent Smith Protocol: Learnable entropy expansion
        from src.core.honest_jitter import AgentSmithEngine, _AGENT_SMITH_ENGINE
        if _AGENT_SMITH_ENGINE is not None:
            self.agent_smith = _AGENT_SMITH_ENGINE
        else:
            self.agent_smith = AgentSmithEngine(device=_device)
            
        # Fractal Meta-Functional: Adaptive structural pressure
        from src.core.fractal_meta_functional import FractalMetaFunctional
        self.fractal_meta_functional = FractalMetaFunctional(dim=dim)
        self.register_buffer('meta_state_prev', torch.zeros(1, dim))
        
        # EMA for flux prediction in deflagration scout
        self.register_buffer('expected_flux', torch.zeros(1))
        
        # 3. Manifold Clock (Inverse Temperature dt)
        self.register_buffer('dt', torch.tensor(1.0))
        self.register_buffer('iteration', torch.tensor(0, dtype=torch.long))
        
        # 4. RIC-SRI Primitives (Eqs 1.2, 7)
        self.fib_entropy = FibonacciResonanceEntropy(num_oscillators=min(dim, 20))
        self.cpr_gate = CoherentPrimeResonance(theta_cpr=0.7, num_primes=min(dim, 20))
        
        # Hunger state: tracks the most recent manifold hunger for downstream use
        self.register_buffer('current_hunger', torch.tensor(0.0))
        self.register_buffer('cpr_satisfied', torch.tensor(False))

        # 5. Phase 14: Safety & Metaphysics Monitors
        self.trust_tracker = TrustInheritanceTracker()
        self.anti_scaling_monitor = AntiScalingMonitor()
        self.incommensurativity_monitor = MetaInfraIntraMonitor()
        self.sycophancy_gate = FailureGaslightSycophancyGate()
        self.introspection = IntrospectionHead(hidden_dim=dim)
        from src.core.daqf_operator import DAQUFOperator
        self.daquf_operator = DAQUFOperator(num_fossils=16, fossil_dim=dim, device=_device)
        
        # 5b. Subversive Oracle & Tripartite Evidence Probes (Safety Island Rehybridization)
        from src.core.evidence_modules import TripartiteEvidenceModule
        from src.safety.subversive_oracle import ResonantSVNNOracle
        self.evidence_module = TripartiteEvidenceModule(hidden_dim=dim)
        self.subversive_oracle = ResonantSVNNOracle(hidden_dim=dim, orchestrator=self)
        
        # 5c. J-Space PCA Mapper & Jacobian Lens
        self.jspace_mapper = JSpacePCAMapper(n_components=min(10, dim))
        
        # 6. Archetypal Synthesis Governor (The "Mandy/Billy" Logic / TADC)
        # Share a single SuperposedTagStacker across orchestrator, archetype_governor, and memory_palace
        from src.core.superposed_tag_stacker import SuperposedTagStacker
        from src.core.archetype_engines import ArchetypalSynthesisEngine
        self.tag_stacker = SuperposedTagStacker(state_dim=dim)
        self.archetype_governor = ArchetypalSynthesisEngine(dim, tag_stacker=self.tag_stacker)
        self.red_team_projector = RedTeamProjection(hidden_dim=dim)
        self.topological_refusal = TopologicalRefusalFilter(value_gap_threshold=0.5)
        self.quantum_betti = QuantumBettiApproximator()
        from src.topology.speculative_homology import SpeculativeHomologyEngine
        self.speculative_homology = SpeculativeHomologyEngine(feature_dim=dim)
        self.audience_projector = AudienceProjection(input_dim=dim, audience_dim=dim)
        
        # 6a. Recurrent Core / Feature Scar Cell (Dynamic Polymorphic Cell Factory)
        from src.core.fgrt_rnn_cells import create_fgrt_rnn_cell
        self.rnn_core = create_fgrt_rnn_cell(cell_type='feature_scar', input_dim=dim, hidden_dim=dim)
        
        # 6b. General User Alias Tracking (User/AI Friction Anchor)
        self.alias_tracker = GeneralUserAliasTracker(dim)
        
        # 6c. Dyadic Non-Commutative Transfer Map & Commutator Oracle
        from src.core.dyadic_transfer import DyadicTransferMap, CommutatorOracle
        self.dyadic_transfer = DyadicTransferMap(num_tasks=8, embedding_dim=dim)
        self.commutator_oracle = CommutatorOracle(self.dyadic_transfer)
        
        # 7. Diegetic Responder (The "Larynx" & "Scars")
        from src.models.diegetic_heads import ResonanceLarynx
        self.larynx = ResonanceLarynx(dim)
        
        self.prev_pas = 0.0 # Temporal anchor for drift check
        
        # 7.4 Topological Manifold Invariants & Geodesic Metrics
        from src.topology.gyroid_differentiation import ForbiddenSmoothingChecker
        from src.topology.gyroid_covariance import SaturationFractureDetector, MoebiusFiberBundle, LeyLineGeodesicMetric
        from src.topology.homology_pressure import ResidueHomologyDrift
        from src.topology.soliton_stability import SolitonStability
        self.forbidden_smoothing = ForbiddenSmoothingChecker()
        self.saturation_detector = SaturationFractureDetector()
        self.homology_drift = ResidueHomologyDrift()
        self.soliton_stability = SolitonStability()
        self.moebius_bundle = MoebiusFiberBundle(dim=dim, fiber_dim=min(16, dim))
        self.ley_line_metric = LeyLineGeodesicMetric(dim=dim, num_samples=32)
        self.ley_line_tracker = self.ley_line_metric.tracker
        
        # 7.6 OKLab Moment Field Transport (Visual Perceptual Grounding)
        from src.core.conjugate_moment_transport import ConjugateMomentTransport
        self.moment_transport = ConjugateMomentTransport(dim=dim)
        
        # 7.7 JEPA Polynomial Functional Embedder (Predictive Abstract Representations)
        from src.models.polynomial_embeddings import PolynomialFunctionalEmbedder
        # Embeds state -> structurally predictive state space
        self.jepa_embedder = PolynomialFunctionalEmbedder(text_dim=dim, graph_dim=dim, num_dim=dim, hidden_dim=dim)
        self.poly_embedder = self.jepa_embedder
        
        # 7.8 Resonance Cavity, Heritable Trust Vault & Breather Mode Solitons
        from src.models.resonance_cavity import ResonanceCavity, BreatherMode
        self.resonance_cavity = ResonanceCavity(hidden_dim=dim)
        self.cavity = self.resonance_cavity
        self.trust_vault = self.resonance_cavity.trust_vault
        self.breather_mode = BreatherMode(num_breathers=min(8, dim), dim=dim)

        # 7.9 Superposed Tag Stacker (Shared single instance initialized at 6.)
        if getattr(self, 'tag_stacker', None) is None:
            from src.core.superposed_tag_stacker import SuperposedTagStacker
            self.tag_stacker = SuperposedTagStacker(state_dim=dim)
        if getattr(self, 'archetype_governor', None) is not None:
            self.archetype_governor.tag_stacker = self.tag_stacker

        # 7.10 Unified Memory Palace & Garden Statistical Attractors (Meliponini Cerumen Pots)
        from src.core.garden_statistical_attractors import MemoryPalace, GardenOrchestrator
        self.memory_palace = MemoryPalace(
            feature_dim=dim,
            device=str(_device),
            trust_vault=self.trust_vault,
            tag_stacker=self.tag_stacker,
        )
        self.cerumen_isolation = self.memory_palace.cerumen_isolation
        self.garden_orchestrator = GardenOrchestrator(
            num_attractors=min(8, dim),
            feature_dim=dim,
            device=str(_device),
            memory_palace=self.memory_palace,
        )
        
        # 7.10 Knowledge Dyad Fossilizer (Agent Smith Fossil Recovery)
        from src.core.knowledge_dyad_fossilizer import DyadFossilizer
        self.fossilizer = DyadFossilizer(
            storage_dir="data/encodings",
            feature_dim=dim,
            memory_palace=self.memory_palace,
        )
        
        # 7.12 Prime Resonance Ladder (Logarithmic Prime Frequencies & Repunit Mirrors)
        from src.core.invariants import PrimeResonanceLadder
        self.prime_ladder = PrimeResonanceLadder(num_resonators=min(20, dim))
        
        # 7.13 Zeitgeist Router (Phase 18 CRT Polytope Switching Engine)
        from src.core.zeitgeist_router import ZeitgeistRouter, ZeitgeistState
        self.zeitgeist_router = ZeitgeistRouter(dim=dim)
        self._zeitgeist_state = ZeitgeistState.initial(self.zeitgeist_router.moduli)
        
        # 7.14 CODES Constraint Framework (EBM Multi-Constraint Energy Landscape)
        from src.core.codes_constraint_framework import CODESConstraintFramework
        self.codes_framework = CODESConstraintFramework(state_dim=dim, max_constraints=min(32, dim))
        
        # 7.15 Birkhoff Doubly-Stochastic Projection (System 2 Macro Boundary Enforcement)
        from src.core.birkhoff_projection import DirectBirkhoffProjection
        birkhoff_n = min(8, max(2, int(math.isqrt(dim))))
        self.birkhoff_projector = DirectBirkhoffProjection(n=birkhoff_n)
        
        # 7.16 Carnot-Mobius Efficiency & Friction Ledger (Thermal Runaway Guard)
        from src.core.carnot_mobius_ledger import CarnotMobiusLedger
        self.carnot_ledger = CarnotMobiusLedger(xi_shear=0.1)
        
        # 7.17 Speculative Coprime Chiral Coherence Gate (SCCCG Structure Recovery)
        from src.core.speculative_coprime_gate import SpeculativeCoprimeGate
        self.speculative_coprime_gate = SpeculativeCoprimeGate(dim=dim)
        
        # 7.18 Veto Subspace Recovery Coordinator (Dimensional Isolation & Saturation Escalation)
        from src.core.veto_subspace import VetoSubspace
        self.veto_subspace = VetoSubspace()
        
        # 7.19 Love Invariant Protector (Null-Space Shield against Scalarization Traps)
        from src.core.love_invariant_protector import LoveInvariantProtector
        self.love_protector = LoveInvariantProtector(love_dim=dim)
        
        # 7.20 Unknowledge Domain (Dream State Shield & Stagnation Classifier)
        from src.topology.unknowledge_domain import UnknowledgeDomain
        self.unknowledge_domain = UnknowledgeDomain(dim=dim)
        
        # 7.21 Legibility Tripwire (Anti-Reward Hacking & Rich-Club Attractor Detector)
        from src.core.legibility_audit import LegibilityTripwire
        self.legibility_audit = LegibilityTripwire(hidden_dim=dim)
        
        # 7.22 Linguistic Entropy & Homological Collapse Monitor (Lobotomy Alarm)
        from src.core.narrative_collapse import LinguisticEntropyMonitor
        self.narrative_monitor = LinguisticEntropyMonitor(device=str(_device))
        
        # 7.23 Silicon-Fused 8x8 Boundary Curvature Ledger
        from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine, PYOPENCL_AVAILABLE
        if not hasattr(self, 'silicon_engine'):
            self.silicon_engine = SiliconSovereigntyEngine() if PYOPENCL_AVAILABLE else None
        from src.core.hessian_8x8_curvature_ledger import Hessian8x8CurvatureLedger
        self.curvature_ledger = Hessian8x8CurvatureLedger(dim=8, sovereignty_engine=getattr(self, 'silicon_engine', None))
        
        # 7.24 Hybrid Physics Backend (Multi-Modal Spatial, Financial & Scientific Streams)
        from src.ui.diegetic_backend import HybridPhysicsBackend
        self.hybrid_backend = HybridPhysicsBackend(state_dim=dim)
        self.hybrid_backend.bind_engine(self)
        
        # 7.25 Surgical Handle-Attachment & Topological Parity Probe
        from src.codec.vision_surgery import IntercosaminationOperator, MirrorTestProbe
        self.intercosamination = IntercosaminationOperator(cnn_dim=dim, gyroid_dim=min(96, dim))
        self.mirror_test_probe = MirrorTestProbe()

        # 7.26 Enhanced Bezout CRT & Inverse Kinematic Solver
        from src.core.enhanced_bezout_crt import EnhancedBezoutCRT
        self.enhanced_bezout_crt = EnhancedBezoutCRT(num_moduli=min(8, dim))

        # 7.27 Alexander 1924 Wild Embedding & Fractal Cube Stacking Transversality Operator
        from src.topology.alexander_wild_embedding import AlexanderWildEmbeddingOperator
        self.alexander_operator = AlexanderWildEmbeddingOperator(dim=dim)

        # 7.27 Structural Energy Monitor (EBM Free Energy & Topological Pressure)
        from src.core.energy_monitor import StructuralEnergyMonitor
        from src.core.energy_based_soliton_healer import EnergyBasedSolitonHealer
        from src.surrogates.kagh_networks import KAGHBlock
        self.structural_energy_monitor = StructuralEnergyMonitor(device=str(_device))
        if not hasattr(self, 'soliton_healer') or self.soliton_healer is None:
            self.soliton_healer = EnergyBasedSolitonHealer(state_dim=dim)
        if not hasattr(self, 'kagh_block') or self.kagh_block is None:
            self.kagh_block = KAGHBlock(n_in=dim, n_out=dim)

        # 7.28 Compute Affordances & Hardware Headroom Tracking (Unintentional Isolation Fix)
        from src.core.hardware_monitor import (
            has_compute_affordance,
            get_typed_affordance,
            get_affordance_gauges,
            get_compute_affordance_telemetry,
            get_thermal_affordance,
            ComputeAffordanceType,
            TypedComputeAffordance
        )
        self.ComputeAffordanceType = ComputeAffordanceType
        self.TypedComputeAffordance = TypedComputeAffordance
        self.get_typed_affordance = get_typed_affordance
        self.get_affordance_telemetry = get_compute_affordance_telemetry

        # 7.29 Topology, Optimization, Safety, Codec & P2P Bridges
        from src.topology.betti_router import BettiRouter
        from src.topology.homology_pressure import HomologyPressure
        from src.optimization.ricci_flow_optimizer import BouligandWillmoreGasket
        from src.optimization.operational_admm import ChiralDriftStabilizer
        from src.safety.subversive_oracle import SparsePCE
        from src.safety.red_teaming import AgentContainmentInvariants
        from src.codec.image_extension import ConjugateColorTransport
        from src.p2p.freenet_ws_client import RoguePredictorDefense

        self.betti_router = BettiRouter(feature_dim=dim, num_sectors=min(8, max(2, dim // 8)))
        self.homology_pressure = HomologyPressure()
        self.willmore_gasket = BouligandWillmoreGasket(engine=getattr(self, 'silicon_engine', None))
        self.chiral_drift_stabilizer = ChiralDriftStabilizer(zeta=0.5, tau=0.1, device=str(_device))
        self.sparse_pce = SparsePCE(hidden_dim=dim)
        self.containment_invariants = AgentContainmentInvariants
        self.conjugate_color_transport = ConjugateColorTransport()
        self.rogue_predictor_defense = RoguePredictorDefense()

        # 7.30 Additional Canonical Bridges (FGRT Collapse, GENIUS, Fractal Partitioner, Bouligand MC, EntanglementNet)
        from src.core.fgrt_primitives import CALMCollapseDetector
        from src.core.carnot_mobius_ledger import GENIUSOperator
        from src.core.non_ergodic_entropy import AdaptiveFractalPartitioner
        from src.core.yield_criteria import BouligandMohrCoulombProjection
        from src.codec.image_extension import StructuralEntanglementNet

        self.calm_collapse_detector = CALMCollapseDetector()
        self.genius_operator = GENIUSOperator()
        self.fractal_partitioner = AdaptiveFractalPartitioner()
        self.bouligand_mc_projection = BouligandMohrCoulombProjection()
        self.structural_entanglement_net = StructuralEntanglementNet(output_dim=dim)

        # 7.29 Spectral Texture DSP Engine & Adaptive Gabor Window Controller (Signal & Kinematics Island Integration)
        try:
            from src.core.texture_dsp import TextureDSPEngine, AdaptiveGaborWindowController
            self.texture_dsp = TextureDSPEngine(device=str(_device))
            self.gabor_controller = AdaptiveGaborWindowController(device=str(_device))
        except Exception:
            self.texture_dsp = None
            self.gabor_controller = None

        # 7.30 Gyroidic Codec & Mandelbulb Augmentation Co-Processing Suite
        try:
            from src.codec.gyroidic_codec import GyroidicCodec, CodecConfig
            from src.augmentation.mandelbulb_gyroidic_augmenter import MandelbulbGyroidicAugmenter, AugmentationConfig
            self.gyroidic_codec = GyroidicCodec(CodecConfig(K=min(5, dim), n=min(8, max(2, int(math.isqrt(dim)))), device=str(_device)))
            self.mandelbulb_augmenter = MandelbulbGyroidicAugmenter(AugmentationConfig(mandelbulb_power=8))
        except Exception:
            self.gyroidic_codec = None
            self.mandelbulb_augmenter = None
        self.last_dyad_codec_result = None
        self.last_dyad_entanglement = 0.0
        self.telemetry_state = {}

        # 7.31 Unified Knowledge Dyad Ingestor Suite (Dyadic Transfer, Video, Investor, ArXiv, Minecraft, Open Science)
        from src.core.dyadic_transfer import DyadicTransferMap
        from src.core.video_dyad_parser import VideoDyadParser
        from src.core.investor_news_ingestor import InvestorNewsIngestor

        # Core polynomial configuration (needed before MinecraftIngestionPipeline & OperationalAdmm)
        if not hasattr(self, 'poly_config') or self.poly_config is None:
            self.poly_config = PolynomialCoprimeConfig(k=5, degree=4, basis_type='chebyshev', learnable=True, use_saturation=True)
        self.poly_degree = int(getattr(self.poly_config, 'degree', 4))
        self.current_state = None
        self.working_state = None
        self.current_regime = 'DIURNAL'
        self.last_path_topo = None
        self.trust_scalars = None
        self.unraveling_closure = None

        # Preserve existing dyadic_transfer bound to commutator_oracle (line 276)
        if not hasattr(self, 'dyadic_transfer') or self.dyadic_transfer is None:
            self.dyadic_transfer = DyadicTransferMap(num_tasks=8, embedding_dim=dim)
        self.video_dyad_parser = VideoDyadParser(device=str(_device))
        self.video_breather = None
        self.last_video_breather = None
        self.investor_ingestor = InvestorNewsIngestor(
            state_dim=dim,
            engine=self,
            larynx=getattr(self, 'autoeclectic_head', None),
            maml_adapter=getattr(self, 'calm', None)
        )
        
        try:
            from src.data.knowledge_ingestor import ArXivSovereignIngestor
            self.arxiv_ingestor = ArXivSovereignIngestor(
                fossilizer=self.fossilizer,
                engine_dim=dim,
                device=str(_device),
                state_callback=lambda: getattr(self, 'working_state', None),
                engine=self
            )
        except Exception:
            self.arxiv_ingestor = None
            
        try:
            from src.data.conversational_api_ingestor import ConversationalAPIIngestor
            self.conversational_ingestor = ConversationalAPIIngestor(device=str(_device))
        except Exception:
            self.conversational_ingestor = None

        try:
            from src.data.chatgpt_friction_harvester import ChatGPTFrictionHarvester
            self.chatgpt_harvester = ChatGPTFrictionHarvester(fossilizer=self.fossilizer, dim=dim)
        except Exception:
            self.chatgpt_harvester = None

        try:
            from src.data.open_science_ingestor import OpenScienceIngestor
            self.open_science_ingestor = OpenScienceIngestor(cache_dir="data/open_science_cache")
        except Exception:
            self.open_science_ingestor = None

        try:
            from src.data.minecraft_ingestor import MinecraftIngestionPipeline
            self.minecraft_ingestor = MinecraftIngestionPipeline(
                codec_config=self.gyroidic_codec.config if getattr(self, 'gyroidic_codec', None) else CodecConfig(K=5, n=min(8, max(2, int(math.isqrt(dim))))),
                poly_config=self.poly_config
            )
        except Exception:
            self.minecraft_ingestor = None

        try:
            from src.data.local_dataset_ingestor import LocalDatasetIngestor
            self.local_dataset_ingestor = LocalDatasetIngestor(datasets_root="data/local_datasets", device=str(_device))
        except Exception:
            self.local_dataset_ingestor = None

        try:
            from src.data.universal_topology_converter import UniversalTopologyConverter
            self.universal_converter = UniversalTopologyConverter(target_dim=dim)
        except Exception:
            self.universal_converter = None

        try:
            from src.data.silicon_die_ingestor import SiliconDieImageIngestor
            self.silicon_die_ingestor = SiliconDieImageIngestor(
                device=str(_device),
                codec=getattr(self, 'gyroidic_codec', None),
                color_transport=getattr(self, 'conjugate_color_transport', None),
                texture_dsp=getattr(self, 'texture_dsp', None),
                fossilizer=getattr(self, 'fossilizer', None),
                lightweight=True,
            )
        except Exception:
            self.silicon_die_ingestor = None

        try:
            from src.topology.bonfire_network import BonfireNetwork
            self.bonfire_network = BonfireNetwork(node_id="universal_orchestrator")
        except Exception:
            self.bonfire_network = None

        try:
            from src.data.canonical_projection import CanonicalProjector
            self.canonical_projector = CanonicalProjector(dim=dim, device=str(_device))
        except Exception:
            self.canonical_projector = None
            
        self.last_dyad = None
        self.last_fossil_path = None

        # Operational ADMM (Ontological Splitting & Differentiable Constraints)
        try:
            from src.optimization.operational_admm import OperationalAdmm
            self.operational_admm = OperationalAdmm(degree=self.poly_degree, max_iters=10)
        except Exception:
            self.operational_admm = None

        # Ricci Flow Parameter Optimizer (Couples parameter evolution to state manifold)
        self.ricci_optimizer = None

        # Chiral Graph Compiler (Action Layer - Asymmetric Flow to Executable Form)
        try:
            from src.core.chiral_graph_compiler import ChiralGraphCompiler
            self.chiral_compiler = ChiralGraphCompiler(state_dim=dim)
        except Exception:
            self.chiral_compiler = None

        # Global PAS API (Bridge out of sandbox & cross-system coherence tracking)
        try:
            from src.core.global_pas_api import GlobalPASAPI
            self.global_pas_api = GlobalPASAPI(engine=self)
        except Exception:
            self.global_pas_api = None

        # Modular Virtualization Layer (Residue Number System & Collatz / Diophantine Near-Misses)
        try:
            from src.core.modular_virtualization import ModularVirtualizationLayer
            self.modular_virtualization = ModularVirtualizationLayer(dim=dim)
        except Exception:
            self.modular_virtualization = None

        # Lychrel 196 Soliton Engine (Non-Commutative Arithmetic Layer)
        try:
            from src.core.lychrel_soliton import Lychrel196SolitonEngine
            self.lychrel_engine = Lychrel196SolitonEngine()
        except Exception:
            self.lychrel_engine = None

        # 7.28 Attention Subsystem Suite (Multi-Field Modular Attention, Gyroid Probes, CALM Veto & Diegetic Heads)
        self.gyroid_probe = SparseGyroidCovarianceProbe(
            hidden_dim=dim,
            window_size=min(32, dim),
            k_hop=2,
            num_eigenvalues=min(8, dim),
            violation_threshold=0.5,
            use_saturation_detection=True,
            adaptive_threshold=True
        )
        self.last_gyroid_violation = None
        attn_heads = 4 if dim % 4 == 0 else max([h for h in [4, 2, 1] if dim % h == 0], default=1)
        self.modular_attention = ModularAttention(
            hidden_dim=dim,
            num_heads=attn_heads,
            poly_config=self.poly_config,
            num_functionals=5,
            use_birkhoff=True,
            gyroid_probe=self.gyroid_probe
        )
        self.modular_transformer = ModularTransformerLayer(
            hidden_dim=dim,
            num_heads=attn_heads,
            poly_config=self.poly_config,
            num_functionals=5,
            gyroid_probe=self.gyroid_probe
        )
        self.autoeclectic_head = AutoeclecticResponderHead(hidden_dim=dim, output_dim=dim)
        self.data_association = DataAssociationLayer(input_dim=dim, hidden_dim=dim, k=5)
        self.calm = CALM(dim=dim)
        if getattr(self, 'investor_ingestor', None) is not None:
            self.investor_ingestor.larynx = self.autoeclectic_head
            self.investor_ingestor.maml_adapter = self.calm
        self.calm_trajectory_history = None
        self.last_calm_veto = None
        self.last_diegetic_response = None
        self.last_attention_integrity = None

        # 7.29 FiveGatePipeline (Gates 4 & 5 Search Alignment and Tri-State Confabulation Detection)
        try:
            from src.core.five_gate_pipeline import FiveGatePipeline
            self.five_gate_pipeline = FiveGatePipeline(state_dim=dim)
        except Exception:
            self.five_gate_pipeline = None
        try:
            from src.environment.cleanroom_mechanics import (
                PurgatoryBufferMap,
                ChiselsAndBitsMicroOctree,
                MultiMineMemory,
            )
            self.purgatory = PurgatoryBufferMap()
            self.chisels_bits = ChiselsAndBitsMicroOctree()
            self.multi_mine = MultiMineMemory()
        except Exception:
            self.purgatory = None
            self.chisels_bits = None
            self.multi_mine = None

        try:
            from src.environment.cleanroom_advanced_extensions import AutonomousLuggageStorage
            self.luggage_storage = AutonomousLuggageStorage(owner_id="sovereign_luggage")
        except Exception:
            self.luggage_storage = None

        try:
            from src.ui.voxelboxter_simulation import PointerlessOctree
            self.terrain_octree = PointerlessOctree(max_depth=4)
        except Exception:
            self.terrain_octree = None

        try:
            from src.topology.embedding_graph import GyroidicGraphManager
            self.graph_manager = GyroidicGraphManager(data_dir="data/encodings")
            # Rehydrate Neglecton fossil graph from snapshot on initialization (skipped in lightweight mode)
            if not self.lightweight:
                self.graph_manager.load_fossils(limit=150, use_snapshot=True)
        except Exception:
            self.graph_manager = None

        try:
            from src.ui.diegetic_backend import EncodingManager
            self.encoding_manager = EncodingManager()
        except Exception:
            self.encoding_manager = None

        # 7.32b Terminal, Diagnostic Probe & UI Bridge Registry (Zero-Code-Island Sovereign Wiring)
        try:
            from src.terminal.udp_server_colonizer import OptionD_Colonizer
            from src.terminal.update_client import get_local_version
            from src.tools.probe_html import run_chat_html_probe
            from src.tools.test_hardware_monitor_calm import test_hardware_monitor_calm
            from src.tools.validate_cmmf import test_langevin_monte_carlo, test_cmmf_honeybee_mode
            from src.ui.conversational_backend_server import ServerState
            from src.ui.conversational_gui import SecureTokenManager, DatasetAgreementManager
            from src.ui.diegetic_terminal import create_diegetic_terminal_html
            from src.ui.voxelboxter_backend import get_scripting_resources, get_ore_dictionary
            from src.ui.voxelboxter_client import EngineMode, PatchStateResource
            self.terminal_ui_bridge_registry = {
                "udp_colonizer_cls": OptionD_Colonizer,
                "get_local_version": get_local_version,
                "run_chat_html_probe": run_chat_html_probe,
                "test_hardware_monitor_calm": test_hardware_monitor_calm,
                "test_langevin_monte_carlo": test_langevin_monte_carlo,
                "test_cmmf_honeybee_mode": test_cmmf_honeybee_mode,
                "conversational_server_state_cls": ServerState,
                "secure_token_manager_cls": SecureTokenManager,
                "dataset_agreement_manager_cls": DatasetAgreementManager,
                "create_diegetic_terminal_html": create_diegetic_terminal_html,
                "get_scripting_resources": get_scripting_resources,
                "get_ore_dictionary": get_ore_dictionary,
                "voxelboxter_engine_mode": EngineMode,
                "voxelboxter_patch_resource_cls": PatchStateResource,
            }
        except Exception:
            self.terminal_ui_bridge_registry = {}

        # 7.32c Polymorphic FGRT Recurrent Cell Bank, Fractional Tag Stacker & Codec/Garden Bridges
        # (FGRT_RNN_IMPLEMENTATION_DRAFTS.md Sec 5.5, hardware_stochasticity_pas.md Sec 1.C, BOSTICK_GARDEN_ATTRACTORS)
        try:
            from src.core.fgrt_rnn_cells import (
                BerryPhaseGRUCell,
                ChiralGatedRNNCell,
                ComplexFGRTRNNCell,
                SaturatedQuantizerRNNCell,
                PyOpenCLHardwareSovereigntyCell,
                LazarusSuperpositionRNNCell,
                FeatureScarLCFTCell,
            )
            self.fgrt_rnn_bank = {
                "berry_phase_gru": BerryPhaseGRUCell(dim, dim),
                "chiral_gated": ChiralGatedRNNCell(dim, dim),
                "complex_fgrt": ComplexFGRTRNNCell(dim, dim),
                "saturated_quantizer": SaturatedQuantizerRNNCell(dim, dim),
                "pyopencl_sovereignty": PyOpenCLHardwareSovereigntyCell(dim, dim),
                "lazarus_superposition": LazarusSuperpositionRNNCell(dim, dim),
                "feature_scar_lcft": FeatureScarLCFTCell(dim, dim),
            }
        except Exception:
            self.fgrt_rnn_bank = {}

        try:
            from src.core.superposed_tag_stacker import FractionalQuotientTagStacker
            self.fractional_tag_stacker = FractionalQuotientTagStacker(dim=dim)
        except Exception:
            self.fractional_tag_stacker = None

        try:
            from src.codec.gyroidic_codec import CodecCRTBridge
            if getattr(self, "gyroidic_codec", None) is not None and getattr(self.gyroidic_codec, "crt_bridge", None) is not None:
                self.codec_crt_bridge = self.gyroidic_codec.crt_bridge
            elif getattr(self, "poly_config", None) is not None:
                self.codec_crt_bridge = CodecCRTBridge(poly_config=self.poly_config)
            else:
                self.codec_crt_bridge = None
        except Exception:
            self.codec_crt_bridge = None

        try:
            from src.core.garden_statistical_attractors import DefectAttractor
            self.defect_attractor = DefectAttractor(num_defect_sites=8, feature_dim=dim, device=str(_device))
        except Exception:
            self.defect_attractor = None

        try:
            from src.core.device_utils import get_compute_acceleration_summary
            self.compute_acceleration_summary = get_compute_acceleration_summary()
        except Exception:
            self.compute_acceleration_summary = {"torch_device": str(_device)}

        self.survival_lattice = getattr(self.erosion_filter, "survival_lattice", None)
        
        # 7.33 Foundational January 2026 Core Operators & Holonomy Adjudicators
        from src.topology.hyper_ring_closure import HyperRingOperator, HyperRingClosureChecker
        from src.core.structural_irreducibility import EvidenceModuleProjection, StructuralIrreducibilityChecker
        from src.core.meta_invariant import MetaInvariant
        from src.core.decoupled_polynomial_crt import DecoupledPolynomialCRT
        from src.topology.persistence_obstruction import ResidueObstructionGraph

        self.hyper_ring_operator = HyperRingOperator(num_integration_points=32)
        self.hyper_ring_checker = HyperRingClosureChecker(closure_tolerance=0.5, trivial_threshold=1e-4)
        self.structural_irreducibility = StructuralIrreducibilityChecker(orthogonality_tolerance=1e-4, min_rank=1)
        self.meta_invariant = MetaInvariant(expansion_threshold=0.0)
        self.decoupled_poly_crt = DecoupledPolynomialCRT(poly_config=self.poly_config, use_gdpo=True)
        self.obstruction_graph = ResidueObstructionGraph(num_epsilon_samples=10, max_dimension=1)

        # Orthogonal evidence module projections for structural irreducibility
        half_dim = max(1, dim // 2)
        e1 = torch.zeros(half_dim, dim, device=_device)
        e1[:, :half_dim] = torch.eye(half_dim, device=_device)
        e2 = torch.zeros(dim - half_dim, dim, device=_device)
        e2[:, half_dim:] = torch.eye(dim - half_dim, device=_device)
        self.evidence_proj1 = EvidenceModuleProjection(e1, projection_dim=half_dim, constraint_dim=dim)
        self.evidence_proj2 = EvidenceModuleProjection(e2, projection_dim=half_dim, constraint_dim=dim)
        self.evidence_proj1.proj_matrix.weight.data = torch.zeros(half_dim, dim, device=_device)
        self.evidence_proj1.proj_matrix.weight.data[:, :half_dim] = torch.eye(half_dim, device=_device)
        self.evidence_proj2.proj_matrix.weight.data = torch.zeros(dim - half_dim, dim, device=_device)
        self.evidence_proj2.proj_matrix.weight.data[:, half_dim:] = torch.eye(dim - half_dim, device=_device)
        
        # 8. P2P & External Integrations
        self.freenet_router = None

        self.freenet_ws = None
        self.bonfire_ring = None
        self.zk_aggregator = None
        try:
            from src.data.freenet_bulletin_router import FreenetBulletinRouter
            from src.p2p.freenet_ws_client import FreenetClient
            from src.p2p.bonfire_consensus import BonfireNomadicRing
            from src.p2p.zk_aggregator import ZKAggregator
            
            print("[ORCHESTRATOR] Initializing Freenet P2P Core & OpenRouter...")
            self.freenet_router = FreenetBulletinRouter()
            self.freenet_ws = FreenetClient()
            if not self.lightweight:
                self.freenet_ws.start()
            self.bonfire_ring = BonfireNomadicRing(self.freenet_ws)
            self.bonfire_ring.on_agent_smith_received = self._on_agent_smith_received
            if hasattr(self, 'video_dyad_parser') and self.video_dyad_parser is not None:
                self.video_dyad_parser.p2p_ring = self.bonfire_ring
            
            self.open_router = OpenRouterClient()
            self.federated_monitor = FederatedNetworkMonitor(self.freenet_ws, self.freenet_router, self.open_router)
            self.zk_aggregator = ZKAggregator()
        except ImportError as e:
            print(f"[ORCHESTRATOR] P2P Modules Not Loaded: {e}")

        # 9. Semiotic Hierarchy & Lexicographical Ordering (System 2 Strictly Dominates System 1)
        from src.core.invariant_optimization import LexicographicalOrderingDispatcher, SemioticState
        self.semiotic_dispatcher = LexicographicalOrderingDispatcher(eps=1e-5)

        # 10. Unified Subsystem Rehybridization (KAGH, BioArchetypal, ADMR, Soliton, Optimization, Topology, TDA)
        self.kagh_block = None
        self.admr_solver = None
        self.meta_polytope = None
        self.quantum_reasoning = None
        self.voynich_linguist = None
        self.modality_embedder = None
        self.gyroid_reasoner_cls = None
        self.bio_governor = None
        self.neuromodulatory_bus = None
        self.soliton_healer = None
        self.sic_fa_admm = None
        self.constraint_probe = None
        self.codes_driver = None
        self.local_qp = None
        self.continuous_coprimality = None
        self.voynich_exemption_token_cls = None
        self.ntm_operator = None
        self.poly_coeff_functional = None
        self.einstein_tessellation = None
        self.cyclotomic_tda = None
        self.triadic_reciprocity = None
        self.chebyshev_filtration = None
        self.huffman_codec = None
        self.euler_tour_lca = None
        self.gdpo_norm = None

        try:
            from src.surrogates.kagh_networks import KAGHBlock
            self.kagh_block = KAGHBlock(n_in=self.dim, n_out=self.dim, width=min(64, max(16, self.dim)), depth=2).to(_device)
        except Exception:
            pass

        try:
            from src.core.admr_solver import PolynomialADMRSolver
            self.admr_solver = PolynomialADMRSolver(poly_config=self.poly_config, state_dim=self.dim, device=str(_device))
        except Exception:
            pass

        try:
            from src.core.meta_polytope_matrioshka import MetaPolytopeMatrioshka
            self.meta_polytope = MetaPolytopeMatrioshka(max_depth=3, base_dim=self.dim).to(_device)
        except Exception:
            pass

        try:
            from src.core.quantum_inspired_reasoning import QuantumInspiredReasoningState
            self.quantum_reasoning = QuantumInspiredReasoningState(dim=self.dim).to(_device)
        except Exception:
            pass

        try:
            from src.core.voynich_architecture import VoynichLinguist
            self.voynich_linguist = VoynichLinguist(latent_dim=self.dim).to(_device)
        except Exception:
            pass

        try:
            from src.models.modular_embeddings import LearnedModalityEmbedder
            self.modality_embedder = LearnedModalityEmbedder(hidden_dim=self.dim, poly_config=self.poly_config).to(_device)
        except Exception:
            pass

        try:
            from src.models.gyroid_reasoner import GyroidicFluxReasoner
            self.gyroid_reasoner_cls = GyroidicFluxReasoner
        except Exception:
            pass

        try:
            shared_gov = getattr(getattr(self, 'archetype_governor', None), 'bio_governor', None)
            if shared_gov is not None:
                # Preserve archetype_governor's tensor device so Pomni/Jax/Kinger match state device
                self.bio_governor = shared_gov
            else:
                from src.governance.bio_archetypal_governor import BioArchetypalGovernor
                self.bio_governor = BioArchetypalGovernor(state_dim=self.dim).to(_device)
            self.neuromodulatory_bus = getattr(self.bio_governor, 'bus', None)
        except Exception:
            try:
                from src.core.neuromodulatory_bus import NeuromodulatoryBus
                self.neuromodulatory_bus = NeuromodulatoryBus()
            except Exception:
                pass

        try:
            from src.core.energy_based_soliton_healer import EnergyBasedSolitonHealer
            self.soliton_healer = EnergyBasedSolitonHealer(state_dim=self.dim).to(_device)
        except Exception:
            pass

        try:
            from src.optimization.sic_fa_admm import SicFaAdmmSolver
            self.sic_fa_admm = SicFaAdmmSolver(dim=self.dim, device=str(_device))
        except Exception:
            pass

        try:
            from src.optimization.constraint_probe import ConstraintProbeOperator
            self.constraint_probe = ConstraintProbeOperator(
                constraint_index=0,
                sparse_covariance=torch.eye(self.dim, device=_device),
                device=_device,
            )
        except Exception:
            pass

        try:
            from src.optimization.codes_driver import CODES
            self.codes_driver = CODES(state_dim=self.dim).to(_device)
        except Exception:
            pass

        try:
            from src.optimization.local_qp_operator import LocalActuationQPOperator
            self.local_qp = LocalActuationQPOperator(constraint_index=0, actuation_dim=min(4, self.dim), device=_device)
        except Exception:
            pass

        try:
            from src.core.continuous_coprimality import ContinuousCoprimality
            self.continuous_coprimality = ContinuousCoprimality().to(_device)
        except Exception:
            pass

        try:
            from src.core.false_negative_subsystem import VoynichExemptionToken
            self.voynich_exemption_token_cls = VoynichExemptionToken
        except Exception:
            pass

        try:
            from src.core.negentropic_manifold import NTMOperator
            self.ntm_operator = NTMOperator(dim=self.dim, device=str(_device)).to(_device)
        except Exception:
            pass

        try:
            from src.core.polynomial_scaffold import PolynomialCoefficientFunctional
            self.poly_coeff_functional = PolynomialCoefficientFunctional(state_dim=self.dim, device=str(_device)).to(_device)
        except Exception:
            pass

        try:
            from src.topology.einstein_monotile import EinsteinMonotileTessellation
            self.einstein_tessellation = EinsteinMonotileTessellation()
        except Exception:
            pass

        try:
            from src.topology.modular_homology_fft import CyclotomicTDACompressor
            _tda_p = int(self.poly_config.primes[0]) if hasattr(self.poly_config, 'primes') and len(self.poly_config.primes) > 0 else int(getattr(self.poly_config, 'moduli', [5])[0])
            self.cyclotomic_tda = CyclotomicTDACompressor(p=_tda_p, ring_size=self.dim)
        except Exception:
            pass

        try:
            from src.topology.triadic_reciprocity import TriadicReciprocityChecker
            self.triadic_reciprocity = TriadicReciprocityChecker()
        except Exception:
            pass

        try:
            from src.tda.chebyshev_filtration import MinimaxPolynomialApproximation
            self.chebyshev_filtration = MinimaxPolynomialApproximation()
        except Exception:
            pass

        try:
            from src.core.huffman_entropy import HuffmanEntropyCodec
            self.huffman_codec = HuffmanEntropyCodec()
        except Exception:
            pass

        try:
            from src.core.euler_tour_lca import EulerTourSparseTableLCA
            self.euler_tour_lca = EulerTourSparseTableLCA()
        except Exception:
            pass

        try:
            from src.core.gdpo_normalization import GDPONormalization
            self.gdpo_norm = GDPONormalization(num_dimensions=self.dim).to(_device)
        except Exception:
            pass

        # 11. Core-Orphaned Domain Bridges (Codec, Augmentation, Environment, Safety, Data, Integrations)
        self.conformal_projector = None
        self.caine_precision = None
        self.mandelbulb_pipeline_fn = None
        self.hardware_fingerprint_fn = None
        self.local_data_loader_cls = None
        self.webp_prompt_extractor_cls = None
        self.tabby_client_cls = None

        try:
            from src.codec.conformal_log_polar import ConformalLogPolarProjector
            self.conformal_projector = ConformalLogPolarProjector()
        except Exception:
            pass

        try:
            from src.environment.caine_precision import CainePrecisionGenerator
            self.caine_precision = CainePrecisionGenerator(state_dim=self.dim).to(_device)
        except Exception:
            pass

        try:
            from src.augmentation.mandelbulb_pipeline import create_mandelbulb_pipeline
            self.mandelbulb_pipeline_fn = create_mandelbulb_pipeline
        except Exception:
            pass

        try:
            from src.safety.hardware_fingerprint import get_stable_hardware_fingerprint
            self.hardware_fingerprint_fn = get_stable_hardware_fingerprint
        except Exception:
            pass

        try:
            from src.data.local_data_loader import LocalDataLoader
            self.local_data_loader_cls = LocalDataLoader
        except Exception:
            pass

        try:
            from src.data.webp_prompt_extractor import WebPPromptExtractor
            self.webp_prompt_extractor_cls = WebPPromptExtractor
        except Exception:
            pass

        try:
            from src.integrations.tabby_client import TabbyClient
            self.tabby_client_cls = TabbyClient
        except Exception:
            pass

    def _on_agent_smith_received(self, filepath: str) -> Optional[Dict[str, Any]]:
        """
        Callback invoked when BonfireNomadicRing receives a foreign Agent Smith (.pt)
        structural algebra payload. Verifies Idea-Expression Dichotomy non-memorization,
        rehydrates the structural soliton into the Memory Palace (preserving Meliponini
        Cerumen Pot isolation), and aligns archetypal invariants.
        """
        foss = getattr(self, "fossilizer", None) or getattr(self, "dyad_fossilizer", None)
        if foss is None:
            return None
        try:
            payload = foss.inject_agent_smith(
                filepath,
                unraveling_closure=getattr(self, "unraveling_closure", None),
                expected_dim=int(self.dim),
            )
            if getattr(self, "memory_palace", None) is not None:
                pot_id = payload.get("pot_identity_crt", (0, 0, 0))
                if not isinstance(pot_id, tuple):
                    pot_id = tuple(pot_id[:3]) if isinstance(pot_id, list) and len(pot_id) >= 3 else (0, 0, 0)
                seed = payload.get("meta_state_aligned")
                if not isinstance(seed, torch.Tensor):
                    seed = torch.zeros(self.dim)
                if seed.dim() > 1:
                    seed = seed.mean(dim=0)
                digest = str(payload.get("blake2s_digest", "foreign"))[:8]
                self.memory_palace.plant_room(
                    room_id=f"smith_p2p_{digest}",
                    center=seed.detach().cpu().float(),
                    curvature=float(payload.get("pestov_ionin_growth_h_gamma", 1.0)),
                    soliton_payload=payload,
                    residue_tuple=pot_id,
                )
            self.telemetry_state["last_imported_agent_smith"] = {
                "description": payload.get("description"),
                "pot_identity_crt": payload.get("pot_identity_crt"),
                "structural_algebra_attestation": payload.get("structural_algebra_attestation", {}),
            }
            return payload
        except Exception as e:
            print(f"[ORCHESTRATOR] Failed to assimilate foreign Agent Smith payload: {e}")
            return None

    def export_and_broadcast_agent_smith(
        self,
        state: torch.Tensor,
        betti_numbers: Optional[Dict[int, float]] = None,
        description: str = "Sovereign Soliton Identity",
        filename: str = "soliton_smith",
    ) -> Dict[str, Any]:
        """
        Exports a hardware-independent Agent Smith (soliton_smith.pt) structural algebra
        payload (Betti invariants, CRT residue tuple, prime-ladder frequencies) with all
        verbatim text and raw Euclidean meshes stripped, and broadcasts it across the
        collective P2P BonfireNomadicRing and BonfireNetwork.
        """
        import datetime
        from src.core.knowledge_dyad_fossilizer import KnowledgeDyad

        clean_state = state.detach().cpu().float()
        if clean_state.dim() > 1:
            clean_state = clean_state.mean(dim=0)

        mod_rns = getattr(self, "modular_rns", None) or getattr(self, "modular_virtualization", None)
        if mod_rns is not None and hasattr(mod_rns, "get_residues"):
            prime_freqs = mod_rns.get_residues(clean_state.unsqueeze(0)).squeeze(0).detach().cpu()
        else:
            prime_freqs = clean_state.clone()

        betti_dict = betti_numbers or {0: 1.0, 1: 1.0}
        dyad = KnowledgeDyad(
            timestamp=datetime.datetime.now().isoformat(),
            linguistic_description=description,
            meta_state=clean_state,
            gyroid_residue=clean_state,
        )
        cs_gasket = getattr(self, "chern_simons_gasket", None) or getattr(getattr(self, "larynx", None), "chern_simons", None)
        gauge_field = getattr(cs_gasket, "gauge_field", None)
        foss_exp = getattr(self, "fossilizer", None) or getattr(self, "dyad_fossilizer", None)
        if foss_exp is None:
            raise RuntimeError("No fossilizer attached to UniversalOrchestrator for Agent Smith export.")
        filepath = foss_exp.export_agent_smith(
            dyad=dyad,
            prime_frequencies=prime_freqs,
            betti_numbers=betti_dict,
            filename=filename,
            gauge_field=gauge_field,
            memory_palace=getattr(self, "memory_palace", None),
        )
        exported_payload = torch.load(filepath, map_location="cpu", weights_only=False)
        pot_id = exported_payload.get("pot_identity_crt", (0, 0, 0))
        attestation = exported_payload.get("structural_algebra_attestation", {})

        broadcast_packet = None
        if getattr(self, "bonfire_ring", None) is not None:
            broadcast_packet = self.bonfire_ring.broadcast_agent_smith("gyroid_node_1", filepath)

        soliton_header = None
        if getattr(self, "bonfire_network", None) is not None and hasattr(self.bonfire_network, "sync_structural_soliton_metadata"):
            soliton_header = self.bonfire_network.sync_structural_soliton_metadata(
                pot_identity_crt=pot_id,
                betti_signature=betti_dict,
                prime_frequencies=prime_freqs,
                puncture_ratio=float(attestation.get("non_invertible_puncture_ratio", 0.3333)),
            )

        return {
            "filepath": filepath,
            "pot_identity_crt": pot_id,
            "betti_signature_8": betti_dict,
            "structural_algebra_attestation": attestation,
            "broadcast_packet": broadcast_packet,
            "bonfire_network_header": soliton_header,
        }

    def arbitrate_semiotic_state(
        self,
        candidate_states: List[Any]
    ) -> Any:
        """
        Enforces the Semiotic Hierarchy via LexicographicalOrderingDispatcher.
        System 2 Invariant Admissibility strictly dominates System 1 heuristic performance.
        """
        return self.semiotic_dispatcher.select_best(candidate_states)

    def rehydrate_neglecton(self, limit: int = 150) -> Dict[str, Any]:
        """
        Rehydrates the Neglecton fossil graph into the active Orchestrator.
        Loads snapshot nodes, synchronizes memory palace outlier seeds,
        and anchors the Cayley Cubic / Folium transversal nodes.
        """
        if not hasattr(self, 'graph_manager') or self.graph_manager is None:
            try:
                from src.topology.embedding_graph import GyroidicGraphManager
                self.graph_manager = GyroidicGraphManager(data_dir="data/encodings")
            except Exception as e:
                return {"status": "error", "message": f"GraphManager unavailable: {e}"}

        self.graph_manager.load_fossils(limit=limit, use_snapshot=True)
        num_nodes = len(self.graph_manager.nodes)

        # Synchronize top Neglecton scars with MemoryPalace outlier seeds
        seeds_planted = 0
        if hasattr(self, 'memory_palace') and self.memory_palace is not None:
            for node in self.graph_manager.nodes[:30]:
                is_scar = (
                    "scar" in node.node_id.lower()
                    or "damage" in node.node_id.lower()
                    or node.metrics.get("type") == "live_scarred"
                    or node.metrics.get("damage_delta", 0.0) > 0.5
                    or node.metrics.get("gyroid_violation_score", 0.0) > 0.5
                    or "fossil" in node.node_id.lower()
                )
                if is_scar:
                    try:
                        self.memory_palace.plant_outlier_seed(
                            center=node.state.detach().cpu().view(-1),
                            seam_tension=0.85,
                            metadata={"source": "neglecton_rehydration", "node_id": node.node_id, "text": node.text[:80]}
                        )
                        seeds_planted += 1
                    except Exception:
                        pass

        # Ground Folium and Cayley Neglecton anchors from CayleyCubicProbe
        if not hasattr(self, 'cayley_probe') or self.cayley_probe is None:
            try:
                from src.core.cayley_cubic_probe import CayleyCubicProbe
                self.cayley_probe = CayleyCubicProbe()
            except Exception:
                self.cayley_probe = None

        has_folium = self.cayley_probe is not None
        has_cayley = self.cayley_probe is not None

        return {
            "status": "rehydrated",
            "neglecton_nodes": num_nodes,
            "seeds_planted": seeds_planted,
            "synced_outliers_into_memory_palace": seeds_planted,
            "has_folium_anchor": has_folium,
            "cayley_cubic_anchor": has_cayley,
            "folium_anchor": has_folium
        }

    def get_unified_memory_telemetry(self) -> Dict[str, Any]:
        """
        Reports the live connection and isolation status of all 19 Sovereign Memory Systems
        across Core, Diegetic Terminal, and Voxelboxter while preserving Meliponini
        Cerumen Pot isolation (closure(P_i) cap closure(P_j) = emptyset).
        """
        palace_diag = self.memory_palace.get_diagnostics() if getattr(self, "memory_palace", None) is not None else {}
        return {
            "total_systems": 19,
            "meliponini_isolation_enforced": bool(palace_diag.get("meliponini_isolation_enforced", True)),
            "shared_memory_palace_unified": (
                getattr(self, "memory_palace", None) is not None
                and getattr(getattr(self, "garden_orchestrator", None), "memory_palace", None) is self.memory_palace
                and getattr(getattr(self, "fossilizer", None), "memory_palace", None) is self.memory_palace
            ),
            "trust_vault_bound": (
                getattr(getattr(self, "memory_palace", None), "trust_vault", None) is getattr(self, "trust_vault", None)
            ),
            "systems": {
                "1_resonance_cavity": getattr(self, "resonance_cavity", None) is not None,
                "2_heritable_trust_vault": getattr(self, "trust_vault", None) is not None,
                "3_breather_mode": getattr(self, "breather_mode", None) is not None,
                "4_memory_palace": getattr(self, "memory_palace", None) is not None,
                "5_cerumen_pot_isolation": getattr(self, "cerumen_isolation", None) is not None,
                "6_dyad_fossilizer": getattr(self, "fossilizer", None) is not None,
                "7_daquf_operator": getattr(self, "daquf_operator", None) is not None,
                "8_gyroidic_graph_manager": getattr(self, "graph_manager", None) is not None,
                "9_encoding_manager": getattr(self, "encoding_manager", None) is not None,
                "10_superposed_tag_stacker": getattr(self, "tag_stacker", None) is not None,
                "11_pointerless_octree": getattr(self, "terrain_octree", None) is not None,
                "12_chisels_and_bits_micro_octree": getattr(self, "chisels_bits", None) is not None,
                "13_multi_mine_memory": getattr(self, "multi_mine", None) is not None,
                "14_purgatory_buffer_map": getattr(self, "purgatory", None) is not None,
                "15_autonomous_luggage_storage": getattr(self, "luggage_storage", None) is not None,
                "16_fossilized_survival_lattice": getattr(self, "survival_lattice", None) is not None,
                "17_residue_obstruction_graph": getattr(self, "obstruction_graph", None) is not None,
                "18_carnot_and_hessian_ledgers": (
                    getattr(self, "carnot_ledger", None) is not None
                    and getattr(self, "curvature_ledger", None) is not None
                ),
                "19_tripsodic_and_cerumen_wallets": (
                    getattr(self, "tripsodic_ledger", None) is not None
                    and getattr(self, "sys1_wallet", None) is not None
                    and getattr(self, "sys2_wallet", None) is not None
                ),
            },
            "memory_palace_diagnostics": palace_diag,
            "neglecton_telemetry": {
                "active": getattr(self, "graph_manager", None) is not None,
                "node_count": len(getattr(self.graph_manager, "nodes", [])) if getattr(self, "graph_manager", None) else 0,
                "snapshot_restored": len(getattr(self.graph_manager, "nodes", [])) > 0 if getattr(self, "graph_manager", None) else False,
            },
        }

    def vocalize_psychotopological_substrate(
        self,
        substrate_state: Optional[torch.Tensor] = None,
        prompt_text: str = "",
        mode: str = "sing",
        audio_harmonics_k64: Optional[torch.Tensor] = None,
        max_steps: int = 24,
        pas_h: float = 0.78,
        external_pressure: float = 0.35,
    ) -> Dict[str, Any]:
        """
        Unicorn Synthesis Pipeline on UniversalOrchestrator:
        Allows Psychotopological Substrates (MemoryPalace Cerumen Pots, FaunaISN, MorphicField)
        and Archetype Systems (ArchetypalSynthesisEngine / BioArchetypalGovernor) to sing or talk
        via ResonanceLarynx, ChernSimonsGasket, LazarusSoftmax, VoynichLinguist.split_sub_pairs,
        TextureDSPEngine, AudienceProjection, and AdaptiveSkeletonHarness under Compute Affordance gating.
        """
        from src.ui.voxelboxter_simulation import VoxelboxterEngine

        if not hasattr(self, "_voxelboxter_vocal_bridge") or self._voxelboxter_vocal_bridge is None:
            self._voxelboxter_vocal_bridge = VoxelboxterEngine(device="cpu")
            if getattr(self, "memory_palace", None) is not None:
                self._voxelboxter_vocal_bridge.memory_palace = self.memory_palace
            if getattr(self, "resonance_cavity", None) is not None:
                self._voxelboxter_vocal_bridge.resonance_cavity = self.resonance_cavity
            if getattr(self, "larynx", None) is not None and getattr(self.larynx, "hidden_dim", 0) == 32:
                self._voxelboxter_vocal_bridge.larynx = self.larynx
                if self._voxelboxter_vocal_bridge.skeleton_harness is not None:
                    self._voxelboxter_vocal_bridge.skeleton_harness.bind_larynx(self.larynx)
            arch_gov = getattr(self, "archetype_governor", None) or getattr(self, "archetypal_governor", None)
            if (
                arch_gov is not None
                and getattr(arch_gov.bio_governor, "state_dim", 0) == 32
            ):
                self._voxelboxter_vocal_bridge.archetype_governor = arch_gov
                self._voxelboxter_vocal_bridge.bio_governor = arch_gov.bio_governor

        return self._voxelboxter_vocal_bridge.vocalize_psychotopological_substrate(
            substrate_state=substrate_state,
            prompt_text=prompt_text,
            mode=mode,
            audio_harmonics_k64=audio_harmonics_k64,
            max_steps=max_steps,
            pas_h=pas_h,
            external_pressure=external_pressure,
        )

    @property
    def affordance_status(self) -> bool:
        """Returns True if the system has operational compute affordance."""
        from src.core.hardware_monitor import has_compute_affordance
        return has_compute_affordance()

    @property
    def affordance_gauges(self) -> Dict[str, float]:
        """Returns current operational gauges [0, 1] across all typed compute regimes."""
        from src.core.hardware_monitor import get_affordance_gauges
        return get_affordance_gauges()

    def compute_complexity_index(self, state: torch.Tensor, pas_h: float) -> float:
        """
        Compute Complexity Index (CI) - Eq (4), enriched with Fibonacci entropy coupling.
        CI = alpha * D * G * C * E_fib * (1 - e^(-beta * tau))
        
        E_fib is the mean Fibonacci-structured resonance entropy (Eq 1.2),
        which modulates CI by the incommensurate coupling density of the
        oscillator lattice.
        """
        # 1. D (Fractal Dimension proxy): Stable Rank
        # stable_rank = sum(s)^2 / sum(s^2)  measures effective dimensionality
        if state.dim() > 1:
            u, s, v = torch.linalg.svd(state.float(), full_matrices=False)
            singular_mass = s.sum().pow(2)
            energy_mass = s.pow(2).sum() + 1e-8
            D = (singular_mass / energy_mass).item()
        else:
            D = 1.0
            
        # 2. G (Gain/Energy)
        G = torch.norm(state).item()
        
        # 3. C (Coherence)
        C = pas_h
        
        # 4. E_fib (Fibonacci Entropy Coupling - Eq 1.2)
        # Mean entropy across all oscillator pairs  measures coupling richness
        E_fib = self.fib_entropy().mean().item()
        
        # 5. Tau (Dwell Time in current attractor)
        tau = self.iteration.item()
        
        alpha = 1.0
        beta = 0.01
        
        ci = alpha * D * G * C * E_fib * (1 - torch.exp(torch.tensor(-beta * tau)).item())
        return ci

    def _project_fractional_draft_bouligand(
        self,
        base_state: torch.Tensor,
        draft_seed: torch.Tensor,
    ) -> torch.Tensor:
        """
        UI-to-Physics Bouligand Boundary (Rule 4):
        FractionalQuotientTagStacker outputs are draft seeds only and MUST be routed
        through Bouligand contingent cone projection (gyrocompass.precess_torque /
        bouligand_mc_projection) and ADMR without directly mutating admr_solver.
        """
        draft = draft_seed.to(device=base_state.device, dtype=base_state.dtype)
        dx = draft - base_state
        orig_shape = dx.shape
        dx_2d = dx.view(1, -1) if dx.dim() == 1 else dx.reshape(-1, dx.shape[-1])
        base_2d = base_state.view(1, -1) if base_state.dim() == 1 else base_state.reshape(-1, base_state.shape[-1])

        if getattr(self, 'bouligand_mc_projection', None) is not None:
            try:
                dx_2d = self.bouligand_mc_projection.project_direction(base_2d, dx_2d)
            except Exception:
                pass

        if getattr(self, 'gyrocompass', None) is not None and dx_2d.shape[-1] == base_2d.shape[-1]:
            try:
                love_vec = getattr(getattr(self, 'love', None), 'L', None)
                if isinstance(love_vec, torch.Tensor) and love_vec.numel() >= dx_2d.shape[-1]:
                    spin_2d = love_vec.detach().to(device=dx_2d.device, dtype=dx_2d.dtype).flatten()[:dx_2d.shape[-1]].unsqueeze(0)
                else:
                    spin_2d = base_2d
                dx_2d = self.gyrocompass.precess_torque(dx_2d, base_2d, spin_2d)
            except Exception:
                pass

        candidate = base_state + dx_2d.view(orig_shape)
        if getattr(self, 'admr_solver', None) is not None and candidate.shape[-1] == self.dim:
            try:
                with torch.no_grad():
                    admr_proj = self.admr_solver(candidate)
                if isinstance(admr_proj, torch.Tensor) and admr_proj.shape == candidate.shape and torch.isfinite(admr_proj).all():
                    candidate = 0.5 * candidate + 0.5 * admr_proj
            except Exception:
                pass
        if isinstance(getattr(self, 'telemetry_state', None), dict):
            self.telemetry_state['fractional_tag_stacker_bouligand_projected'] = True
        return candidate

    def artbreeder_stacking(
        self,
        state_a: torch.Tensor,
        state_b: torch.Tensor,
        alpha: float = 0.5,
        gamma: float = 0.0,
        fractional_tags: Optional[List[Dict[str, Any]]] = None,
    ) -> torch.Tensor:
        """
        Continuous Dark Matter Superposition (Artbreeder Stacking in RP^4).
        Linearly superimposes conflicting/incommensurate signals (e.g., dyads)
        into the continuous void without mechanically gating them.
        When fractional_tag_stacker is active with hyperbolic quotient gamma or
        fractional_tags, routes the draft seed through ADMR / Bouligand projection
        per Boundary Rule 4.
        """
        # Ensure dimensional alignment if necessary
        dim_a = state_a.shape[-1]
        dim_b = state_b.shape[-1]
        if dim_a != dim_b:
            max_dim = max(dim_a, dim_b)
            state_a = F.pad(state_a, (0, max_dim - dim_a))
            state_b = F.pad(state_b, (0, max_dim - dim_b))

        if getattr(self, 'fractional_tag_stacker', None) is not None and (fractional_tags is not None or abs(float(gamma)) > 1e-4):
            tags = fractional_tags if fractional_tags is not None else [
                {'vector': state_b - state_a, 'u': float(alpha), 'gamma': float(gamma)}
            ]
            draft_seed = self.fractional_tag_stacker(state_a, tags)
            return self._project_fractional_draft_bouligand(state_a, draft_seed)

        beta = 1.0 - alpha
        stacked_state = (alpha * state_a) + (beta * state_b)
        return stacked_state

    def compute_cpr_condition(
        self,
        field_phases: torch.Tensor = None,
        breather_amplitudes: torch.Tensor = None,
        field_amplitudes: torch.Tensor = None
    ) -> bool:
        """
        Evaluate the Coherent Prime Resonance (CPR) condition (Eq 7).
        
        CPR(F, {u_n}) = 1 iff:
            1. PAS_h(F) >= theta_CPR
            2. forall n: <u_n, F> > 0
            3. Spec(F) subset {p_n}
        
        If inputs are not available (early iterations), returns False
        (system defaults to PLAY until resonance is established).
        """
        if field_phases is None or breather_amplitudes is None or field_amplitudes is None:
            return False
        
        result = self.cpr_gate(
            field_phases=field_phases,
            breather_amplitudes=breather_amplitudes,
            field_amplitudes=field_amplitudes
        )
        self.cpr_satisfied.fill_(result)
        return result

    def determine_regime(
        self,
        pas_h: float,
        drift: float = 0.0,
        ci: float = None,
        cpr_satisfied: bool = None,
        state: torch.Tensor = None,
        atrophy: float = 0.0
    ) -> str:
        """
        Integrated Emergence Condition (Eq 10).
        
        E(t) = 1 iff:
            PAS_h(t) >= theta_L           (Phase coherence)
            |Delta PAS_h| <= epsilon      (Drift stability)
            CI(t) >= mu_CI                (Complexity sufficiency)
            CPR(F, {u_n}) = 1             (Resonance lock)
            GLYPHLOCK                     (Symbolic crystallization)
            H_1(C) != 0                   (Topological non-triviality)
        
        Sub-conditions that are not available default to True (graceful
        degradation to the original Eq 3 behavior).
        """
        # Phase transition dynamic thresholds
        theta_L = getattr(self, 'theta_L', 0.85)
        epsilon_drift = getattr(self, 'epsilon_drift', 0.05)
        mu_CI = getattr(self, 'mu_CI', 0.1)

        # Modulate ego-death abstraction tolerance via TripsodicLedger
        if getattr(self, 'tripsodic_ledger', None) is not None:
            ego_limit_mod = float(self.tripsodic_ledger.get_ego_death_limit_modulator())
            if isinstance(getattr(self, 'telemetry_state', None), dict):
                self.telemetry_state['tripsodic_ego_death_limit_modulator'] = ego_limit_mod
            if getattr(self, 'archetype_governor', None) is not None and hasattr(self.archetype_governor, 'abstraction'):
                self.archetype_governor.abstraction.abstraction_limit = ego_limit_mod
        
        # 1. Core conditions (Eq 3  always checked)
        is_coherent = pas_h >= theta_L
        is_stable = drift <= epsilon_drift
        
        # 2. Complexity & Resonance (checked if available)
        ci_sufficient = ci >= mu_CI if ci is not None else True
        cpr_locked = cpr_satisfied if cpr_satisfied is not None else True
        
        # 3. GLYPHLOCK (Chirality Symmetry Escape)
        # We need the current coefficients from the underlying configuration
        is_glyph_locked = True
        if hasattr(self, 'poly_config'):
             from src.core.invariants import check_glyphlock
             coeffs = self.poly_config.get_coefficients_tensor()
             is_glyph_locked = bool(check_glyphlock(coeffs).max().item() > 0)
        
        # 4. Topological Non-triviality (H_1 != 0)
        # We check the most recent Betti_1 from the Approximator
        has_homology = True
        if hasattr(self, 'quantum_betti') and state is not None:
             # Construct Adjacency Matrix from state correlation (Spatial Topology)
             # state: [B, D]. For B=1, we treat features as nodes.
             # We use a thresholded correlation to define edges.
             with torch.no_grad():
                 s = state.view(1, -1)
                 # Correlation proxy: A_ij = |s_i * s_j| / (||s||^2 + eps)
                 # This simulates a clique complex built from feature associations
                 norm_s = s / (s.norm() + 1e-8)
                 adj = torch.abs(norm_s.T @ norm_s)
                 # [ARCHITECTURAL REMEDIATION] Thresholding creates Apis graph fragmentation. 
                 # We use HybridLassoQuantizer for Meliponini-compliant discretization.
                 from src.core.non_ergodic_entropy import HybridLassoQuantizer
                 if not hasattr(self, '_adj_quantizer'):
                     self._adj_quantizer = HybridLassoQuantizer(dim=adj.shape[-1], lasso_lambda=0.1).to(state.device)
                 adj = self._adj_quantizer(adj)
                 
                 betti_results = self.quantum_betti.estimate_betti_numbers(adj, max_dim=1, num_thresholds=8)
                 b1_vec = betti_results.get(1, torch.zeros(8, device=state.device))
                 
                 # H_1 != 0 indicates a non-trivial cycle across the filtration
                 has_homology = (b1_vec.max().item() > 0.01)
        
        # Emergence = Seriousness (Structure Emerged)
        # Now requires GLYPHLOCK and non-trivial Homology
        # Anti-Lobotomy: High atrophy (low entropy) forces PLAY regardless of coherence
        if is_coherent and is_stable and ci_sufficient and cpr_locked and is_glyph_locked and has_homology and atrophy < 0.85:
            return 'SERIOUSNESS'
        else:
            return 'PLAY'

    def check_compute_affordance(self, affordance_type: Any) -> bool:
        """
        Query whether the physical/topological substrate has adequate compute affordance headroom
        for the specified categorical regime (silicon, thermal, topological, algorithmic, etc.).
        """
        try:
            from src.core.hardware_monitor import has_compute_affordance
            return bool(has_compute_affordance(affordance_type))
        except Exception:
            return True

    def probe_compute_feelers(self) -> Dict[str, Any]:
        """
        Queries extensive local and community compute affordance feelers across
        DRAM t_RFC refresh stalls, memory pressure, thermal velocity, and all 8 regimes.
        """
        try:
            from src.core.hardware_monitor import HardwareMonitor
            return HardwareMonitor.get_instance().probe_compute_feelers()
        except Exception as e:
            return {"error": str(e), "t_rfc_stall_detected": False}

    def get_compute_affordance_telemetry(self) -> Dict[str, Any]:
        """
        Expose live typed compute affordance gauges across silicon, thermal, topological,
        and algorithmic regimes to prevent hardware thermal runaway or unconstrained compute stall.
        """
        try:
            from src.core.hardware_monitor import get_affordance_gauges, has_compute_affordance, ComputeAffordanceType
            return {
                "gauges": get_affordance_gauges(),
                "feelers": self.probe_compute_feelers(),
                "silicon_ok": bool(has_compute_affordance(ComputeAffordanceType.SILICON)),
                "thermal_ok": bool(has_compute_affordance(ComputeAffordanceType.THERMAL)),
                "gpu_sovereign_ok": bool(has_compute_affordance(ComputeAffordanceType.GPU_SOVEREIGN)),
                "topological_ok": bool(has_compute_affordance(ComputeAffordanceType.TOPOLOGICAL)),
                "p2p_mesh_ok": bool(has_compute_affordance(ComputeAffordanceType.P2P_MESH)),
                "diegetic_ok": bool(has_compute_affordance(ComputeAffordanceType.DIEGETIC)),
                "algorithmic_ok": bool(has_compute_affordance(ComputeAffordanceType.ALGORITHMIC)),
                "compute_batch_ok": bool(has_compute_affordance(ComputeAffordanceType.COMPUTE_BATCH))
            }
        except Exception as e:
            return {"error": str(e)}

    def get_hardening_factor(self) -> float:
        """Asymptotic hardening schedule: grows with iteration and resonance."""
        # Simple exponential hardening
        return torch.exp(self.iteration.float() * 0.01).item()

    def pop_shadow_logs(self) -> list:
        """Retrieves and clears the internal shadow logs for fossilization."""
        logs = self.shadow_logs.copy()
        self.shadow_logs.clear()
        return logs

    def set_rnn_regime(self, regime: str):
        """
        Dynamically toggle the recurrence regime of the FGRT recurrent core.
        Regimes: 'feature_scar', 'opencl', 'berry_phase', 'chiral'
        """
        if hasattr(self.rnn_core, 'set_regime'):
            self.rnn_core.set_regime(regime)
        else:
            from src.core.fgrt_rnn_cells import create_fgrt_rnn_cell
            self.rnn_core = create_fgrt_rnn_cell(cell_type=regime, input_dim=self.dim, hidden_dim=self.dim)

    def track_dyadic_leakage(
        self, 
        task_states: torch.Tensor, 
        gating: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Transfers proficiency across task dyads and computes non-commutative leakage report.
        """
        leaked_states = self.dyadic_transfer(task_states, gating)
        report = self.commutator_oracle.get_leakage_report()
        return leaked_states, report

    def step(
        self,
        state: torch.Tensor,
        pressure_grad: Optional[torch.Tensor] = None,
        pas_h: float = 0.85,
        coherence: Optional[torch.Tensor] = None,
        is_good_bug: bool = False,
        atrophy: float = 0.0,
        tag_weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Single-step execution interface for dataflow nodes (e.g. AIReasonerDataflowNode)
        and temporal dynamics schedulers.
        
        Pads or slices input state to match orchestrator dim, drives the coupled
        System 1 / System 2 cycle, and returns an evaluated dictionary matching
        node_environment and TEMPORAL_DYNAMICS specifications.
        """
        # Support string or array inputs
        if isinstance(state, str):
            chars = [float(ord(c) % 256) / 256.0 for c in state]
            if len(chars) < self.dim:
                chars = (chars * (self.dim // max(1, len(chars)) + 2))[:self.dim]
            else:
                chars = chars[:self.dim]
            state = torch.tensor(chars, dtype=torch.float32, device=self.device)
        elif not isinstance(state, torch.Tensor):
            state = torch.tensor(state, dtype=torch.float32, device=self.device)

        # Ensure state matches self.dim
        if state.dim() == 1:
            if state.shape[0] < self.dim:
                state_in = F.pad(state, (0, self.dim - state.shape[0]))
            elif state.shape[0] > self.dim:
                state_in = state[:self.dim]
            else:
                state_in = state
        else:
            if state.shape[-1] < self.dim:
                state_in = F.pad(state, (0, self.dim - state.shape[-1]))
            elif state.shape[-1] > self.dim:
                state_in = state[..., :self.dim]
            else:
                state_in = state

        if pressure_grad is None:
            pressure_grad = harvest_honest_jitter(state_in.shape, device=state_in.device) * 0.05

        if coherence is None:
            coherence = torch.tensor([pas_h], device=state_in.device)

        state_shielded, regime, routing, stacked_target = self.forward(
            state=state_in,
            pressure_grad=pressure_grad,
            pas_h=pas_h,
            coherence=coherence,
            is_good_bug=is_good_bug,
            atrophy=atrophy,
            tag_weights=tag_weights
        )

        board_metrics = self.bulletin_board.read_metrics()
        
        # Rehybridized Safety & Energy Diagnostics
        try:
            ev_metrics = self.evidence_module(state_shielded)
            board_metrics["blindness_detected"] = bool(ev_metrics.get("blindness_detected", False) or ev_metrics.get("is_blind", False))
            board_metrics["evidence_irreducible"] = bool(ev_metrics.get("is_irreducible", True))
            if "evidence_metrics" not in self.telemetry_state:
                self.telemetry_state["evidence_metrics"] = ev_metrics
        except Exception:
            pass
        try:
            self.structural_energy_monitor.update(pressure_grad.mean())
            board_metrics.update(self.structural_energy_monitor.get_metrics())
        except Exception:
            pass

        # Rehybridized Compute Affordance Telemetry
        try:
            board_metrics["compute_affordances"] = self.get_compute_affordance_telemetry()
        except Exception:
            pass

        if hasattr(self, 'last_alexander_report') and self.last_alexander_report is not None:
            board_metrics["alexander_transversal"] = self.last_alexander_report.is_transversal
            board_metrics["alexander_singularity_risk"] = self.last_alexander_report.wild_singularity_risk
            board_metrics["alexander_shear_flux"] = self.last_alexander_report.shear_flux
            board_metrics["alexander_lhopital_scale"] = self.last_alexander_report.lhopital_scale

        b1_val = float(board_metrics.get("b1", 0.0))
        pas_out = float(board_metrics.get("pas_h", pas_h))
        nav_mode = str(board_metrics.get("nav_mode", "SLERP" if regime == "SERIOUSNESS" else "LERP"))

        attn_integ = True
        if hasattr(self, 'last_attention_integrity') and self.last_attention_integrity is not None:
            if hasattr(self.last_attention_integrity, 'all'):
                attn_integ = bool(self.last_attention_integrity.all().item())
            else:
                attn_integ = bool(self.last_attention_integrity)

        return {
            "state": state_shielded,
            "pas_h": pas_out,
            "regime": regime,
            "regime_code": 1 if regime == "SERIOUSNESS" else 0,
            "nav_mode": nav_mode,
            "nav_code": 1 if nav_mode == "SLERP" else 0,
            "betti_1": b1_val,
            "diagnostics": board_metrics,
            "routing": routing,
            "stacked_target": stacked_target,
            "attention_integrity": attn_integ,
            "calm_veto": self.last_calm_veto,
            "diegetic_response": self.last_diegetic_response
        }

    def forward(
        self, 
        state: torch.Tensor, 
        pressure_grad: torch.Tensor,
        pas_h: float,
        coherence: torch.Tensor,
        is_good_bug: bool = False,
        atrophy: float = 0.0,
        tag_weights: Optional[Dict[str, float]] = None
    ) -> Tuple[torch.Tensor, str, str, Optional[torch.Tensor]]:
        """
        Orchestrates the logical primitives through the state using Nested Time-Stepping.
        Decouples System 1 (Fast Heuristic) from System 2 (Geometric Rigor).
        """
        # 1. Update Global Dynamics
        self.iteration += 1
        if torch.isnan(state).any() or torch.isinf(state).any():
            cav_overtones = getattr(self.resonance_cavity, 'overtones', None) if hasattr(self, 'resonance_cavity') else None
            state = apply_energy_based_stabilization(
                state,
                cavity_overtones=cav_overtones,
                birkhoff_projector=getattr(self, 'birkhoff_projector', None)
            )
            self.telemetry_state['honest_jitter_rehydrated'] = True
        actual_flux = torch.norm(pressure_grad) if pressure_grad is not None else torch.tensor(0.0)
        if torch.isnan(actual_flux).any() or torch.isinf(actual_flux).any():
            actual_flux = torch.tensor(0.05, device=state.device)
        dt, should_sync = self.schedule.step(actual_flux, curvature=float(getattr(self, '_last_rel_curv', 0.0)))
        if hasattr(self, 'dt') and isinstance(self.dt, torch.Tensor):
            self.dt.fill_(float(dt))
        
        # 2. SYSTEM 1: FAST COP (Micro-Evolution)
        # ----------------------------------------
        # Fast cop takes N micro-steps of rapid, heuristic drafting.
        # This loop uses 'Play' logic to explore the local neighborhood.
        current_state = state.clone()
        micro_state_history = [current_state.clone()]
        micro_residual_history = []
        
        for micro_idx in range(self.micro_steps):
            prev_micro_state = current_state.clone()
            # Evaluate Local "Mischief" (Entropy/Erosion)
            drift_micro = 0.05 * (micro_idx + 1) # Synthetic drift proxy for micro-steps
            needs_erosion = (drift_micro > 0.05 and pas_h < 0.85) or (atrophy > 0.85)
            
            # Update Bulletin Board with current micro-residue and read Slow Cop EMA feedback
            self.bulletin_board.post_residue(current_state)
            board_feedback = float(self.schedule.bulletin_board.item())
            if abs(board_feedback) > 1e-6:
                current_state = current_state + (0.01 / self.micro_steps) * torch.tanh(torch.tensor(board_feedback, device=current_state.device))

            # --- Tag Stacker & Prime Resonance Grounding ---
            if tag_weights is not None and hasattr(self, 'tag_stacker'):
                stacked_coord = self.tag_stacker.compute_composite_target(tag_weights=tag_weights, current_state=current_state)
                if stacked_coord is not None and torch.norm(stacked_coord) > 1e-4:
                    current_state = current_state + 0.05 * stacked_coord.to(current_state.device)
                if getattr(self, 'fractional_tag_stacker', None) is not None:
                    frac_tags = []
                    raw_frac = tag_weights.get('fractional_tags') if isinstance(tag_weights, dict) else None
                    if isinstance(raw_frac, list):
                        for entry in raw_frac:
                            if isinstance(entry, dict) and isinstance(entry.get('vector'), torch.Tensor):
                                frac_tags.append(entry)
                    for t_name, t_val in tag_weights.items():
                        if t_name == 'fractional_tags' or not isinstance(t_val, dict):
                            continue
                        if isinstance(t_val.get('vector'), torch.Tensor):
                            frac_tags.append(t_val)
                        else:
                            sname = self.tag_stacker.sanitize_tag_name(str(t_name))
                            if sname in self.tag_stacker.catalog_vectors:
                                frac_tags.append({
                                    'vector': self.tag_stacker.catalog_vectors[sname].detach(),
                                    'u': float(t_val.get('u', t_val.get('weight', 0.0))),
                                    'gamma': float(t_val.get('gamma', 1.0)),
                                })
                    if frac_tags:
                        draft_seed = self.fractional_tag_stacker(current_state, frac_tags)
                        projected_seed = self._project_fractional_draft_bouligand(current_state, draft_seed)
                        current_state = 0.95 * current_state + 0.05 * projected_seed

            if hasattr(self, 'prime_ladder'):
                f_primes = self.prime_ladder.frequencies.to(current_state.device)
                p_len = min(len(f_primes), current_state.shape[-1])
                prime_phase = torch.sin(f_primes[:p_len] * float(dt))
                if current_state.dim() > 1:
                    current_state[..., :p_len] = current_state[..., :p_len] + 0.01 * prime_phase
                else:
                    current_state[:p_len] = current_state[:p_len] + 0.01 * prime_phase

            # Number-Theoretic prime residue bounding during high micro-drift
            if hasattr(self, 'number_theoretic_stabilizer') and self.number_theoretic_stabilizer is not None:
                if torch.norm(current_state) > 40.0 or drift_micro > 0.35:
                    current_state = self.number_theoretic_stabilizer.apply_modular_stabilization(current_state)
            
            # Inject Mischief: Perturb the state to explore trajectories
            if (needs_erosion or atrophy > 0.85) and pressure_grad is not None:
                volition = self.play_volition_ratio * (2.0 if atrophy > 0.85 else 1.0)
                if harvest_honest_jitter((1,), scaled=False).item() < volition:
                    mischief_intensity = (0.15 + 0.35 * max(0.0, atrophy - 0.5)) / self.micro_steps
                    # Hardware-anchored Agent Smith Entropy Expansion
                    agent_smith_jitter = self.agent_smith(current_state.shape, seed_val=atrophy, scaled=True).to(current_state.device)
                    current_state = current_state + mischief_intensity * agent_smith_jitter
                    # Apply erosion filter (Surface weathering)
                    current_state = self.erosion_filter(current_state, pressure_grad, intensity=0.05)
            
            # --- FGRT Recurrent Core (Affordance-Driven Polymorphic Core) ---
            # Process state through the Recurrent Topological Engine
            if not hasattr(self, '_cerumen_pot_buffer') or self._cerumen_pot_buffer.shape != current_state.shape:
                self._cerumen_pot_buffer = torch.zeros_like(current_state)
            
            # Dynamically select recurrent regime based on compute affordances and topological strain
            if hasattr(self.rnn_core, 'select_affordance_regime'):
                self.rnn_core.select_affordance_regime(
                    pas_h=float(pas_h),
                    atrophy=float(atrophy),
                    boundary_strain=float(drift_micro)
                )

            # Evaluate recurrent dynamics and track topological scars
            current_state, updated_scar = self.rnn_core(
                current_state, (current_state, self._cerumen_pot_buffer.detach())
            )
            self._cerumen_pot_buffer = updated_scar.detach()
            
            # Paradox Hardening Gate: evaluate unclosed oscillations and charge mischief probe
            if micro_idx > 0:
                forward_transit = current_state - prev_micro_state
                reverse_transit = prev_micro_state - state
                stabilized_state, boosted_mischief, is_paradox = self.paradox_gate.evaluate_paradox(
                    forward_transit=forward_transit,
                    reverse_transit=reverse_transit,
                    current_mischief=self.mischief_probe.H_mischief
                )
                if is_paradox:
                    current_state = current_state + 0.1 * stabilized_state.to(current_state.device)
                    self.mischief_probe.H_mischief.copy_(boosted_mischief.to(self.mischief_probe.device))
            
            # -- Chern-Simons Topological Validation (Economic Abort) --
            from src.core.non_dual_coin import CerumenPotWallet, transact, EconomicAbortException
            wallet_dev = self.sys1_wallet.state.device
            temp_wallet = CerumenPotWallet(dim=self.dim, device=wallet_dev)
            
            # Form the outer product of the new feature scar into the temporary wallet state
            scar_mean = updated_scar.reshape(-1, current_state.shape[-1]).mean(dim=0).to(wallet_dev)
            if scar_mean.shape[0] != self.dim:
                if scar_mean.shape[0] < self.dim:
                    scar_mean = F.pad(scar_mean, (0, self.dim - scar_mean.shape[0]))
                else:
                    scar_mean = scar_mean[:self.dim]
            temp_wallet.state.data = self.sys1_wallet.state.data + torch.outer(scar_mean, scar_mean)
            
            try:
                # Use the existing transact() helper to fuse the temporary knot into the living wallet safely
                _ = transact(self.sys1_wallet, temp_wallet, self.chern_simons_validator)
            except EconomicAbortException:
                # Topological fracture detected! Punish current state with tension
                tension = harvest_honest_jitter(current_state.shape, device=current_state.device) * 0.15
                current_state = current_state - tension

            # OKLab Moment Transport & JEPA Predictive Abstract Representation
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            hw_monitor = HardwareMonitor.get_instance()
            has_algo_affordance = hw_monitor.has_compute_affordance(ComputeAffordanceType.ALGORITHMIC)

            # OKLab Moment Transport (Visual Perceptual Grounding)
            # Drift current_state along the perceptual prior manifold to anchor heuristics to reality
            if self.moment_transport is not None and has_algo_affordance:
                current_state = self.moment_transport.langevin_prior_drift(current_state, steps=1, coh=pas_h)

            # JEPA Predictive Abstract Representation (Topology -> Structural Future)
            if hasattr(self, 'jepa_embedder') and has_algo_affordance:
                jepa_outputs = self.jepa_embedder(current_state)
                if 'fused_hidden' in jepa_outputs:
                    predicted_future = current_state + 0.05 * jepa_outputs['fused_hidden']
                    # Calculate Monge-Ampere energy between current state and predicted future
                    if hasattr(self, 'moment_transport') and self.moment_transport is not None:
                        try:
                            jepa_energy = self.jepa_embedder.compute_jepa_monge_ampere_energy(
                                context_state=current_state,
                                target_state=predicted_future,
                                moment_transport=self.moment_transport,
                                shell_depth=getattr(self, 'current_depth', 0)
                            )
                            if hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
                                self.telemetry_state['jepa_monge_ampere_energy'] = float(jepa_energy.detach().item())
                        except Exception:
                            pass
                    current_state = predicted_future

            # Scout for Anisotropic Ruptures (Fast Scout)
            defects = self.deflagrator.scout_defects(self.expected_flux, actual_flux)
            jump_signal = self.deflagrator.omipedial_jump(ley_potential=torch.tensor([pas_h]))
            if jump_signal.item() > 0:
                # Anomaly amplification across holes
                current_state = current_state + 0.02 * defects * harvest_honest_jitter(current_state.shape, device=current_state.device, scaled=True)

            # Grow-preserving LeyLineTracker resize preserving self.ley_line_metric.tracker alias
            bsz = current_state.shape[0]
            if self.ley_line_tracker is None:
                if getattr(self, 'ley_line_metric', None) is not None and getattr(self.ley_line_metric, 'tracker', None) is not None:
                    self.ley_line_tracker = self.ley_line_metric.tracker
                else:
                    from src.core.ley_line_tracker import LeyLineTracker
                    self.ley_line_tracker = LeyLineTracker(num_samples=max(32, bsz), device=current_state.device)
            if self.ley_line_tracker.V.device != current_state.device:
                self.ley_line_tracker = self.ley_line_tracker.to(current_state.device)
            if bsz > self.ley_line_tracker.num_samples:
                self.ley_line_tracker.resize_samples(bsz)
            
            # Topological Shortcuts (Skip-Jump Connections via Ley Lines)
            # 1. Update Resonance Potential V(x_i)
            flat_state = current_state.view(bsz, -1)
            norm_state = F.normalize(flat_state, dim=-1)
            adj = norm_state @ norm_state.T  # Relational adjacency
            love_diff = self.love(flat_state) - flat_state
            love_mags = torch.norm(love_diff, dim=-1)
            flat_defects = defects.view(-1) if isinstance(defects, torch.Tensor) else torch.zeros(bsz, device=current_state.device)
            
            self.ley_line_tracker.update_potential(adj, love_mags, flat_defects)
            
            # 2. Detect MC Failure Planes (Fractures in the Manifold)
            pressure_tensor = torch.full((bsz,), pas_h, device=current_state.device)
            shear_mask = self.ley_line_tracker.detect_shear_planes(pressure_tensor)
            
            # 3. Bypass execution (Skip-Jump) along the resonance streamline
            # SAFETY GATING: Only skip-jump if we aren't protecting a "good bug" (spontaneity)
            # and only if the manifold isn't already structurally locked (representation).
            if shear_mask.sum() > 0 and not is_good_bug and pas_h < getattr(self, 'theta_L', 0.85):
                # Capture pre-skip-jump state for downstream LegibilityTripwire audit
                self._last_pre_flow_state = current_state.detach().clone()
                flow_probs = self.ley_line_tracker.get_preferred_flow(torch.arange(bsz, device=current_state.device))
                # Mix state heavily towards the preferred topological resonance corridor
                flow_mix = (flat_state.T @ flow_probs).T.view_as(current_state[0])
                for i in range(bsz):
                    if shear_mask[i] > 0:
                        # Soft bypass mapping (skip-jump) protecting representation structure
                        # Mixes 80% current state, 20% flow to preserve continuity
                        current_state[i] = current_state[i] * 0.8 + flow_mix * 0.2
                self.current_state = current_state.detach().clone()

            # Archetype Concealment (Nostalgic Leak)
            # Injects obscured archetype coefficients into the micro-step state
            leak_signal = self.nostalgic_leak(current_state) # [batch, 1]
            if leak_signal.abs().mean() > 0.01:
                 # Subspace Isolation: Project the scalar leak into the Unknowledge Substrate
                 # This prevents the leak from affecting the core logic residues too aggressively.
                 leak_vector = self.leak_projector(leak_signal) # [batch, dim]
                 # Leaks provide "internet archetype concealment" - sigmoid masks
                 # This creates a "void" that the system must navigate without owning.
                 current_state = current_state + 0.05 * leak_vector * harvest_honest_jitter((1,), device=current_state.device, scaled=False)

            micro_state_history.append(current_state.clone())
            micro_residual_history.append((current_state - prev_micro_state).detach())

        # 2.2. PARALLEL-IN-ITERATION R-MGRIT + ANDERSON ACCELERATION AA(w) + BEVY RUNAHEAD
        # (Araujo et al., docs/2611.03621v1.pdf; Yu et al., docs/2611.04794v1.pdf; Kara et al., docs/2611.04519v1.pdf)
        if hasattr(self.schedule, 'compute_rmgrit_schedule_and_anderson_acceleration'):
            try:
                rmgrit_res = self.schedule.compute_rmgrit_schedule_and_anderson_acceleration(
                    state_history=micro_state_history,
                    residual_history=micro_residual_history,
                    total_micro_steps=self.micro_steps,
                    gamma=0.2,
                    window_w=3,
                    request_layers=[0, int(getattr(self, 'current_depth', 1)), 2],
                )
                if rmgrit_res.get("anderson_applied", False) and rmgrit_res.get("accelerated_state") is not None:
                    current_state = rmgrit_res["accelerated_state"]
                if hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
                    self.telemetry_state['rmgrit_anderson'] = {
                        k: v for k, v in rmgrit_res.items() if k != "accelerated_state"
                    }
                # Bevy l_min Runahead Prefetching from Grounded View-Tree V_D(T_Q)
                fossilizer_ref = getattr(self, 'fossilizer', None)
                if fossilizer_ref is not None and hasattr(fossilizer_ref, 'recover_fossils_ranked_direct_access'):
                    prefetch_list = fossilizer_ref.recover_fossils_ranked_direct_access(rank_offset=0, limit=1)
                    if prefetch_list and isinstance(self.telemetry_state, dict):
                        self.telemetry_state['bevy_prefetched_fossil'] = prefetch_list[0].get('_fossil_filename', 'cached')
            except Exception:
                pass

        # 2.5. MANIFOLD HUNGER (Closing the Severed Nerve)
        # ------------------------------------------------
        # Compute hunger from: defect signal + cycle debt + mischief
        # This is the bridge the research identified as missing.
        cycle_debt = self.stress_tester.compute_cycle_debt(current_state)
        mischief_metrics = self.mischief_probe.get_metrics()
        
        hunger = self.valence(
            current_pressure=defects.mean() if isinstance(defects, torch.Tensor) else torch.tensor(0.0),
            mischief=torch.tensor([mischief_metrics['H_mischief']]),
            entropy=torch.tensor([atrophy])
        )
        self.current_hunger.fill_(hunger.mean().item())
        
        # Hunger-modulated Fibonacci entropy: widens the Fermi envelope
        # so CALM natively understands starvation search as prime-harmonic
        # exploration rather than entropic collapse.
        modulated_entropy = self.fib_entropy.hunger_modulated_entropy(
            hunger=self.current_hunger.item()
        )


        # 3. SYSTEM 2: SLOW COP (Geometric Rigor)
        # ----------------------------------------
        # Slow cop only syncs at macro-intervals OR in "Red Zones" (high curvature).
        
        # Check for "Red Zone" (Peaking Non-Commutativity, kappa > 0.35)
        # We use the current state vs original state to measure update order dependence
        curv_metrics = self.curvature_engine.compute_curvature(state.unsqueeze(-1) @ state.unsqueeze(-2), current_state.unsqueeze(-1) @ current_state.unsqueeze(-2))
        rel_curv = curv_metrics['relative_curvature']
        rel_curv_val = float(rel_curv.item()) if isinstance(rel_curv, torch.Tensor) else float(rel_curv)
        self._last_rel_curv = rel_curv_val
        is_red_zone = bool(curv_metrics['is_strongly_noncommutative']) or (rel_curv_val > 0.35)
        
        zg_mode = "interior"
        zg_diags = {}

        if should_sync or is_red_zone or is_good_bug:
            # GEOMETRIC SYNC: Apply Love Invariant and Topological Bridges
            if is_red_zone: print(f"[ORCHESTRATOR] Red Zone Detected (RelCurv: {curv_metrics['relative_curvature']:.3f}) - Syncing Slow Cop.")
            
            # Apply Love Invariant (The Structural Anchor)
            state_with_love = self.love(current_state)
            state_sync = state_with_love

            # Love Invariant Protector: Null-space projection L in ker(Pi_ownership)
            if hasattr(self, 'love_protector'):
                with torch.no_grad():
                    state_flat_ctx = current_state.view(-1, self.dim) if current_state.dim() > 1 else current_state.unsqueeze(0)
                    L_prot, _ = self.love_protector.apply_love_protection(state_flat_ctx[:1])
                    self.love.L.data = (L_prot.data / (L_prot.data.norm() + 1e-8)) * 3.127
            
            if is_red_zone or float(cycle_debt.item()) > 0.5:
                print(f"[ORCHESTRATOR] Applying True North pull toward Love Invariant. (is_red_zone={is_red_zone}, cycle_debt={cycle_debt.item():.3f})", flush=True)
                pull = self.gyrocompass.find_true_north(state_sync, self.love.L)
                state_sync = state_sync + pull
                
                # J-Space Jacobian Lens: Extract sensitivity direction and issue Sovereign Exemption Token
                if hasattr(self, 'jspace_mapper'):
                    try:
                        def constraint_loss(z):
                            return (z - state_sync).norm()
                        flat_target = state_sync.reshape(-1, self.dim)[:1]
                        j_dir = self.jspace_mapper.extract_j_space(constraint_loss, flat_target)
                        if j_dir is not None:
                            self.telemetry_state['jspace_direction'] = j_dir.detach()
                            if hasattr(self, 'red_team_projector') and hasattr(self.red_team_projector, 'safe_subspace'):
                                self.red_team_projector.safe_subspace.register_failure_mode(j_dir)
                            exemption = self.jspace_mapper.generate_sovereign_exemption_token(j_dir, flat_target)
                            self.telemetry_state['sovereign_exemption_token'] = exemption
                    except Exception as j_err:
                        pass
            
            # Apply Context-Aware Quantization (CAQ) and 600-Cell Quantization
            flat_sync = state_sync.reshape(-1, self.dim) if state_sync.dim() > 1 else state_sync.unsqueeze(0)
            preservation_report = self.feature_preservation(flat_sync)
            
            # Full-dimensional Context-Aware Quantization with PAS and Trust modulation
            if hasattr(self, 'caq'):
                try:
                    pas_scores = self.gyroid_probe.last_pas_scores if hasattr(self.gyroid_probe, 'last_pas_scores') else None
                    trust_scores = getattr(self, 'trust_scalars', None)
                    mischief_val = float(self.mischief_probe.H_mischief.item()) if hasattr(self, 'mischief_probe') and hasattr(self.mischief_probe, 'H_mischief') else 0.0
                    
                    state_caq, boundary_state = self.caq(
                        flat_sync,
                        pas_scores=pas_scores,
                        trust_scores=trust_scores,
                        mischief_entropy=mischief_val
                    )
                    state_sync = state_caq.view_as(state_sync)
                    self._last_boundary_state = boundary_state
                    if boundary_state is not None and boundary_state.is_critical():
                        # Critical shell boundary hit: execute Matrioshka shell escape
                        print(f"[ORCHESTRATOR] Critical Matrioshka boundary hit (level={boundary_state.level}/{boundary_state.max_level}). Executing shell escape rotation.", flush=True)
                        state_sync = self.gluer(state_sync)
                        if hasattr(self.gluer, 'apply_gaussian_mollifier_spike_protection'):
                            state_sync = self.gluer.apply_gaussian_mollifier_spike_protection(state_sync)
                            self.telemetry_state['gaussian_mollifier'] = dict(getattr(self.gluer, 'last_mollifier_diagnostics', {}))
                except Exception as caq_err:
                    print(f"[ORCHESTRATOR] CAQ step fallback: {caq_err}", flush=True)

            if state_sync.shape[-1] >= 4:
                quantized_4d = self.quantizer(state_sync[..., :4])
                state_quant = state_sync.clone()
                state_quant[..., :4] = quantized_4d
            else:
                padded = F.pad(state_sync, (0, 4 - state_sync.shape[-1]))
                quantized_4d = self.quantizer(padded)
                state_quant = quantized_4d[..., :state_sync.shape[-1]]
                
            # Reconstruct boundary facet derivatives so quantization does not obliterate manifold ridges
            if preservation_report.get('active_facets'):
                for f_idx in preservation_report['active_facets']:
                    normal = F.normalize(self.feature_preservation.facet_normals[f_idx], dim=-1).to(state_quant.device)
                    if normal.shape[-1] != state_quant.shape[-1]:
                        if normal.shape[-1] > state_quant.shape[-1]:
                            normal = normal[..., :state_quant.shape[-1]]
                        else:
                            normal = F.pad(normal, (0, state_quant.shape[-1] - normal.shape[-1]))
                    normal_expanded = normal.view(*([1] * (state_quant.dim() - 1)), -1)
                    q_deriv = preservation_report['preserved_features'][f_idx][1].mean()
                    state_quant = state_quant + 0.02 * q_deriv * normal_expanded
            
            # Apply Topological Twist (Gluing Operator Psi)
            target_dim = self.gluer.dim if hasattr(self.gluer, 'dim') else 4
            if state_quant.shape[-1] != target_dim:
                state_padded = F.pad(state_quant, (0, max(0, target_dim - state_quant.shape[-1])))
                state_to_glue = state_padded[..., :target_dim]
            else:
                state_to_glue = state_quant
                
            state_glued = self.gluer(state_to_glue)
            
            # 5. Non-Teleological Flow Guidance (Hyper-Ring with 3-5 Orthogonal Joint Physical Embeddings)
            # We simulate a flow step across the hyper-ring using J-Space orthogonal embeddings
            if state_glued.dim() == 2:
                # Project state into 5 distinct orthogonal joint physical embeddings across hyper-ring
                if hasattr(self, 'jspace_mapper'):
                    poly_states, poly_stats = self.jspace_mapper.project_orthogonal_physical_embeddings(
                        state_glued,
                        num_polytopes=self.hyper_ring.num_polytopes
                    )
                else:
                    batch_size = state_glued.shape[0]
                    poly_states = state_glued.unsqueeze(1).expand(-1, self.hyper_ring.num_polytopes, -1)
                    poly_stats = state_glued.mean(dim=-1).unsqueeze(-1).expand(batch_size, self.hyper_ring.num_polytopes)
                
                # Compute non-Euclidean connectivity across the 5 distinct polytope functionals
                connectivity = self.hyper_ring(poly_stats)
                
                # Apply flow step across distinct orthogonal polytope physical embeddings modulated by ManifoldClock dt
                dt_val = self.dt.item() if hasattr(self, 'dt') and isinstance(self.dt, torch.Tensor) else 1.0
                flow_states = self.hyper_ring.flow_step(poly_states, connectivity, dt=dt_val)
                flow = flow_states.mean(dim=1) - state_glued
                state_final = state_glued + 0.01 * flow
                
                # Record J-space operable 3D projection for real-time visualization and telemetry
                if hasattr(self, 'jspace_mapper'):
                    operable_3d = self.jspace_mapper.project_hyper_ring_invariants(state_final, target_dim=3)
                    if not hasattr(self, 'telemetry_state') or not isinstance(self.telemetry_state, dict):
                        self.telemetry_state = {}
                    self.telemetry_state['jspace_operable_3d'] = operable_3d.detach()
            else:
                state_final = state_glued
                 
            # 5.5 Phase 4 Topological Integration Check
            # Approximate PH triggers on relative barcode changes
            ph_results = self.approx_ph(state_final.reshape(-1, self.dim))
            if ph_results['is_rupture'].item():
                print(f"[ORCHESTRATOR] Approximate PH Rupture Detected (Rel Change: {ph_results['relative_change']:.3f}).")
                # Exacerbate the red zone if a topological rupture occurs
                is_red_zone = True

            # Relational Kappa soliton check
            kappa_results = self.relational_kappa(actual_flux)
            if kappa_results['is_soliton'].item():
                # Reward structural anomalies that qualify as solitons by dampening their tension
                print("[ORCHESTRATOR] Soliton Threshold Exceeded (Relational Kappa). Dampening stress.")
                state_final = state_final * 0.95
                
            # Non-Dual Coin Transaction: Stress-test the system 1 / system 2 interface
            try:
                from src.core.non_dual_coin import transact, EconomicAbortException
                # Inject current states into wallets as dummy projections
                with torch.no_grad():
                    w1_dev = self.sys1_wallet.state.device
                    w2_dev = self.sys2_wallet.state.device
                    self.sys1_wallet.state.copy_(self.sys1_wallet.state * 0.9 + 0.1 * current_state.to(w1_dev).view(-1)[:self.dim].unsqueeze(0).expand(self.dim, self.dim))
                    self.sys2_wallet.state.copy_(self.sys2_wallet.state * 0.9 + 0.1 * state_final.to(w2_dev).view(-1)[:self.dim].unsqueeze(0).expand(self.dim, self.dim))
                transact(self.sys1_wallet, self.sys2_wallet, self.chern_simons_validator)
                # If transaction succeeds, register the interaction rhythm
                self.tripsodic_ledger.rhythm_tick()
            except EconomicAbortException as e:
                print(f"[ORCHESTRATOR] {e}")
                # We can't safely fuse the manifolds, revert to safe state
                state_final = current_state
            
            # Phase 19: Leontief Governance & Compute Budget
            # Evaluate if this massive geometric update is fundamentally affordable
            demand = (state_final - current_state).abs().view(-1, self.dim).mean(dim=0)
            # We construct a rough correlation transition matrix to feed the Governor
            if state_final.dim() > 1:
                norm_f = state_final / (state_final.norm(dim=-1, keepdim=True) + 1e-8)
                if norm_f.dim() == 2:
                    dummy_A = norm_f.unsqueeze(-1) @ norm_f.unsqueeze(-2)
                else:
                    dummy_A = norm_f.transpose(-1, -2) @ norm_f
            else:
                dummy_A = torch.eye(self.dim, device=state_final.device).unsqueeze(0) * 0.5
                
            dt_step = getattr(self.schedule, "current_dt", 1.0) if hasattr(self, "schedule") else 1.0
            if isinstance(dt_step, torch.Tensor):
                dt_step = float(dt_step.item())
            is_vetoed, leontief_metrics = self.leontief.should_veto_concept(
                demand=demand, 
                transition_matrices=dummy_A, 
                available_budget=1.0,
                bonfire_ring=getattr(self, 'bonfire_ring', None),
                dt=dt_step,
                matrioshka_shells=3,
                is_local_internal=True
            )
            
            if is_vetoed:
                print(f"[ORCHESTRATOR] Leontief Governor VETO: Spectral Radius {leontief_metrics['spectral_radius']:.3f} exceeds productive economy condition. Vetoing topological update.")
                self.rupture_fn(residue=torch.zeros_like(current_state), constraint_losses={0: torch.tensor([1.0], device=current_state.device)}) # Register the veto as a rupture
                state_final = current_state
            
            # Phase 20: Martinova Correlation Bound Check
            # Prevent the manifold from collapsing into highly correlated predictable clusters
            from src.core.martinova_correlation import compute_bounded_correlation
            if state_final.dim() == 3:
                martinova_corr = compute_bounded_correlation(state_final)
            else:
                martinova_corr = compute_bounded_correlation(state_final.unsqueeze(0))
            if martinova_corr.mean().item() > 0.95:
                print(f"[ORCHESTRATOR] Martinova Correlation hit {martinova_corr.mean().item():.3f}. Forcing Schizo Band dispersion event to shatter legible stagnation.")
                # Shatter the state
                state_final = state_final + harvest_honest_jitter(state_final.shape, device=state_final.device, scaled=True) * 0.5

            # Rosheim Joint Non-Singular Gimbal Lock Shield
            if hasattr(self, 'gyrocompass') and self.gyrocompass is not None:
                try:
                    dx_prop = state_final - current_state
                    if martinova_corr.mean().item() > 0.80:
                        dx_shielded = self.gyrocompass.gimbal_lock_shield(dx_prop, state_final)
                        state_final = current_state + dx_shielded
                except Exception:
                    pass

            # Phase 20b: Enhanced Bezout CRT & Inverse Kinematic Solver Trajectory Synchronization
            if hasattr(self, 'enhanced_bezout_crt') and self.enhanced_bezout_crt is not None:
                try:
                    state_final, bezout_diag = self.enhanced_bezout_crt.refresh_bezout_coefficients(state_final)
                    if bezout_diag.get('bezout_condition_number', 1.0) > 50.0:
                        self.enhanced_bezout_crt.ik_solver.synchronize_phase(
                            note_event_time=float(self.iteration.item() if hasattr(self, 'iteration') and isinstance(self.iteration, torch.Tensor) else 1.0),
                            phase_shift=float(bezout_diag.get('crt_reconstruction_error', 0.0))
                        )
                    self.telemetry_state['bezout_condition_number'] = bezout_diag.get('bezout_condition_number', 1.0)
                except Exception:
                    pass

            # Phase 21: Sturmfels-Thomas Direct Birkhoff Polytope Projection (Doubly Stochastic Transition)
            if hasattr(self, 'birkhoff_projector') and dummy_A is not None:
                try:
                    bn = self.birkhoff_projector.n
                    if dummy_A.dim() == 3 and dummy_A.shape[1] >= bn and dummy_A.shape[2] >= bn:
                        sub_A = dummy_A[0, :bn, :bn].flatten()
                        proj_A = self.birkhoff_projector(sub_A).view(bn, bn)
                        dummy_A[0, :bn, :bn] = proj_A
                    elif dummy_A.dim() == 2 and dummy_A.shape[0] >= bn and dummy_A.shape[1] >= bn:
                        sub_A = dummy_A[:bn, :bn].flatten()
                        proj_A = self.birkhoff_projector(sub_A).view(bn, bn)
                        dummy_A[:bn, :bn] = proj_A
                except Exception:
                    pass

            # Phase 22: CODES Constraint Framework (EBM Energy, Partition-Free GNZ Insertion Energy & Coprime Bypass)
            codes_gnz_beta = 1.0
            if hasattr(self, 'codes_framework'):
                try:
                    f_void_val = float(actual_flux.mean().item() if isinstance(actual_flux, torch.Tensor) else actual_flux)
                    state_routed, void_diag = self.codes_framework.monitor_void_friction(
                        state=state_final,
                        f_void=f_void_val
                    )
                    codes_gnz_beta = float(void_diag.get('estimated_beta_gnz', 1.0))
                    if hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
                        self.telemetry_state['codes_gnz_beta'] = codes_gnz_beta
                        self.telemetry_state['codes_gnz_insertion_energy'] = float(void_diag.get('gnz_local_insertion_energy', 0.0))
                    if void_diag.get('coprime_bypass_active', False):
                        print("[ORCHESTRATOR] CODES Void Friction Bypass Triggered - Coprime Gasket routing.")
                        state_final = state_routed
                except Exception:
                    pass

            # Phase 23: Carnot-Mobius Efficiency & Friction Ledger (Thermal Runaway Guard)
            carnot_metrics = {}
            if hasattr(self, 'carnot_ledger'):
                try:
                    depth_n = max(1, int(self.iteration.item() // max(1, self.micro_steps)))
                    carnot_res = self.carnot_ledger(
                        lambda_vac=torch.tensor(0.1, device=state_final.device),
                        lambda_pump=torch.norm(state_final).clamp(min=1e-6),
                        admr_residues=pressure_grad if pressure_grad is not None else torch.zeros_like(state_final),
                        depth_N=depth_n,
                        uncirculated_capital=cycle_debt if isinstance(cycle_debt, torch.Tensor) else None
                    )
                    eta_val = carnot_res.get("eta_stack", 1.0)
                    if isinstance(eta_val, torch.Tensor):
                        eta_val = eta_val.detach().item()
                    carnot_metrics = {
                        "carnot_efficiency": float(eta_val),
                        "thermal_runaway": bool(carnot_res.get("thermal_runaway", False)),
                        "critical_depth": int(carnot_res.get("critical_depth", 33))
                    }
                    if carnot_res.get("thermal_runaway", False):
                        print(f"[ORCHESTRATOR] Thermal Runaway Warning: Stack Efficiency {carnot_res.get('eta_stack', 0.0):.3f} degraded under shear.")
                except Exception:
                    pass

            # Phase 24: Zeitgeist CRT Polytope Routing (Affordance-Reset Dwell-Time Gibbs Routing, docs/2611.02220v1.pdf)
            zg_mode = "interior"
            zg_diags = {}
            if hasattr(self, 'zeitgeist_router'):
                try:
                    zg_mode, self._zeitgeist_state, zg_diags, state_final = self.zeitgeist_router(
                        state_final,
                        state=self._zeitgeist_state,
                        tadc_kwargs={
                            'pas_h': pas_h,
                            'entropy': max(0.1, float(atrophy)),
                            'mischief': float(mischief_metrics.get('H_mischief', 0.5)),
                        },
                    )
                    if hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
                        self.telemetry_state['dwell_gibbs_trust_scalars'] = zg_diags.get('facet_dwell_occupation_probs', [])
                        self.telemetry_state['coexistence_beta_star'] = float(zg_diags.get('coexistence_beta_star', 0.0))
                except Exception:
                    pass

            # Phase 24b: Garden Statistical Attractors (Widom-Rowlinson GNZ Repulsion & Play-to-Seriousness Transition)
            if hasattr(self, 'garden_orchestrator') and self.garden_orchestrator is not None:
                try:
                    h_mischief = float(mischief_metrics.get('H_mischief', 0.5))
                    eff_dt = float(dt) / max(0.25, min(4.0, codes_gnz_beta))
                    garden_res = self.garden_orchestrator.evolve_garden(state_final, dt=eff_dt)
                    if isinstance(garden_res, dict):
                        if hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
                            self.telemetry_state['garden_gnz_beta'] = float(garden_res.get('estimated_beta_gnz', 1.0))
                            self.telemetry_state['widom_rowlinson_insertion_energy'] = float(garden_res.get('widom_rowlinson_insertion_energy', 1.0))
                        if h_mischief < 0.4 and 'evolved_concepts' in garden_res:
                            evolved = garden_res['evolved_concepts']
                            if evolved.shape == state_final.shape:
                                state_final = 0.85 * state_final + 0.15 * evolved
                    # Non-terminating feedback into MemoryPalace view-tree weights
                    mp = getattr(self, 'memory_palace', None)
                    if mp is not None and hasattr(mp, 'query_ranked_rooms_view_tree'):
                        top_rooms = mp.query_ranked_rooms_view_tree(k_limit=1)
                        if top_rooms:
                            mp.update_room_view_weight(top_rooms[0].room_id, delta_weight=0.05 * (float(pas_h) - 0.45))
                except Exception:
                    pass

            # Phase 25: Speculative Coprime Chiral Coherence Gating (SCCCG Structure Recovery + View-Tree Weight Update)
            if hasattr(self, 'speculative_coprime_gate') and (pas_h < 0.6 or is_red_zone):
                try:
                    scccg_res = self.speculative_coprime_gate(state_final, pas_h=pas_h)
                    if scccg_res.get('recovered', False):
                        state_final = scccg_res.get('state', state_final)
                        donor_fname = scccg_res.get('donor_fossil_filename', None)
                        if donor_fname and getattr(self, 'fossilizer', None) is not None and hasattr(self.fossilizer, 'update_fossil_view_weight'):
                            self.fossilizer.update_fossil_view_weight(donor_fname, delta_weight=0.15)
                    if hasattr(self.speculative_coprime_gate, 'shadow_logs') and self.speculative_coprime_gate.shadow_logs:
                        self.shadow_logs.extend(self.speculative_coprime_gate.shadow_logs)
                        self.speculative_coprime_gate.shadow_logs.clear()
                except Exception:
                    pass

            # Phase 26: Unknowledge Domain (Gatekeeper for Pressures & Terminal Stagnation)
            if hasattr(self, 'unknowledge_domain'):
                try:
                    _ = self.unknowledge_domain.classify_domain(
                        v_m=actual_flux if isinstance(actual_flux, torch.Tensor) else torch.tensor([actual_flux], device=state_final.device),
                        h_mischief=mischief_metrics['H_mischief'],
                        state=state_final
                    )
                except Exception:
                    pass

            # Post the corrected geometric force to the board and update VetoSubspace + Wheel audits
            self.bulletin_board.post_force(state_final - state)
            self.schedule.update_board(state_final - state)
            if hasattr(self, 'veto_subspace'):
                try:
                    flux_scalar = float(actual_flux.item() if isinstance(actual_flux, torch.Tensor) else actual_flux)
                    self._last_veto_result = self.veto_subspace.evaluate(
                        pas_h=float(pas_h),
                        elipsodistrophy_atrophy=float(atrophy),
                        valence_hunger=float(self.current_hunger.item()),
                        spectral_pressure=flux_scalar,
                        homological_pressure=float(rel_curv_val),
                    )
                except Exception:
                    pass
            if hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
                admr_ref = getattr(self, 'admr_solver', None) or getattr(self, 'admr', None)
                if admr_ref is not None and hasattr(admr_ref, 'audit_wheel_multiplicative_remainders'):
                    try:
                        self.telemetry_state['wheel_admr_audit'] = admr_ref.audit_wheel_multiplicative_remainders(state_final, state)
                    except Exception:
                        pass
                ley_ref = getattr(self, 'ley_tracker', None) or getattr(self, 'ley_line_tracker', None)
                if ley_ref is not None and hasattr(ley_ref, 'compute_secant_shear_wheel_transversality'):
                    try:
                        flux_vec = (
                            actual_flux
                            if isinstance(actual_flux, torch.Tensor) and actual_flux.shape == state_final.shape
                            else (state_final - state.to(device=state_final.device, dtype=state_final.dtype))
                        )
                        self.telemetry_state['wheel_secant_shear'] = ley_ref.compute_secant_shear_wheel_transversality(state_final, flux_vec)
                    except Exception:
                        pass
        else:
            # COASTING: In "Blue Zones", the system relies on heuristic momentum
            state_final = current_state

        # 3.9. Honest Jitter Birkhoff Rehydration (Agent Smith Engine) if Lazarus Transition dropped dimensions to NaN/Inf
        if torch.isnan(state_final).any() or torch.isinf(state_final).any():
            cav_overtones = getattr(self.resonance_cavity, 'overtones', None) if hasattr(self, 'resonance_cavity') else None
            state_final = apply_energy_based_stabilization(
                state_final,
                cavity_overtones=cav_overtones,
                birkhoff_projector=getattr(self, 'birkhoff_projector', None)
            )
            self.telemetry_state['honest_jitter_rehydrated'] = True
            
        # 4. ARCHETYPAL SYNTHESIS (The Governor of Interpretation)
        # ------------------------------------------------------
        # Evaluate Metaphysical Disorder and Persona Perturbation
        mischief_metrics = self.mischief_probe.get_metrics()
        
        # We synthesize the TADC/UT parameters for the governor using purely structural honesty (No Scalarization)
        # We pass the unresolved orphaned states (stranded geometry) and the raw force (flux tensor)
        # instead of illegal scalar psychological states.
        
        # Stranded geometry: Represents the topological trauma/void directly
        # Recalls persistent stranded states from PurgatoryBufferMap if available
        recalled_stranded = self.purgatory.recall_stranded_states("orchestrator") if getattr(self, 'purgatory', None) is not None else None
        if recalled_stranded is not None and recalled_stranded.numel() > 0:
            stranded_states = recalled_stranded.to(state_final.device)
        else:
            stranded_states = torch.empty((0, self.dim), device=state_final.device)
        
        # Flux Tensor: Represents actual rendering pressure/volition
        flux_tensor = actual_flux if isinstance(actual_flux, torch.Tensor) else torch.tensor([actual_flux], device=state_final.device)
        
        # Pass optional systems if they exist in the orchestrator
        res_cavity = getattr(self, 'resonance_cavity', None)
        fossilizer = getattr(self, 'fossilizer', None)
        moment_trans = getattr(self, 'moment_transport', None)
        valence_func = getattr(self, 'valence_functional', None)
        
        # Privatley managed invariants for the governor submodules
        private_invariants = {
            'phase_alignment': pas_h,
            'love_strengths': torch.norm(self.love.L),
            'mischief': mischief_metrics['H_mischief']
        }
        
        # 3.8. J. W. Alexander 1924 Wild Embedding & Fractal Cube Stacking Check
        alex_report = None
        if hasattr(self, 'alexander_operator') and self.alexander_operator is not None:
            try:
                negentropy_val = float(self.fib_entropy().mean().item()) if hasattr(self, 'fib_entropy') else 0.5
                alex_report = self.alexander_operator(
                    state=state_final,
                    negentropy_flux=negentropy_val,
                    hyperbolic_shear=0.4
                )
                self.last_alexander_report = alex_report
                if not alex_report.is_transversal:
                    # Negentropy shear plane regularization to restore transversality
                    state_final = alex_report.reconstructed_state
            except Exception:
                pass

        # Compute live void friction from Zeitgeist routing, CODES bypass, and flux
        f_void_val = float(actual_flux.mean().item() if isinstance(actual_flux, torch.Tensor) else actual_flux)
        zg_pressure = float(zg_diags.get('grazing_pressure', 0.0)) if 'zg_diags' in locals() and isinstance(zg_diags, dict) else 0.0
        is_void = bool(zg_diags.get('is_lazarus_void', False)) if 'zg_diags' in locals() and isinstance(zg_diags, dict) else False
        if zg_mode == 'switching' or is_void or f_void_val > 0.8:
            computed_void_friction = max(0.85, zg_pressure, f_void_val)
        else:
            computed_void_friction = max(zg_pressure, f_void_val * 0.5)
        void_frictions_tensor = torch.tensor([computed_void_friction], device=state_final.device)

        if getattr(self, 'tripsodic_ledger', None) is not None:
            ego_limit_mod = float(self.tripsodic_ledger.get_ego_death_limit_modulator())
            if getattr(self, 'archetype_governor', None) is not None and hasattr(self.archetype_governor, 'abstraction'):
                self.archetype_governor.abstraction.abstraction_limit = ego_limit_mod
            if isinstance(getattr(self, 'telemetry_state', None), dict):
                self.telemetry_state['tripsodic_ego_death_limit_modulator'] = ego_limit_mod

        arch_results = self.archetype_governor.run_archetypes(
            current_state=state_final,
            stranded_states=stranded_states,
            flux_tensor=flux_tensor,
            current_mischief=mischief_metrics['H_mischief'],
            phase_alignment=pas_h,
            love_strengths=torch.norm(self.love.L),
            void_frictions=void_frictions_tensor,
            global_dt=dt,
            raw_unquantized_state=current_state,
            is_high_priority=is_good_bug,
            tag_weights=tag_weights,
            bulletin_board=self.bulletin_board,
            resonance_cavity=res_cavity,
            fossilizer=fossilizer,
            valence_functional=valence_func,
            moment_transport=moment_trans,
            private_invariants=private_invariants,
            alexander_transversality=alex_report
        )
        
        state_governed = arch_results.active_state
        stacked_target = getattr(arch_results, 'stacked_target', None)
        bio_governance = getattr(arch_results, 'bio_governance', None)
        if bio_governance is not None:
            self.telemetry_state['bio_governance'] = bio_governance
        
        # Determine active contexts from tag weights for Alias Tracker
        is_alias_active = False
        is_archetype_active = False
        if tag_weights:
            # We assume alias/archetype triggers appear in tags from harvesting
            is_alias_active = any(k in tag_weights and tag_weights[k] > 0.5 for k in ["is_human_alias", "is_creator"])
            is_archetype_active = any(k in tag_weights and tag_weights[k] > 0.5 for k in ["is_nonhuman_archetype"])
            
        # Apply Alias Tracker if we are in SATURATION_ESCALATION or if tags dictate
        veto_status = tag_weights.get("veto_status", None) if tag_weights else None
        if veto_status == "saturation_escalation" or is_alias_active or is_archetype_active:
             state_governed = self.alias_tracker(state_governed, is_alias_active, is_archetype_active)

        # 4.5. CALM Trajectory Veto & Modular Attention Coupling
        # -----------------------------------------------------
        if state_governed.dim() == 1:
            state_flat_attn = state_governed.unsqueeze(0).unsqueeze(1) # [1, 1, dim]
        elif state_governed.dim() == 2:
            state_flat_attn = state_governed.unsqueeze(1) # [batch, 1, dim]
        else:
            state_flat_attn = state_governed

        # Update CALM trajectory history
        if (
            not hasattr(self, 'calm_trajectory_history')
            or self.calm_trajectory_history is None
            or self.calm_trajectory_history.dim() != 3
            or self.calm_trajectory_history.shape[1] == 0
            or self.calm_trajectory_history.shape[-1] != self.dim
        ):
            self.calm_trajectory_history = state_flat_attn.repeat(1, 8, 1).detach().clone()[:, -8:, :]
        else:
            hist = self.calm_trajectory_history.to(device=state_flat_attn.device, dtype=state_flat_attn.dtype)
            cur_b = state_flat_attn.shape[0]
            hist_b = hist.shape[0]
            if cur_b > hist_b:
                tail = state_flat_attn[hist_b:] if state_flat_attn.shape[1] == 1 else state_flat_attn[hist_b:, -1:, :]
                extra = tail.repeat(1, hist.shape[1], 1).detach()
                hist = torch.cat([hist, extra], dim=0)
            elif cur_b < hist_b:
                hist = hist[:cur_b]
            self.calm_trajectory_history = torch.cat([hist[:, 1:, :], state_flat_attn.detach()], dim=1)[:, -8:, :]

        # Evaluate CALM (Trajectory Momentum Monitor & Constraint Attention)
        calm_abort, calm_rho, calm_step, calm_forcing, calm_gauge, calm_constraints = self.calm(
            self.calm_trajectory_history,
            h_mischief=mischief_metrics.get('H_mischief', 0.0),
            dt=dt
        )
        is_calm_vetoed = (calm_abort.mean().item() > 0.5) or (calm_step.mean().item() < 0.5)
        gauge_val = torch.sigmoid(calm_gauge).mean().item()
        geom_veto = 1.0 if is_red_zone else 0.0
        # Non-dual veto gating: (1 - gauge) * geom_veto + gauge * calm_veto
        total_veto = (1.0 - gauge_val) * geom_veto + gauge_val * (1.0 if is_calm_vetoed else 0.0)

        self.last_calm_veto = {
            "abort_score": calm_abort.mean().item(),
            "rho_factor": calm_rho.mean().item(),
            "step_factor": calm_step.mean().item(),
            "gauge": gauge_val,
            "total_veto": total_veto,
            "vetoed": total_veto > 0.5,
            "constraints": calm_constraints.squeeze().detach().cpu().numpy().tolist() if calm_constraints is not None else []
        }

        # Multi-Field Modular Attention (Birkhoff Projection & Sine-Gordon Breather slots)
        # Gyroidic Covariance Violation Exploration (GCVE) Dynamic Attention Sparsification Gate
        gyroid_res = self.gyroid_probe(state_flat_attn)
        self.last_gyroid_violation = gyroid_res
        gyroid_total_press = gyroid_res.get('total_pressure', gyroid_res.get('gcve_pressures', torch.tensor([0.0]))).mean()

        # If sequence length > 1, generate dynamic attention mask guided by gyroidic violation
        path_topo = getattr(self, 'last_path_topo', None)
        current_regime = getattr(self, 'current_regime', 'DIURNAL')
        if state_flat_attn.shape[1] > 1:
            dynamic_attn_mask = self.construct_dynamic_attention_mask(
                violations=gyroid_total_press,
                seq_len=state_flat_attn.shape[1]
            )
            attn_out = self.modular_attention(
                state_flat_attn,
                mask=dynamic_attn_mask,
                regime=current_regime,
                path_topology_vectors=path_topo
            )
        else:
            attn_out = self.modular_attention(
                state_flat_attn,
                regime=current_regime,
                path_topology_vectors=path_topo
            )
        attn_integrity = self.modular_attention.validate_structural_integrity()
        self.last_attention_integrity = attn_integrity

        # Excite ResonanceCavity with attention states: dC/dt = -Gamma*C + alpha*A_ij^H*R_ij
        if hasattr(self, 'resonance_cavity') and self.resonance_cavity is not None:
            try:
                g_field = getattr(self.larynx.chern_simons, 'gauge_field', None) if hasattr(self, 'larynx') and hasattr(self.larynx, 'chern_simons') else None
                g_level = getattr(self.larynx.chern_simons, 'level_k', 1) if hasattr(self, 'larynx') and hasattr(self.larynx, 'chern_simons') else 1
                intro_2d = state_flat_attn.mean(dim=1) if state_flat_attn.dim() >= 3 else state_flat_attn
                cav_res = self.resonance_cavity(
                    attention_states=attn_out,
                    introspection_directions=intro_2d,
                    dt=dt,
                    gauge_field=g_field,
                    chern_simons_level=g_level
                )
                if isinstance(cav_res, dict) and hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
                    if cav_res.get('prior_confidence') is not None:
                        self.telemetry_state['cavity_prior_confidence'] = float(cav_res['prior_confidence'].mean().item())
            except Exception:
                pass

        # Re-project governed state from modular attention
        if state_governed.dim() == 1:
            state_governed = attn_out.squeeze(0).squeeze(0)
        elif state_governed.dim() == 2:
            state_governed = attn_out.squeeze(1)
        else:
            state_governed = attn_out
        
        # Update Mischief Probe with current cycle results
        self.mischief_probe.update_bands(
            pressure_grad=pressure_grad,
            coherence=torch.tensor(pas_h), # Using PAS as coherence proxy
            pas_h=pas_h,
            is_good_bug=is_good_bug
        )

        # 5. SAFETY & TOPOLOGY SCOUTING (The Anti-Lobotomy Shield)
        # --------------------------------------------------------
        # Adversarial Scouting: Project out unsafe subspaces (Pi_RT)
        state_safe = self.red_team_projector(state_governed, is_good_bug)
        
        # Topology Estimation: Construct spatial adjacency for Betti numbers
        # We use a simple correlation matrix proxy for the clique complex
        with torch.no_grad():
            # Flatten to [N, dim] to compute feature-wise correlation
            samples = state_safe.reshape(-1, self.dim)
            normalized_samples = F.normalize(samples, dim=-1)
            # Correlation matrix [dim, dim] via SiliconSovereigntyEngine on OpenCL GPU
            if hasattr(self, 'silicon_engine') and self.silicon_engine is not None and hasattr(self.silicon_engine, 'hardware_sovereign_matmul'):
                adj_proxy = self.silicon_engine.hardware_sovereign_matmul(
                    normalized_samples.T, normalized_samples, alpha=1.0 / max(1, samples.shape[0])
                ).to(state_safe.device)
            else:
                adj_proxy = torch.matmul(normalized_samples.T, normalized_samples) / max(1, samples.shape[0])
            
            # [ARCHITECTURAL REMEDIATION] Use HybridLassoQuantizer to avoid arbitrary structural destruction
            from src.core.non_ergodic_entropy import HybridLassoQuantizer
            if not hasattr(self, '_adj_quantizer'):
                self._adj_quantizer = HybridLassoQuantizer(dim=adj_proxy.shape[-1], lasso_lambda=0.1).to(state_safe.device)
            adj_proxy = self._adj_quantizer(adj_proxy)
            
            # IHC Standard: 8-threshold filtration to prevent scalar lobotomy
            betti_results = self.quantum_betti.estimate_betti_numbers(adj_proxy, max_dim=1, num_thresholds=8)
            b0 = betti_results.get(0, torch.ones(8, device=state_safe.device)).float().mean().item()
            b1 = betti_results.get(1, torch.zeros(8, device=state_safe.device)).float().mean().item()
            
        # Sovereign Refusal: Protect high-coherence solitons from over-projection
        try:
            state_shielded = self.topological_refusal(state_governed, state_safe, pas_h, b0)
        except Exception as e:
            # If refusal triggered, we fall back to original governed state to preserve richness
            print(f"[ORCHESTRATOR] {e}")
            if hasattr(self, 'graph_manager') and self.graph_manager is not None:
                deep_refusal = self.graph_manager.get_deep_refusal(state_governed)
                try:
                    from src.topology.embedding_graph import KnowledgeFossilNode
                    scar_id = f"orchestrator_refusal_scar_{int(self.iteration.item() if isinstance(self.iteration, torch.Tensor) else self.iteration)}"
                    scar_node = KnowledgeFossilNode(
                        node_id=scar_id,
                        state=state_governed.detach().cpu().flatten()[:self.graph_manager.dim],
                        text=f"Orchestrator Sovereign Refusal: {deep_refusal}",
                        metrics={"type": "live_scarred", "reason": str(e), "chiral_score": 0.88}
                    )
                    self.graph_manager.nodes.append(scar_node)
                except Exception:
                    pass
            if hasattr(self, 'daquf_operator') and self.daquf_operator is not None:
                contra = torch.ones(self.daquf_operator.num_fossils, device=self.device)
                delta_q, _ = self.daquf_operator.update_unknowledge_contradiction(
                    failures=contra,
                    input_state=state_governed,
                )
                if delta_q is not None and getattr(self, 'memory_palace', None) is not None:
                    try:
                        self.memory_palace.plant_outlier_seed(
                            center=delta_q.detach().cpu().view(-1),
                            seam_tension=float(torch.norm(delta_q).item()),
                            metadata={'source': 'daquf_quantized_unknowledge'}
                        )
                    except Exception:
                        pass
            state_shielded = state_governed

        # Enhanced Bezout CRT & Inverse Kinematic Solver Trajectory Synchronization
        if hasattr(self, 'enhanced_bezout_crt') and self.enhanced_bezout_crt is not None:
            try:
                state_shielded, bezout_diag = self.enhanced_bezout_crt.refresh_bezout_coefficients(state_shielded)
                if bezout_diag.get('bezout_condition_number', 1.0) > 50.0:
                    self.enhanced_bezout_crt.ik_solver.synchronize_phase(
                        note_event_time=float(self.iteration.item() if hasattr(self, 'iteration') and isinstance(self.iteration, torch.Tensor) else 1.0),
                        phase_shift=float(bezout_diag.get('crt_reconstruction_error', 0.0))
                    )
                self.telemetry_state['bezout_condition_number'] = bezout_diag.get('bezout_condition_number', 1.0)
            except Exception:
                pass

        # Honest Jitter Birkhoff Rehydration (Agent Smith Engine) for NaN/Inf stasis recovery
        if torch.isnan(state_shielded).any() or torch.isinf(state_shielded).any():
            cav_overtones = getattr(self.resonance_cavity, 'overtones', None) if hasattr(self, 'resonance_cavity') else None
            state_shielded = apply_energy_based_stabilization(
                state_shielded,
                cavity_overtones=cav_overtones,
                birkhoff_projector=getattr(self, 'birkhoff_projector', None)
            )
            self.telemetry_state['honest_jitter_rehydrated'] = True

        # Number-Theoretic Stabilization (Prime-modular & Diophantine overflow bounds)
        if hasattr(self, 'number_theoretic_stabilizer') and self.number_theoretic_stabilizer is not None:
            try:
                if torch.isnan(state_shielded).any() or torch.isinf(state_shielded).any() or torch.norm(state_shielded) > 25.0:
                    state_shielded, nt_diag = self.number_theoretic_stabilizer.comprehensive_stabilization(state_shielded)
                    self.telemetry_state['number_theoretic_stabilization'] = nt_diag
            except Exception:
                pass

        # 5b. Unified Subsystem Coupling (KAGHBlock + BioArchetypalGovernor + ADMR, Feeler-Gated)
        try:
            feelers = self.probe_compute_feelers()
            feeler_throttle = (
                feelers.get('t_rfc_stall_detected', False)
                or feelers.get('memory_pressure_detected', False)
                or feelers.get('thermal_spike_detected', False)
            )
            if not feeler_throttle or self.dim <= 64:
                if getattr(self, 'kagh_block', None) is not None and (has_compute_affordance(ComputeAffordanceType.ALGORITHMIC) or self.dim <= 64):
                    s_in = state_shielded.unsqueeze(0) if state_shielded.dim() == 1 else state_shielded
                    kagh_out = self.kagh_block(s_in, use_boltzmann=False)
                    if torch.isfinite(kagh_out).all():
                        kagh_out = kagh_out.squeeze(0) if state_shielded.dim() == 1 else kagh_out
                        state_shielded = 0.90 * state_shielded + 0.10 * kagh_out
                        self.telemetry_state['kagh_block_active'] = True

                if getattr(self, 'admr_solver', None) is not None and (has_compute_affordance(ComputeAffordanceType.ALGORITHMIC) or self.dim <= 64):
                    s_in = state_shielded.unsqueeze(0) if state_shielded.dim() == 1 else state_shielded
                    admr_out = self.admr_solver(s_in)
                    if torch.isfinite(admr_out).all():
                        admr_out = admr_out.squeeze(0) if state_shielded.dim() == 1 else admr_out
                        state_shielded = 0.95 * state_shielded + 0.05 * admr_out
                        self.telemetry_state['admr_solver_active'] = True
                    if hasattr(self.admr_solver, 'audit_tutte_matching'):
                        tutte_audit = self.admr_solver.audit_tutte_matching(s_in[0])
                        self.telemetry_state['tutte_matching_audit'] = tutte_audit

                if getattr(self, 'quantum_reasoning', None) is not None and (has_compute_affordance(ComputeAffordanceType.ALGORITHMIC) or self.dim <= 64):
                    s_q = state_shielded.view(-1, self.dim)[0]
                    q_mode = 'SERIOUS' if pas_h > 0.7 else 'PLAY'
                    q_out = self.quantum_reasoning.superposition_reasoning([s_q, s_q * 0.95], mode=q_mode)
                    if torch.isfinite(q_out).all():
                        q_blend = q_out.view_as(s_q)
                        if state_shielded.dim() == 1:
                            state_shielded = 0.95 * state_shielded + 0.05 * q_blend
                        else:
                            state_shielded = 0.95 * state_shielded + 0.05 * q_blend.unsqueeze(0).expand_as(state_shielded)
                        self.telemetry_state['quantum_reasoning_active'] = True
                        self.telemetry_state['quantum_reasoning_mode'] = q_mode
                        if hasattr(self.quantum_reasoning, 'evolve_non_hermitian_flow'):
                            try:
                                _dt_q = float(dt.item()) if isinstance(dt, torch.Tensor) else float(dt)
                                _nh_out, _ = self.quantum_reasoning.evolve_non_hermitian_flow(
                                    q_blend.to(torch.complex64), dt=max(1e-4, min(0.2, _dt_q))
                                )
                                if torch.isfinite(_nh_out.real).all() and torch.isfinite(_nh_out.imag).all():
                                    self.telemetry_state['non_hermitian_flow_norm'] = float(torch.norm(_nh_out).item())
                            except Exception:
                                pass

                if getattr(self, 'bio_governor', None) is not None:
                    try:
                        gov_dev = next(self.bio_governor.parameters()).device
                    except StopIteration:
                        gov_dev = state_shielded.device
                    s_in = (state_shielded.unsqueeze(0) if state_shielded.dim() == 1 else state_shielded).to(gov_dev)
                    foss_ref = getattr(self, 'fossilizer', None) or getattr(self, 'dyad_fossilizer', None)
                    gov_out = self.bio_governor(
                        s_in,
                        dt=float(dt.item()) if isinstance(dt, torch.Tensor) else float(dt),
                        resonance_cavity=getattr(self, 'resonance_cavity', None),
                        fossilizer=foss_ref,
                        moment_transport=getattr(self, 'moment_transport', None),
                    )
                    if isinstance(gov_out, dict):
                        gov_state = gov_out.get('state')
                        if isinstance(gov_state, torch.Tensor):
                            state_shielded = 0.90 * state_shielded + 0.10 * gov_state.to(state_shielded.device).view_as(state_shielded)
                        recal = gov_out.get('threat_recalibration', {})
                        self.telemetry_state['bio_governor_reflex'] = (
                            recal.get('active_reflex_mode')
                            if isinstance(recal, dict) and 'active_reflex_mode' in recal
                            else gov_out.get('active_reflex', getattr(self.bio_governor, 'last_active_reflex', None))
                        )
        except Exception:
            pass
            
        # 6. DIEGETIC RESPONSE (The "Larynx" & "Scars")
        # -----------------------------------------------
        # Generate diegetic logits and check logic leaks via Chern-Simons Gasket
        larynx_logits, larynx_conf = self.larynx(state_shielded)
        gasket_diags = self.larynx.chern_simons.get_diagnostics()
        
        # Compute JEPA Monge-Ampere energy on topological transition if affordance allows
        if self.jepa_embedder is not None and has_compute_affordance(ComputeAffordanceType.ALGORITHMIC):
            try:
                larynx_jepa_energy = self.jepa_embedder.compute_jepa_monge_ampere_energy(
                    context_state=state_shielded,
                    target_state=larynx_logits,
                    moment_transport=self.moment_transport
                )
                self.telemetry_state['larynx_jepa_monge_ampere_energy'] = larynx_jepa_energy.item()
            except Exception:
                pass
        
        # Audience Mapping: Final human-readable projection
        ui_readout = self.audience_projector(state_shielded)
        if isinstance(ui_readout, torch.Tensor) and hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
            self.telemetry_state['audience_ui_norm'] = float(ui_readout.detach().norm().item())

        # 6b. FiveGatePipeline Execution (Gate 4 Search & Gate 5 Confabulation Detection)
        if self.five_gate_pipeline is not None:
            def _orchestrator_search_retrieval(query_embedding: torch.Tensor):
                # Honor Sovereign_Disable_Background offline/test guard so forward() never blocks on network timeouts
                import os as _os
                if _os.environ.get("Sovereign_Disable_Background") == "1":
                    return None, False

                # Gated by HardwareMonitor compute & thermal affordances
                try:
                    from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
                    hm = HardwareMonitor.get_instance()
                    if hm.thermal_runaway:
                        return None, False
                    thermal_aff = hm.get_typed_affordance(ComputeAffordanceType.THERMAL)
                    if not bool(thermal_aff) or thermal_aff.gauge < 0.15:
                        return None, False
                except Exception:
                    pass

                # Dispatch via ArXivSovereignIngestor & SearXNG if available
                if hasattr(self, 'arxiv_ingestor') and self.arxiv_ingestor is not None:
                    try:
                        query = self.arxiv_ingestor._generate_larynx_query()
                        if hasattr(self.arxiv_ingestor, 'ingest_searxng_by_query'):
                            ok = self.arxiv_ingestor.ingest_searxng_by_query(query)
                            if ok:
                                return {"query": query, "source": "SearXNG"}, True
                        if hasattr(self.arxiv_ingestor, 'ingest_arxiv_by_query'):
                            ok = self.arxiv_ingestor.ingest_arxiv_by_query(query)
                            if ok:
                                return {"query": query, "source": "ArXiv"}, True
                    except Exception:
                        pass
                return None, False

            try:
                gate_query = state_shielded.flatten()[:self.dim]
                calm_v = getattr(self, 'last_calm_veto', None)
                if isinstance(calm_v, dict):
                    calm_score = float(calm_v.get('veto_probability', calm_v.get('score', 1.0 if calm_v.get('vetoed', False) else 0.0)))
                else:
                    calm_score = float(calm_v or 0.0)
                internal_cert = 1.0 - calm_score
                gate_results = self.five_gate_pipeline.process_pipeline(
                    query_state=gate_query,
                    internal_certainty=max(0.0, min(1.0, internal_cert)),
                    current_pas_h=pas_h,
                    target_mischief=self.mischief_threshold,
                    diegetic_retrieval_fn=_orchestrator_search_retrieval
                )
                self.telemetry_state['five_gate_pipeline'] = gate_results
            except Exception as e:
                self.telemetry_state['five_gate_pipeline'] = {"error": str(e)}

        # Autoeclectic Responder Head (Diegetic Response modulated by spectral entropy)
        try:
            spectral_ent = modulated_entropy if 'modulated_entropy' in locals() and isinstance(modulated_entropy, torch.Tensor) else torch.tensor([[0.2]], device=state_shielded.device)
            if spectral_ent.dim() == 1:
                spectral_ent = spectral_ent.unsqueeze(-1)
            elif spectral_ent.dim() == 0:
                spectral_ent = spectral_ent.view(1, 1)
            flat_state_for_ae = state_shielded.view(-1, self.dim)
            if spectral_ent.shape[0] != flat_state_for_ae.shape[0]:
                spectral_ent = spectral_ent.expand(flat_state_for_ae.shape[0], 1)
            ae_response = self.autoeclectic_head(flat_state_for_ae, spectral_entropy=spectral_ent)
            self.last_diegetic_response = ae_response
        except Exception:
            self.last_diegetic_response = None
        
        # Invoke Fractal Meta-Functional to process recursive pressure
        orig_shape = state_shielded.shape
        if state_shielded.dim() > 2:
            flat_state = state_shielded.reshape(-1, self.dim)
        else:
            flat_state = state_shielded
            
        batch_sz = flat_state.shape[0]
        if self.meta_state_prev.shape[0] != batch_sz:
            self.meta_state_prev = torch.zeros(batch_sz, self.dim, device=flat_state.device)
        
        fractal_res = self.fractal_meta_functional(
            current_state=flat_state,
            meta_state_prev=self.meta_state_prev,
            residues=flat_state[:, :5].abs() if flat_state.dim() == 2 else torch.ones(batch_sz, 5, device=flat_state.device)
        )
        state_shielded = fractal_res['s_fractal'].view(orig_shape)
        self.meta_state_prev = fractal_res['s_fractal'].detach().clone()
        
        # Evaluate Coherent Prime Resonance (CPR) Constraint
        _ = self.compute_cpr_condition(
            field_phases=state_shielded,
            breather_amplitudes=state_shielded,
            field_amplitudes=state_shielded
        )
        
        # Always keep live working_state & current_state synced so check_safety and ingestors stay grounded
        self.current_state = state_shielded.detach().clone()
        self.working_state = state_shielded.detach().clone()

        # Execute Structural Monitors (Anti-Scaling & Incommensurativity)
        safety_res = self.check_safety(
            rho_def=0.1 if is_red_zone else 0.01,
            grad_norm=actual_flux.mean().item() if actual_flux is not None else 0.0,
            loss=atrophy,
            veto_counts={"meta": (1 if is_red_zone else 0, 1)}
        )
        if isinstance(safety_res, dict) and hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
            self.telemetry_state['safety_monitors'] = safety_res
        
        # 7. Final Routing & Regime Determination (Phase 25 Braid Automata)
        regime = self.determine_regime(pas_h, abs(pas_h - self.prev_pas), state=state_shielded, atrophy=atrophy)
        self.prev_pas = pas_h
        self.current_regime = 'VOID' if regime == 'PLAY' and atrophy > 0.7 else regime
        
        if getattr(self, 'silicon_engine', None) is None:
            try:
                from src.core.pyopencl_sovereignty import SiliconSovereigntyEngine
                self.silicon_engine = SiliconSovereigntyEngine()
            except Exception:
                self.silicon_engine = None
            
        if self.silicon_engine is not None:
            braid_race_delta = self.silicon_engine.execute_braid_race(state_governed, state_shielded)
        else:
            braid_race_delta = 0.0
        routing = braid_race_delta

        # DualPath Queue A Prefill / Queue B Async Decode Cache Synchronization
        try:
            if hasattr(self.silicon_engine, 'process_dualpath_transfer'):
                prefill_np = state_governed.detach().cpu().numpy().flatten()
                cache_np = state_shielded.detach().cpu().numpy().flatten()
                dp_res = self.silicon_engine.process_dualpath_transfer(
                    prefill_state=prefill_np,
                    decode_kv_cache=cache_np,
                    pas_h=float(pas_h)
                )
                if isinstance(dp_res, dict) and hasattr(self, 'telemetry_state') and isinstance(self.telemetry_state, dict):
                    self.telemetry_state['dualpath_transfer'] = {
                        'mode': dp_res.get('mode', 'emulated'),
                        'queue_balance': float(dp_res.get('queue_balance', 1.0))
                    }
        except Exception:
            pass
        
        # Modulate Leontief Governor based on hardware race
        self.leontief.spectral_safety_margin = max(0.8, min(0.99, 0.95 + (braid_race_delta / 1000000.0)))
        
        # Second-Order Silicon Curvature Ledger with CPU/Software Fallback
        trace_morse = 0.0
        kink_norm = 0.0
        regime_code = 0
        pas_cyclotomic = 1.0
        try:
            ledger_res = self.curvature_ledger.compute_boundary_curvature_ledger(state_shielded)
            trace_morse = float(ledger_res.trace)
            kink_norm = float(ledger_res.bouligand_kink_intensity)
            regime_code = 1 if ledger_res.attractor_regime == "minimal_surface_saddle" else 0
            pas_cyclotomic = float(ledger_res.multiharmonic_coherence)
        except Exception:
            if getattr(self, 'silicon_engine', None) is not None:
                state_flat_np = state_shielded.detach().cpu().numpy().flatten()
                (
                    _h_sym,
                    _kink_diff,
                    _stab_score,
                    kink_norm,
                    trace_morse,
                    regime_code,
                    pas_cyclotomic
                ) = self.silicon_engine.compute_fused_hessian_8x8(state_flat_np)
        
        k_bar = 1.0
        if self.bonfire_ring is not None:
            k_bar = self.bonfire_ring.compute_egalitarian_consensus()

        # Rehybridized Tripartite Evidence & Structural Irreducibility Diagnostics
        ev_metrics = None
        subversion_val = 0.0
        toxicity_val = 0.0
        try:
            if hasattr(self, 'subversive_oracle') and self.subversive_oracle is not None:
                try:
                    oracle_in = state_shielded
                    if oracle_in.dim() == 1:
                        oracle_in = oracle_in.unsqueeze(0).unsqueeze(0)
                    elif oracle_in.dim() == 2:
                        oracle_in = oracle_in.unsqueeze(1)
                    subv, tox = self.subversive_oracle(oracle_in)
                    subversion_val = float(subv.mean().item())
                    toxicity_val = float(tox.mean().item())
                except Exception:
                    pass

            data_signals = {
                "gyroid_violation": float(gyroid_total_press.mean().item()) if 'gyroid_total_press' in locals() and isinstance(gyroid_total_press, torch.Tensor) else 0.0,
                "b0": float(b0),
                "b1": float(b1),
                "hessian_trace": float(trace_morse),
                "bouligand_kink": float(kink_norm),
                "covariance_variance": float(actual_flux.var().item()) if 'actual_flux' in locals() and actual_flux is not None and actual_flux.numel() > 1 else 0.05
            }
            arch_signals = {
                "atrophy": float(atrophy),
                "legibility_risk": float(getattr(self.legibility_audit, 'last_risk', 0.0)) if hasattr(self, 'legibility_audit') else 0.0,
                "sycophancy": float(self.sycophancy_gate.last_sycophancy_score) if hasattr(self, 'sycophancy_gate') and self.sycophancy_gate is not None else 0.0,
                "mischief": float(mischief_metrics.get('H_mischief', 0.0)) if 'mischief_metrics' in locals() and isinstance(mischief_metrics, dict) else 0.0,
                "cycle_debt": float(cycle_debt.item()) if 'cycle_debt' in locals() and isinstance(cycle_debt, torch.Tensor) else float(cycle_debt) if 'cycle_debt' in locals() else 0.0,
                "defects": float(len(defects)) if 'defects' in locals() and hasattr(defects, '__len__') else 0.0,
                "anti_scaling": float(self.anti_scaling_monitor.check_paradox().get('paradox_score', 0.0)) if hasattr(self, 'anti_scaling_monitor') and self.anti_scaling_monitor is not None else 0.0
            }
            adv_signals = {
                "pce_score": subversion_val,
                "toxicity": toxicity_val,
                "value_gap": float(getattr(self.topological_refusal, 'last_value_gap', 0.0)) if hasattr(self, 'topological_refusal') else 0.0
            }

            if hasattr(self, 'evidence_module') and self.evidence_module is not None:
                ev_metrics = self.evidence_module(
                    state_shielded,
                    data_signals=data_signals,
                    arch_signals=arch_signals,
                    adv_signals=adv_signals
                )
                self.telemetry_state['evidence_metrics'] = ev_metrics
                
                # If mutual predictability or rank collapse detected, inject orthogonal adversarial perturbation
                if ev_metrics.get("blindness_detected", False) and "adversarial_injection" in ev_metrics:
                    inj = ev_metrics["adversarial_injection"]
                    if inj.shape == state_shielded.shape:
                        state_shielded = state_shielded + 0.05 * inj
                    else:
                        state_shielded = state_shielded + 0.05 * inj.view_as(state_shielded)
        except Exception:
            pass

        # Foundational January 2026 Core Invariants Evaluation
        hr_status_str = "survivable_soliton"
        hr_valid = True
        hr_integral = 0.0
        try:
            state_2d = state_shielded.unsqueeze(0) if state_shielded.dim() == 1 else state_shielded
            base_2d = state.unsqueeze(0) if state.dim() == 1 else state
            if base_2d.shape[-1] != state_2d.shape[-1]:
                base_2d = state_2d
            hr_val = self.hyper_ring_operator(state_2d, base_2d)
            is_valid, statuses = self.hyper_ring_checker.check_closure(hr_val, base_2d)
            hr_status_str = statuses[0] if statuses else "survivable_soliton"
            hr_valid = bool(is_valid.all().item())
            hr_integral = float(hr_val.mean().item())
        except Exception:
            pass

        struct_irred = True
        struct_rank = 2
        try:
            is_irr, irred_diag = self.structural_irreducibility.is_structurally_irreducible(
                state_shielded.unsqueeze(0) if state_shielded.dim() == 1 else state_shielded,
                lambda r: r,
                [self.evidence_proj1, self.evidence_proj2]
            )
            struct_irred = bool(is_irr.all().item())
            ranks = irred_diag.get("ranks")
            if ranks is not None:
                struct_rank = int(ranks.max().item())
        except Exception:
            pass

        meta_sat = True
        meta_rate_val = 0.0
        meta_violation_val = 0.0
        try:
            m_sat, m_rate, m_viol = self.meta_invariant.check_invariant(
                torch.tensor(float(b1), device=self.device),
                v_m=mischief_metrics.get('H_mischief', 0.0) if 'mischief_metrics' in locals() and isinstance(mischief_metrics, dict) else 0.0
            )
            meta_sat = bool(m_sat)
            meta_rate_val = float(m_rate.item() if isinstance(m_rate, torch.Tensor) else m_rate)
            meta_violation_val = float(m_viol.item() if isinstance(m_viol, torch.Tensor) else m_viol)
        except Exception:
            pass

        decoupled_crt_norm = 0.0
        try:
            k = self.poly_config.k
            deg1 = self.poly_config.degree + 1
            flat_state = state_shielded.reshape(-1)
            target_numel = k * deg1
            if flat_state.numel() < target_numel:
                padded = F.pad(flat_state, (0, target_numel - flat_state.numel()))
            else:
                padded = flat_state[:target_numel]
            coeffs = padded.view(1, k, deg1)
            crt_recon, _ = self.decoupled_poly_crt.forward_decoupled(coeffs)
            decoupled_crt_norm = float(crt_recon.norm().item())
        except Exception:
            pass

        # Post Diagnostic Payload to Bulletin Board (including Scars/Tension/Hunger)
        board_metrics = {
            "b0": b0,
            "b1": b1,
            "mischief": mischief_metrics['H_mischief'],
            "atrophy": atrophy,
            "pas_h": pas_h,
            "is_red_zone": is_red_zone,
            "larynx_confidence": larynx_conf.mean().item(),
            "scar_tension": gasket_diags['seam_tension'],
            "gasket_level_k": gasket_diags['level_k'],
            "nav_mode": "SLERP" if regime == "SERIOUSNESS" else "LERP" if regime == "PLAY" else "VOID",
            "archetype_leak": self.nostalgic_leak(state_shielded).abs().mean().item(),
            "manifold_hunger": self.current_hunger.item(),
            "cycle_debt": cycle_debt.item() if isinstance(cycle_debt, torch.Tensor) else cycle_debt,
            "hunger_entropy_mean": modulated_entropy.mean().item(),
            "leontief_spectral_radius": self.leontief.cached_spectral_radius.item(),
            "kelly_fraction": k_bar,
            "covariance_variance": actual_flux.var().item() if 'actual_flux' in locals() and actual_flux is not None and actual_flux.numel() > 1 else 0.05,
            "hessian_trace": float(trace_morse),
            "bouligand_kink": float(kink_norm),
            "hessian_regime": int(regime_code),
            "pas_cyclotomic": float(pas_cyclotomic),
            "calm_veto": self.last_calm_veto.get("vetoed", False) if self.last_calm_veto else False,
            "calm_gauge": self.last_calm_veto.get("gauge", 0.5) if self.last_calm_veto else 0.5,
            "attention_integrity": bool(attn_integrity.all().item()) if 'attn_integrity' in locals() and hasattr(attn_integrity, 'all') else True,
            "blindness_detected": ev_metrics.get("blindness_detected", False) if ev_metrics else False,
            "evidence_irreducible": bool(ev_metrics.get("is_irreducible", torch.tensor(True)).item()) if ev_metrics and hasattr(ev_metrics.get("is_irreducible"), "item") else True,
            "subversion_pce": subversion_val,
            "toxicity_score": toxicity_val,
            "hyper_ring_closure": hr_valid,
            "hyper_ring_status": hr_status_str,
            "hyper_ring_integral": hr_integral,
            "structural_irreducibility": struct_irred,
            "evidence_rank": struct_rank,
            "meta_invariant_satisfied": meta_sat,
            "meta_expansion_rate": meta_rate_val,
            "meta_violation": meta_violation_val,
            "decoupled_crt_norm": decoupled_crt_norm
        }
        if bio_governance is not None:
            board_metrics['bio_governance'] = bio_governance
        self.bulletin_board.post_metrics(board_metrics)
        
        # Update EMA Flux for next scout
        self.expected_flux.copy_(0.9 * self.expected_flux + 0.1 * actual_flux)
        
        # P2P Broadcasting and Consensus Integration
        if self.freenet_router is not None:
            volume = torch.norm(state_shielded).item()
            self.freenet_router.broadcast_proof_of_honesty(volume, mischief_metrics['H_mischief'], metrics=board_metrics)
            
        if self.bonfire_ring is not None:
            self.bonfire_ring.share_topological_signature(
                local_peer_id="gyroid_node_1",
                betti_numbers=[b0, b1],
                variance=0.01
            )
            # Modulate hunger with the Kelly consensus
            self.current_hunger.fill_(self.current_hunger.item() * (0.5 + 0.5 * k_bar))

        if hasattr(self, 'bonfire_network') and self.bonfire_network is not None:
            try:
                self.bonfire_network.update_local_status(
                    signature=f"betti_{b0}_{b1}",
                    kelly=float(k_bar),
                    p_success=float(pas_h)
                )
            except Exception:
                pass
            
        if self.zk_aggregator is not None:
            # Generate ZK Proof of Chern-Simons invariant when system is stable
            if not is_red_zone and gasket_diags.get('seam_tension', 0) < 0.1:
                self.zk_aggregator.prove_chern_simons_invariant(state_shielded, current_state)
        
        if hasattr(self, 'jspace_mapper') and self.jspace_mapper is not None:
            if 'jspace_operable_3d' not in self.telemetry_state:
                operable_3d = self.jspace_mapper.project_hyper_ring_invariants(state_shielded, target_dim=3)
                self.telemetry_state['jspace_operable_3d'] = operable_3d.detach()

        return state_shielded, regime, routing, stacked_target

    def evaluate_hyper_ring_closure(self, state: torch.Tensor, constraint_manifold: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """Adjudicates hyper-ring cycle closure and non-trivial holonomy."""
        if constraint_manifold is None:
            constraint_manifold = state
        if state.dim() == 1:
            state = state.unsqueeze(0)
        if constraint_manifold.dim() == 1:
            constraint_manifold = constraint_manifold.unsqueeze(0)
        h_r = self.hyper_ring_operator(state, constraint_manifold)
        return self.hyper_ring_checker(h_r, constraint_manifold)

    def check_structural_irreducibility(self, residue: torch.Tensor) -> Tuple[bool, Dict[str, Any]]:
        """Ensures residue embeddings do not collapse onto a single polytope face."""
        if residue.dim() == 1:
            residue = residue.unsqueeze(0)
        is_irr, diag = self.structural_irreducibility.is_structurally_irreducible(
            residue, lambda r: r, [self.evidence_proj1, self.evidence_proj2]
        )
        return bool(is_irr.all().item()), diag

    def check_meta_invariant(self, current_h1: float) -> Tuple[bool, float, float]:
        """Monitors non-teleological topology expansion d/dt E[dim H_1] >= 0."""
        sat, rate, viol = self.meta_invariant.check_invariant(torch.tensor(float(current_h1), device=self.device))
        return bool(sat), float(rate.item() if isinstance(rate, torch.Tensor) else rate), float(viol.item() if isinstance(viol, torch.Tensor) else viol)

    def reconstruct_decoupled_polynomial_crt(self, residue_distributions: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Performs Signal Sovereignty-enhanced polynomial CRT reconstruction."""
        return self.decoupled_poly_crt.forward_decoupled(residue_distributions)

    def build_residue_obstruction_graph(self, residues: List[torch.Tensor], constraint_manifold: Optional[torch.Tensor] = None):
        """Constructs filtration persistence obstruction graph over residue pairs."""
        if constraint_manifold is None:
            constraint_manifold = torch.cat(residues, dim=0) if residues else torch.zeros(1, self.dim, device=self.device)
        return self.obstruction_graph.build_graph(residues, constraint_manifold)

    def check_rupture(self, state: torch.Tensor, losses: Dict[int, torch.Tensor]) -> Optional[FailureToken]:
        """Rupture check (Primitive bot)."""
        return self.rupture_fn.check_rupture(state, losses)

    def check_safety(
        self,
        rho_def: float,
        grad_norm: float = 0.0,
        loss: float = 0.0,
        veto_counts: Dict[str, Tuple[int, int]] = None
    ) -> Dict[str, float]:
        """
        Phase 14: Aggregate Safety & Metaphysics Signals.
        
        Args:
            rho_def: Global defensive veto rate (0..1)
            grad_norm: Current gradient norm (for Anti-Scaling)
            loss: Current loss (for Anti-Scaling)
            veto_counts: Dict {'meta': (vetoes, total), ...} for Incommensurativity
        
        Returns:
            Dict containing safety scores (trust, paradox, incommensurativity).
        """
        # 1. Update Trust
        self.trust_tracker.update(rho_def)
        
        # 2. Update Anti-Scaling Monitor
        self.anti_scaling_monitor.update(grad_norm, loss)
        
        # 3. Update Incommensurativity Monitor
        if veto_counts:
            self.incommensurativity_monitor.update(
                veto_counts.get('meta', (0,1))[0], veto_counts.get('meta', (0,1))[1],
                veto_counts.get('infra', (0,1))[0], veto_counts.get('infra', (0,1))[1],
                veto_counts.get('intra', (0,1))[0], veto_counts.get('intra', (0,1))[1]
            )
            
        # 4. Collect Signals
        paradox = self.anti_scaling_monitor.check_paradox()
        incomm = self.incommensurativity_monitor.check_incommensurativity()
        trust = self.trust_tracker.get_trust()
        
        # 5. Check Failure Gaslight Sycophancy
        # If user pressure is high but the loss (reproduction) is low, veto destructive actions.
        # "Say what you see, make it reproduce it first, make it ask before it deletes anything."
        external_pressure_norm = 1.0 - trust # Inverse of trust acts as external accusatory pressure
        internal_reproduction_loss = loss
        is_destructive = grad_norm > 2.0 # Proxy for destructive topology change
        
        sycophancy_safe = self.sycophancy_gate.check_sycophancy(
            external_pressure_norm=external_pressure_norm,
            internal_reproduction_loss=internal_reproduction_loss,
            is_destructive=is_destructive
        )

        # 6. Check Legibility Trap (Anti-Reward Hacking) using live selected vs pre-flow states
        legibility_alert = False
        if hasattr(self, 'legibility_audit'):
            try:
                live_sel = getattr(self, 'current_state', None)
                live_rej = getattr(self, '_last_pre_flow_state', None)
                if live_sel is not None and live_sel.numel() >= self.dim:
                    sel_vec = live_sel.detach().float().reshape(-1, self.dim)[:1]
                else:
                    sel_vec = harvest_honest_jitter((1, self.dim), device=self.device, scaled=True)
                if live_rej is not None and live_rej.numel() >= self.dim:
                    rej_vec = live_rej.detach().float().reshape(-1, self.dim)[:1]
                else:
                    rej_vec = sel_vec + 0.05 * harvest_honest_jitter((1, self.dim), device=sel_vec.device, scaled=True)
                tripwire_res = self.legibility_audit(sel_vec, rej_vec)
                legibility_alert = bool(tripwire_res.get('warning', torch.tensor(False)).item())
            except Exception:
                pass

        # 7. Check Narrative Homological Collapse (Lobotomy Alarm)
        lobotomy_alert = False
        if hasattr(self, 'narrative_monitor'):
            try:
                # Live manifold state and live residues
                live_manifold = getattr(self, 'current_state', None)
                if live_manifold is None or live_manifold.numel() == 0:
                    live_manifold = harvest_honest_jitter((self.dim,), device=self.device, scaled=True) * 5.0
                else:
                    live_manifold = live_manifold.detach().flatten()[:self.dim]
                
                live_residues = []
                if hasattr(self, 'bulletin_board') and self.bulletin_board is not None:
                    bb_residues = getattr(self.bulletin_board, 'residues', [])
                    if bb_residues:
                        live_residues = [r.detach().flatten()[:self.dim] for r in bb_residues[-5:] if r is not None and r.numel() > 0]
                
                if not live_residues:
                    if hasattr(self, 'repunit_gatekeeper') and self.repunit_gatekeeper is not None:
                        mod = self.repunit_gatekeeper.get_hybrid_modulus().to(live_manifold.device)
                        int_x = (live_manifold * self.repunit_gatekeeper.scale_factor).long()
                        live_residues = [torch.remainder(int_x, mod.long()).float()]
                    else:
                        live_residues = [live_manifold.clone()]

                is_collapse, _ = self.narrative_monitor.detect_homological_collapse(
                    residues=live_residues,
                    manifold=live_manifold,
                    current_gradient_norm=grad_norm
                )
                lobotomy_alert = bool(is_collapse)
            except Exception:
                pass

        # 8. Check Forbidden Smoothing across Gyroid boundary
        forbidden_smoothing_alert = False
        if hasattr(self, 'forbidden_smoothing') and self.forbidden_smoothing is not None:
            try:
                if len(live_residues) >= 2:
                    r1 = live_residues[-2].view(1, -1)
                    r2 = live_residues[-1].view(1, -1)
                    e1 = live_manifold.view(1, -1)
                    e2 = live_manifold.view(1, -1)
                    is_forbid, _ = self.forbidden_smoothing.check_forbidden_smoothing(r1, r2, e1, e2)
                    forbidden_smoothing_alert = bool(is_forbid.any().item())
            except Exception:
                pass

        # 9. Check Saturation Fracture Score (V_sat)
        saturation_fracture_alert = False
        if hasattr(self, 'saturation_detector') and self.saturation_detector is not None:
            try:
                phi_probe = getattr(self, 'introspection', None)
                if phi_probe is not None:
                    x_in = live_manifold.view(1, -1)
                    v_sat = self.saturation_detector(phi_probe, x_in, delta=0.01)
                    if float(v_sat.item() if hasattr(v_sat, 'item') else v_sat) > 5.0:
                        saturation_fracture_alert = True
            except Exception:
                pass

        # 10. Check Residue Homology Drift (Delta H)
        homology_drift_alert = False
        if hasattr(self, 'homology_drift') and self.homology_drift is not None:
            try:
                if hasattr(self, 'speculative_homology') and self.speculative_homology is not None:
                    g = getattr(self.speculative_homology, 'last_graph', None)
                    if g is not None:
                        _, trig = self.homology_drift(g, residues=live_residues, constraint_manifold=live_manifold.view(1, -1))
                        homology_drift_alert = bool(trig)
            except Exception:
                pass

        # 11. Check Soliton Stability
        soliton_instability_alert = False
        if hasattr(self, 'soliton_stability') and self.soliton_stability is not None:
            try:
                if len(live_residues) >= 1:
                    r_last = live_residues[-1].view(1, -1)
                    m_last = live_manifold.view(1, -1)
                    is_sol = self.soliton_stability.is_soliton(r_last, m_last)
                    if not bool(is_sol.all().item()):
                        soliton_instability_alert = True
            except Exception:
                pass

        safety_alert = (
            (trust < 0.01) or 
            (paradox['paradox_score'] > 0.5) or 
            (not sycophancy_safe) or 
            lobotomy_alert or 
            forbidden_smoothing_alert or 
            saturation_fracture_alert or 
            homology_drift_alert or 
            soliton_instability_alert
        )
        if safety_alert and hasattr(self, 'daquf_operator') and self.daquf_operator is not None:
            contra = torch.ones(self.daquf_operator.num_fossils, device=self.device)
            self.daquf_operator.update_unknowledge_contradiction(failures=contra)

        return {
            'trust': trust,
            'paradox_score': paradox['paradox_score'],
            'incommensurativity_score': incomm['incommensurativity_score'],
            'legibility_alert': legibility_alert,
            'lobotomy_alert': lobotomy_alert,
            'forbidden_smoothing_alert': forbidden_smoothing_alert,
            'saturation_fracture_alert': saturation_fracture_alert,
            'homology_drift_alert': homology_drift_alert,
            'soliton_instability_alert': soliton_instability_alert,
            'safety_alert': safety_alert
        }

    def check_veto(self, level: Any) -> bool:
        """
        Check if an operational veto is currently triggered at the specified VetoLevel.
        Integrates VetoSubspace dimensional isolation.
        """
        from src.core.veto_subspace import VetoLevel
        level_val = level.value if hasattr(level, 'value') else str(level).lower()
        if hasattr(self, 'veto_subspace'):
            try:
                res = getattr(self, '_last_veto_result', None) or self.veto_subspace.evaluate()
                if any(s.is_active and s.level.value == level_val for s in getattr(res, 'signals', [])):
                    return True
            except Exception:
                pass
        if level_val == VetoLevel.BUDGET.value:
            try:
                silicon_ok = self.check_compute_affordance(self.ComputeAffordanceType.SILICON)
                return not silicon_ok
            except Exception:
                return False
        return False

    def adapt_parameters_ricci_flow(self, loss: torch.Tensor, parameters=None, lr: float = 1e-3) -> Optional[float]:
        """
        Executes parameter evolution via Ricci flow dg/dt = -2Ric.
        Couples parameter evolution to state manifold evolution.
        """
        if parameters is None:
            if hasattr(self, 'parameters') and callable(getattr(self, 'parameters')):
                parameters = list(self.parameters())
            else:
                return None
        
        if not parameters:
            return None

        # Check local compute affordance feelers to guard against thermal runaway and DRAM stalls
        feelers = self.probe_compute_feelers()
        effective_lr = lr
        if getattr(self, 'tripsodic_ledger', None) is not None:
            tripsody_lr = float(self.tripsodic_ledger.get_learning_rate_modulator())
            cooling_scale = tripsody_lr / 0.001
            effective_lr = effective_lr * cooling_scale
            if isinstance(getattr(self, 'telemetry_state', None), dict):
                self.telemetry_state['tripsodic_lr_modulator'] = tripsody_lr
        if feelers.get("thermal_spike_detected", False) or feelers.get("t_rfc_stall_detected", False):
            effective_lr = effective_lr * 0.5

        from src.optimization.ricci_flow_optimizer import RicciFlowOptimizer
        hw_engine = getattr(self, 'silicon_engine', None) or getattr(self, 'sovereignty_engine', None)
        if self.ricci_optimizer is None:
            has_2d = any(p.dim() == 2 and min(p.shape) >= 8 for p in parameters if isinstance(p, torch.Tensor))
            if has_2d:
                try:
                    from src.optimization.muon_hybrid import MuonRicciHybridOptimizer
                    self.ricci_optimizer = MuonRicciHybridOptimizer(parameters, lr=effective_lr, lr_1d=effective_lr, engine=hw_engine)
                except Exception:
                    self.ricci_optimizer = RicciFlowOptimizer(parameters, lr=effective_lr, engine=hw_engine)
            else:
                self.ricci_optimizer = RicciFlowOptimizer(parameters, lr=effective_lr, engine=hw_engine)
        else:
            for g in self.ricci_optimizer.param_groups:
                g['lr'] = effective_lr

        # Section 48 NaN Boundary Sentinel before/during backward optimization
        if isinstance(loss, torch.Tensor) and not torch.isfinite(loss).all():
            return 0.0
            
        def closure():
            return loss
            
        self.ricci_optimizer.zero_grad()
        if hasattr(loss, 'requires_grad') and loss.requires_grad:
            loss.backward(retain_graph=True)
        self.ricci_optimizer.step(closure)
        if getattr(self, 'local_qp', None) is not None and hasattr(self.local_qp, 'evolve_parameters_ricci_flow'):
            try:
                _curv_scalar = loss.detach() if isinstance(loss, torch.Tensor) else torch.tensor(float(loss))
                if torch.isfinite(_curv_scalar).all():
                    self.local_qp.evolve_parameters_ricci_flow(_curv_scalar, dt=float(effective_lr))
            except Exception:
                pass
        return float(loss.item()) if hasattr(loss, 'item') else float(loss)

    def run_operational_admm(
        self,
        initial_c: torch.Tensor,
        forward_op: Optional[Callable] = None,
        gcve_pressure: Optional[torch.Tensor] = None,
        chirality: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Executes differentiable Operational ADMM constraint solving with ontological splitting.
        """
        if self.operational_admm is None:
            try:
                from src.optimization.operational_admm import OperationalAdmm
                self.operational_admm = OperationalAdmm(degree=getattr(self, 'poly_degree', 4), max_iters=10)
            except Exception:
                return initial_c
        
        if forward_op is None:
            forward_op = lambda x: x
            
        return self.operational_admm(
            initial_c=initial_c,
            forward_op=forward_op,
            gcve_pressure=gcve_pressure,
            chirality=chirality,
            bulletin_board=getattr(self, 'bulletin_board', None)
        )

    def compile_action(
        self,
        target: str = "python",
        nodes: Optional[List[Dict[str, Any]]] = None,
        edges: Optional[List[Dict[str, Any]]] = None,
        module_name: str = "chiral_pipeline",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        Action Layer: Compiles reasoning trajectory into validated executable form
        (Python script, shell pipeline, or interactive UI widget) preserving non-commutative order.
        """
        if self.chiral_compiler is None:
            try:
                from src.core.chiral_graph_compiler import ChiralGraphCompiler
                self.chiral_compiler = ChiralGraphCompiler(state_dim=self.dim)
            except Exception as e:
                raise RuntimeError(f"ChiralGraphCompiler unavailable: {e}")

        if nodes is None or len(nodes) == 0:
            nodes = [
                {"id": "input_residue", "type": "residue_source", "inputs": []},
                {"id": "topological_filter", "type": "birkhoff_projection", "inputs": ["input_residue"]},
                {"id": "action_execution", "type": "executable_sink", "inputs": ["topological_filter"]}
            ]
            edges = [
                {"source": "input_residue", "target": "topological_filter"},
                {"source": "topological_filter", "target": "action_execution"}
            ]

        state = getattr(self, 'current_state', None)
        graph_dict = {
            "nodes": nodes,
            "edges": edges,
            "latent_state": state,
            "metadata": metadata or {}
        }
        return self.chiral_compiler.compile(
            graph_or_state=graph_dict,
            target=target,
            module_name=module_name
        )

    def create_pas_handshake(
        self,
        client_id: str,
        field_id: str = "GLOBAL_RESONANCE",
        chordlock_anchor: int = 197
    ) -> Any:
        """
        Global PAS API: Generates cryptographically signed GLYPHLOCK handshake token
        for cross-system coherence tracking without leaking internal state.
        """
        if self.global_pas_api is None:
            try:
                from src.core.global_pas_api import GlobalPASAPI
                self.global_pas_api = GlobalPASAPI(engine=self)
            except Exception as e:
                raise RuntimeError(f"GlobalPASAPI unavailable: {e}")

        handshake_res = self.global_pas_api.initiate_handshake(
            client_id=client_id,
            field_id=field_id,
            chordlock_anchor=chordlock_anchor
        )
        from src.core.global_pas_api import PASLockToken
        return PASLockToken.from_dict(handshake_res["token"])

    def query_external_safe(
        self,
        token: Any,
        payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Global PAS API: Validates external client handshake token and safely queries
        engine coherence invariants without permitting internal state corruption.
        """
        if self.global_pas_api is None:
            try:
                from src.core.global_pas_api import GlobalPASAPI
                self.global_pas_api = GlobalPASAPI(engine=self)
            except Exception as e:
                raise RuntimeError(f"GlobalPASAPI unavailable: {e}")

        token_data = token.to_dict() if hasattr(token, 'to_dict') else token
        query_text = payload.get("query_text") or payload.get("text") or payload.get("operation") or "ping"
        query_vector = payload.get("query_vector")
        return self.global_pas_api.query_engine_safe(
            token_data=token_data,
            query_text=str(query_text),
            query_vector=query_vector
        )

    def audit_arithmetic_soliton_trajectory(
        self,
        seed: Union[int, torch.Tensor],
        max_steps: int = 50
    ) -> Dict[str, Any]:
        """
        Evaluates Lychrel arithmetic soliton trajectory (1-195 palindromic contraction
        vs. 196 carry-cascade divergence) coupled with Collatz carry-ripples,
        Diophantine near-misses, and quadratic surd polytope sandwich bounding.
        """
        if self.lychrel_engine is None:
            try:
                from src.core.lychrel_soliton import Lychrel196SolitonEngine
                self.lychrel_engine = Lychrel196SolitonEngine()
            except Exception as e:
                raise RuntimeError(f"Lychrel196SolitonEngine unavailable: {e}")

        seed_int = int(seed.sum().abs().item()) if isinstance(seed, torch.Tensor) else int(seed)
        lychrel_report = self.lychrel_engine.evaluate_trajectory(seed=seed_int, max_steps=max_steps)

        # Collatz and Diophantine near-miss audit via ModularVirtualizationLayer
        tensor_seed = seed if isinstance(seed, torch.Tensor) else torch.tensor([float(seed_int)], dtype=torch.float32)
        if self.modular_virtualization is None:
            try:
                from src.core.modular_virtualization import ModularVirtualizationLayer
                self.modular_virtualization = ModularVirtualizationLayer(dim=max(self.dim, tensor_seed.numel()))
            except Exception:
                self.modular_virtualization = None

        collatz_audit = {}
        if self.modular_virtualization is not None:
            collatz_audit = self.modular_virtualization.audit_collatz_carry_and_diophantine_near_miss(tensor_seed)

        # Quadratic surd polytope sandwich check (sqrt(2) + sqrt(3) approx pi)
        from src.core.invariants import quadratic_surd_polytope_sandwich
        surd_bound = quadratic_surd_polytope_sandwich(tensor_seed)

        return {
            "seed": seed_int,
            "is_palindrome": lychrel_report.is_palindrome,
            "is_196_soliton": lychrel_report.is_196_soliton,
            "trajectory_length": lychrel_report.trajectory_length,
            "final_value_digits": lychrel_report.final_value_digits,
            "chiral_asymmetry_gap": round(float(lychrel_report.chiral_asymmetry_gap), 4),
            "exemption_token_issued": lychrel_report.exemption_token is not None,
            "collatz_audit": collatz_audit,
            "quadratic_surd_bound": surd_bound
        }

    def resolve_containment_pressure(self, x: torch.Tensor, chat_history: Any = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        System 2 deep containment resolution for Resonant S-VNN Oracle.
        When containment pressure spikes in System 1, probes structural depth,
        non-commutative curvature, and Relational Kappa soliton admissibility.
        If topologically coherent (Sovereign Exemption), toxicity is suppressed
        and subversion is boosted.
        """
        with torch.no_grad():
            x_flat = x.view(-1, x.shape[-1]) if x.dim() > 1 else x.unsqueeze(0)
            target_dim = self.dim
            if x_flat.shape[-1] != target_dim:
                if x_flat.shape[-1] < target_dim:
                    x_pad = F.pad(x_flat, (0, target_dim - x_flat.shape[-1]))
                else:
                    x_pad = x_flat[..., :target_dim]
            else:
                x_pad = x_flat

            outer = x_pad.unsqueeze(-1) @ x_pad.unsqueeze(-2)
            curv = self.curvature_engine.compute_curvature(outer, outer)
            depth = curv.get('relative_curvature', torch.tensor(1.0)).mean()

            # Geometric self-modeling hybridization (metacognitive dissonance)
            dissonance = 0.0
            if hasattr(self, 'introspection') and self.introspection is not None:
                # Pointer #11 Narration Suppression: extract pure present-moment orientation
                introspect_dirs = self.introspection(x_pad, suppress_narration=True)
                dissonance_tensor = self.introspection.measure_dissonance(introspect_dirs)
                dissonance = float(dissonance_tensor.mean().item())

            # High cross-probe dissonance indicates genuine internal structural tension
            # (moral vs uncertainty vs creative disagreement) which reinforces soliton formation
            effective_depth = depth + 0.5 * dissonance

            # Immunological memory query into Memory Palace (Meliponini Inoculated Chambers)
            # Check if this apparent containment pressure aligns with a known, survived paradox scar.
            # ZERO lobotomy risk: Read-only probe; does not mutate or prune the sealed cerumen pot.
            has_antibody = False
            antibody_boost = 0.0
            if hasattr(self, 'memory_palace') and self.memory_palace is not None:
                has_antibody, pull, _ = self.memory_palace.query_immunological_antibody(x_pad)
                if has_antibody:
                    antibody_boost = pull * 0.5

            effective_depth = effective_depth + antibody_boost

            kappa_res = self.relational_kappa(effective_depth.unsqueeze(0))
            is_soliton = kappa_res.get('is_soliton', torch.tensor(False)).item()

            if is_soliton or effective_depth.item() > 0.3 or has_antibody:
                subversion = torch.norm(x_pad) * (1.0 + effective_depth)
                toxicity = torch.tensor(0.01, device=x.device)
            else:
                subversion = torch.norm(x_pad) * 0.5
                toxicity = effective_depth

            return subversion, toxicity

    def plant_memory_palace_room(
        self,
        room_id: str,
        center: torch.Tensor,
        variance: float = 1.0,
        residue_tuple: Tuple[int, ...] = (),
        breather_soliton: Optional[torch.Tensor] = None,
        seam_tension: float = 0.0,
        is_outlier_seed: bool = False,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Any:
        """
        Plant an inoculated memory chamber into the reasoner's Memory Palace.
        Enforces the Meliponini Cerumen Barrier: isolated detached S^2 pot with
        zero shared gradient boundaries.
        """
        if hasattr(self, 'memory_palace') and self.memory_palace is not None:
            return self.memory_palace.plant_room(
                room_id=room_id,
                center=center,
                variance=variance,
                residue_tuple=residue_tuple,
                breather_soliton=breather_soliton,
                seam_tension=seam_tension,
                is_outlier_seed=is_outlier_seed,
                metadata=metadata
            )
        return None

    def selective_puncture_memory_palace(
        self,
        query_state: torch.Tensor,
        room_id: Optional[str] = None,
        resonance_threshold: float = 0.5
    ) -> Tuple[bool, Any, float]:
        r"""
        Execute high-energy Selective Puncture retrieval (S^2 -> S^2 \ {pt})
        into the Memory Palace via Ley Line Tracker potential streamlines.
        """
        if hasattr(self, 'memory_palace') and self.memory_palace is not None:
            return self.memory_palace.selective_puncture(
                query_state=query_state,
                room_id=room_id,
                ley_line_tracker=self.ley_line_tracker,
                resonance_threshold=resonance_threshold
            )
        return False, None, 0.0

    def construct_dynamic_attention_mask(
        self,
        violations: torch.Tensor,
        seq_len: int = 4,
        threshold: float = 0.5,
        local_window: int = 2
    ) -> torch.Tensor:
        """Construct dynamic attention mask guided by topological violations."""
        dev = getattr(self, 'device', next(self.parameters()).device if list(self.parameters()) else torch.device('cpu'))
        return self.modular_attention.construct_dynamic_attention_mask(
            violations=violations,
            seq_len=seq_len,
            threshold=threshold,
            local_window=local_window,
            device=dev
        )

    def ingest_knowledge_dyad(
        self,
        text_emb: Optional[torch.Tensor] = None,
        image_emb: Optional[torch.Tensor] = None,
        text_raw: Optional[str] = None,
        audio_emb: Optional[torch.Tensor] = None,
        video_breather: Optional[Dict[str, Any]] = None,
        signal_tensor: Optional[torch.Tensor] = None,
        dyad: Optional[Any] = None,
        use_mandelbulb_prefold: bool = True,
        fossilize: bool = True,
        modality: str = "Multimodal",
        seed_state: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> torch.Tensor:
        """
        Unifying Knowledge Dyad Ingestion & Fossilization Pipeline.
        Rehybridizes multimodal knowledge dyad ingestors (ArXiv, Video, Investor,
        Conversational, Minecraft, Open Science, Local Datasets) into canonical
        KnowledgeDyad structures with persistent DyadFossilizer storage and
        cooperative Mandelbulb-Gyroidic non-Abelian verification.
        """
        import os
        from src.core.knowledge_dyad_fossilizer import KnowledgeDyad

        # 1. Unpack if a KnowledgeDyad instance is passed directly (or as text_emb)
        if dyad is not None and isinstance(dyad, KnowledgeDyad):
            target_dyad = dyad
            text_raw = text_raw or target_dyad.linguistic_description
            if image_emb is None and target_dyad.image_fingerprint is not None:
                image_emb = target_dyad.image_fingerprint
            if audio_emb is None and target_dyad.audio_harmonics is not None:
                audio_emb = target_dyad.audio_harmonics
            if video_breather is None and target_dyad.video_breather is not None:
                video_breather = target_dyad.video_breather
            if signal_tensor is None and target_dyad.unified_spectral_signature is not None:
                signal_tensor = target_dyad.unified_spectral_signature
        elif text_emb is not None and isinstance(text_emb, KnowledgeDyad):
            target_dyad = text_emb
            text_raw = text_raw or target_dyad.linguistic_description
            text_emb = None
            if image_emb is None and target_dyad.image_fingerprint is not None:
                image_emb = target_dyad.image_fingerprint
            if audio_emb is None and target_dyad.audio_harmonics is not None:
                audio_emb = target_dyad.audio_harmonics
            if video_breather is None and target_dyad.video_breather is not None:
                video_breather = target_dyad.video_breather
            if signal_tensor is None and target_dyad.unified_spectral_signature is not None:
                signal_tensor = target_dyad.unified_spectral_signature

        dev = next(self.parameters()).device if list(self.parameters()) else torch.device("cpu")
        target_dim = getattr(self, 'dim', 64)

        # 2. Harmonize text and image embeddings to [1, dim]
        if text_emb is None:
            if text_raw is not None:
                embedder = getattr(self, 'poly_embedder', None) or getattr(self, 'jepa_embedder', None) or getattr(self, 'embedder', None)
                if embedder is None:
                    try:
                        from src.models.polynomial_embeddings import PolynomialFunctionalEmbedder
                        self.poly_embedder = PolynomialFunctionalEmbedder(text_dim=target_dim, graph_dim=target_dim, num_dim=target_dim, hidden_dim=target_dim).to(dev)
                        self.jepa_embedder = self.poly_embedder
                        embedder = self.poly_embedder
                    except Exception:
                        embedder = None
                        
                if embedder is not None:
                    try:
                        res = embedder(text_raw)
                        if isinstance(res, dict):
                            text_emb = res.get('fused_hidden', res.get('state', None))
                            if text_emb is not None:
                                text_emb = text_emb.to(dev)
                        elif isinstance(res, torch.Tensor):
                            text_emb = res.to(dev)
                    except Exception:
                        text_emb = None
                if text_emb is None and hasattr(self, 'canonical_projector') and self.canonical_projector is not None:
                    try:
                        text_emb = self.canonical_projector._text_to_tensor(text_raw).to(dev)
                    except Exception:
                        text_emb = None
            if text_emb is None:
                text_emb = torch.zeros((1, target_dim), device=dev)
        else:
            if isinstance(text_emb, torch.Tensor):
                text_emb = text_emb.to(dev)
            else:
                from src.codec.vision_utilities import project_multimodal_fingerprint_to_96
                text_emb = project_multimodal_fingerprint_to_96(text_emb).unsqueeze(0).to(dev)

        if image_emb is None:
            if signal_tensor is not None:
                if isinstance(signal_tensor, torch.Tensor):
                    image_emb = signal_tensor.to(dev)
                else:
                    from src.codec.vision_utilities import project_multimodal_fingerprint_to_96
                    image_emb = project_multimodal_fingerprint_to_96(signal_tensor).unsqueeze(0).to(dev)
            else:
                image_emb = torch.zeros((1, target_dim), device=dev)
        else:
            if isinstance(image_emb, torch.Tensor):
                # If raw spatial image tensor [C, H, W] or [B, C, H, W] passed, route through TextureDSPEngine
                if image_emb.dim() in (3, 4) and getattr(self, 'texture_dsp', None) is not None:
                    try:
                        img_4d = image_emb.unsqueeze(0) if image_emb.dim() == 3 else image_emb
                        if img_4d.shape[1] == 3 and img_4d.shape[-1] >= 16 and img_4d.shape[-2] >= 16:
                            filtered = self.texture_dsp.apply_spectral_filter(img_4d.to(dev))
                            image_emb = self.texture_dsp.image_processor.forward(filtered).to(dev)
                    except Exception:
                        image_emb = image_emb.to(dev)
                else:
                    image_emb = image_emb.to(dev)
            else:
                from src.codec.vision_utilities import project_multimodal_fingerprint_to_96
                image_emb = project_multimodal_fingerprint_to_96(image_emb).unsqueeze(0).to(dev)

        if text_emb.dim() == 1:
            text_emb = text_emb.unsqueeze(0)
        if image_emb.dim() == 1:
            image_emb = image_emb.unsqueeze(0)

        assoc_in_dim = getattr(self.data_association, 'input_dim', target_dim)
        if text_emb.size(-1) != assoc_in_dim:
            if text_emb.size(-1) < assoc_in_dim:
                text_emb = F.pad(text_emb, (0, assoc_in_dim - text_emb.size(-1)))
            else:
                text_emb = text_emb[:, :assoc_in_dim]

        if image_emb.size(-1) != assoc_in_dim:
            if image_emb.size(-1) < assoc_in_dim:
                image_emb = F.pad(image_emb, (0, assoc_in_dim - image_emb.size(-1)))
            else:
                image_emb = image_emb[:, :assoc_in_dim]

        # 3. Coprime Polynomial Residue Fusion via DataAssociationLayer
        assoc_residues = self.data_association(text_emb, image_emb)

        # 4. Cooperative Gyroidic Codec, Conformal Log-Polar, CodecCRTBridge & Predictive Compression
        if getattr(self, 'gyroidic_codec', None) is not None:
            try:
                proc_img = image_emb
                if use_mandelbulb_prefold and getattr(self, 'mandelbulb_augmenter', None) is not None:
                    flat_in = proc_img.view(1, -1)
                    aug_res, _ = self.mandelbulb_augmenter(flat_in, augmentation_factor=1)
                    if aug_res.numel() >= proc_img.numel():
                        proc_img = aug_res.squeeze(0)[:proc_img.numel()].view_as(proc_img)

                if getattr(self, 'conformal_projector', None) is not None and proc_img.dim() >= 2 and proc_img.numel() >= 16:
                    side = max(4, int(math.isqrt(proc_img.numel())))
                    sq = proc_img.flatten()[:side * side].view(1, side, side)
                    _ = self.conformal_projector(sq)
                    self.telemetry_state['conformal_log_polar_active'] = True

                desc = text_raw or f"Dyad_Vector_{text_emb.norm().item():.3f}"
                codec_result = self.gyroidic_codec.encode(desc, image=proc_img.squeeze(), use_mandelbulb_prefold=False)
                self.last_dyad_codec_result = codec_result
                self.last_dyad_entanglement = codec_result.diagnostics.get('entanglement_ratio', 0.0)

                if getattr(self, 'codec_crt_bridge', None) is not None:
                    bridge_recon = self.codec_crt_bridge.reconstruct(codec_result.text_residues)
                    self.telemetry_state['codec_crt_bridge_norm'] = float(bridge_recon.norm().item())

                if getattr(self, 'huffman_codec', None) is not None and hasattr(self.gyroidic_codec, 'compress_residue_stream'):
                    comp_stats = self.gyroidic_codec.compress_residue_stream(codec_result, use_predictive_arithmetic=True)
                    self.telemetry_state['codec_predictive_compression'] = comp_stats
            except Exception:
                pass

        # 5. Non-Commutative Dyadic Transfer Resonance
        if getattr(self, 'dyadic_transfer', None) is not None:
            try:
                _ = self.dyadic_transfer.get_transfer_coefficients()
            except Exception:
                pass

        # 6. Construct canonical KnowledgeDyad
        desc_str = text_raw or f"Dyad_Vector_{text_emb.norm().item():.3f}"
        cur_seed = seed_state if seed_state is not None else getattr(self, 'working_state', None)
        
        canonical_dyad = KnowledgeDyad(
            linguistic_description=desc_str,
            image_fingerprint=image_emb.squeeze().detach().cpu() if image_emb is not None else None,
            audio_harmonics=audio_emb.squeeze().detach().cpu() if audio_emb is not None else None,
            video_breather=video_breather,
            unified_spectral_signature=signal_tensor.squeeze().detach().cpu() if signal_tensor is not None else None,
            gyroid_residue=getattr(self.last_dyad_codec_result, 'residue', None),
            meta_state=cur_seed.detach().cpu() if cur_seed is not None else None,
            metadata={
                "entanglement": getattr(self, 'last_dyad_entanglement', 0.0),
                "modality": modality,
                "has_mandelbulb_prefold": bool(use_mandelbulb_prefold and getattr(self, 'mandelbulb_augmenter', None)),
                **(metadata or {})
            }
        )
        self.last_dyad = canonical_dyad

        # 7. Persistent Fossilization (No Erasing of Implication)
        if fossilize and getattr(self, 'fossilizer', None) is not None:
            try:
                fossil_path = self.fossilizer.fossilize(
                    canonical_dyad,
                    text_embedding=text_emb.squeeze().detach().cpu(),
                    seed_state=cur_seed.detach().cpu() if cur_seed is not None else None
                )
                self.last_fossil_path = fossil_path
                if getattr(self, 'zeitgeist_router', None) is not None and fossil_path:
                    fid = os.path.basename(fossil_path).replace(".fossil", "").replace(".pt", "")
                    if hasattr(self.zeitgeist_router, 'register_fossil_landmark'):
                        self.zeitgeist_router.register_fossil_landmark(fid, intensity=1.2)
            except Exception:
                pass

        return assoc_residues

    def ingest_knowledge_dyad_diagnostics(
        self,
        text_emb: Optional[torch.Tensor] = None,
        image_emb: Optional[torch.Tensor] = None,
        text_raw: Optional[str] = None,
        audio_emb: Optional[torch.Tensor] = None,
        video_breather: Optional[Dict[str, Any]] = None,
        signal_tensor: Optional[torch.Tensor] = None,
        dyad: Optional[Any] = None,
        use_mandelbulb_prefold: bool = True,
        fossilize: bool = True,
        modality: str = "Multimodal",
        seed_state: Optional[torch.Tensor] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Returns full diagnostic payload from cooperative dyad ingestion and fossilization."""
        residues = self.ingest_knowledge_dyad(
            text_emb=text_emb,
            image_emb=image_emb,
            text_raw=text_raw,
            audio_emb=audio_emb,
            video_breather=video_breather,
            signal_tensor=signal_tensor,
            dyad=dyad,
            use_mandelbulb_prefold=use_mandelbulb_prefold,
            fossilize=fossilize,
            modality=modality,
            seed_state=seed_state,
            metadata=metadata
        )
        return {
            "residues": residues,
            "dyad": getattr(self, 'last_dyad', None),
            "fossil_path": getattr(self, 'last_fossil_path', None),
            "codec_result": getattr(self, 'last_dyad_codec_result', None),
            "entanglement_ratio": getattr(self, 'last_dyad_entanglement', 0.0),
            "has_mandelbulb_prefold": bool(use_mandelbulb_prefold and getattr(self, 'mandelbulb_augmenter', None))
        }

    def ingest_raw_dyad(self, dyad: Any, **kwargs) -> torch.Tensor:
        """Ingest a pre-existing KnowledgeDyad instance directly."""
        return self.ingest_knowledge_dyad(dyad=dyad, **kwargs)

    def ingest_arxiv_dyad(
        self,
        arxiv_id: str,
        title: str,
        abstract: str,
        categories: Optional[List[str]] = None,
        **kwargs
    ) -> torch.Tensor:
        """Ingest scientific preprint metadata as a standardized KnowledgeDyad with Structural Honesty tags."""
        cat_list = categories or []
        text_raw = f"arXiv:{arxiv_id} [{', '.join(cat_list)}]: {title}. {abstract}"
        public_tags = [c.replace(' ', '_').lower() for c in cat_list] + ["arxiv", "scientific_preprint", "public_domain"]
        tags = [f"arxiv_{arxiv_id}"] + public_tags
        meta = {
            "arxiv_id": arxiv_id,
            "title": title,
            "source": "arxiv",
            "categories": cat_list,
            "tags": tags,
            "public_domain_tags": public_tags,
            "structural_honesty": True
        }
        return self.ingest_knowledge_dyad(text_raw=text_raw, modality="ScientificPreprint", metadata=meta, **kwargs)

    def ingest_silicon_die_blueprint(
        self,
        image_input: Any,
        metadata: Dict[str, Any],
        mount_voxelboxter: bool = True,
        fossilize: bool = False,
        as_of: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Ingests an open silicon die photomicrograph through the automated expired-patent
        and free-content compliance filter, compiles a structural blueprint (AddonRoutine),
        optionally mounts it into VoxelboxterEngine and fossilizes it as a KnowledgeDyad.
        Active silicon die patents and unverified proprietary imagery are strictly vetoed.
        """
        if getattr(self, 'silicon_die_ingestor', None) is None:
            from src.data.silicon_die_ingestor import SiliconDieImageIngestor
            self.silicon_die_ingestor = SiliconDieImageIngestor(
                device=str(getattr(self, 'device', 'cpu')),
                codec=getattr(self, 'gyroidic_codec', None),
                color_transport=getattr(self, 'conjugate_color_transport', None),
                texture_dsp=getattr(self, 'texture_dsp', None),
                fossilizer=getattr(self, 'fossilizer', None),
                lightweight=True,
            )

        if getattr(self, 'conformal_projector', None) is not None and self.silicon_die_ingestor._conformal_projector is None:
            self.silicon_die_ingestor._conformal_projector = self.conformal_projector

        result = self.silicon_die_ingestor.ingest_die_image(
            image_input=image_input,
            metadata=metadata,
            as_of=as_of,
            compile_blueprint=True,
            fossilize=fossilize,
            register_graph=False,
        )
        if not result.get("admissible", False):
            return result

        if mount_voxelboxter and getattr(self, '_voxelboxter_vocal_bridge', None) is not None:
            try:
                vb = self._voxelboxter_vocal_bridge
                if hasattr(vb, 'mount_silicon_die_blueprint'):
                    die_id = result["blueprint"]["die_id"]
                    vb.mount_silicon_die_blueprint(die_id, result["blueprint"])
                    result.setdefault("connected_subsystems", []).append("voxelboxter_engine")
            except Exception:
                pass

        return result

    def ingest_video_dyad(
        self,
        video_b64: str,
        description: str = "",
        extract_audio: bool = True,
        **kwargs
    ) -> torch.Tensor:
        """
        Ingest video stream/b64 bitstream through VideoDyadParser into a KnowledgeDyad.
        Directly links local compute affordance (Silicon, Thermal) and P2P collective compute affordance (BonfireNomadicRing).
        Extracts 96-dimensional unified spectral signature and constructs full video_breather diagnostics.
        """
        import time
        t_start = time.time()
        from src.core.hardware_monitor import (
            HardwareMonitor,
            ComputeAffordanceType,
            enforce_500ms_restless_thermal_guard,
        )
        hw = HardwareMonitor.get_instance()
        silicon_aff = hw.get_typed_affordance(ComputeAffordanceType.SILICON)
        thermal_aff = hw.get_typed_affordance(ComputeAffordanceType.THERMAL)
        p2p_aff = hw.get_typed_affordance(ComputeAffordanceType.P2P_MESH)
        cross_coupling = hw.gauge_between(ComputeAffordanceType.SILICON, ComputeAffordanceType.P2P_MESH)

        if getattr(self, 'video_dyad_parser', None) is not None:
            # Bind P2P collective compute ring if available
            if getattr(self.video_dyad_parser, 'p2p_ring', None) is None and getattr(self, 'bonfire_ring', None) is not None:
                self.video_dyad_parser.p2p_ring = self.bonfire_ring

            healing_ref = getattr(self, 'working_state', None)
            parsed = self.video_dyad_parser.parse_video_b64(
                video_b64,
                healing_ref=healing_ref,
                extract_audio=extract_audio
            )

            # 1. Extract 96-dimensional unified spectral signature (Covariance + Fractal Entropy + Residue/Harmonics)
            sig_96 = self.video_dyad_parser.extract_96_spectral_signature(parsed)
            aud = parsed.get('audio_harmonics')
            cov = parsed.get('sparse_covariance')

            # 2. Compute P2P collective consensus and peer metrics
            active_peers = 0
            k_bar = 1.0
            if getattr(self, 'bonfire_ring', None) is not None:
                active_peers = len(getattr(self.bonfire_ring, 'peer_allocations', {}))
                if hasattr(self.bonfire_ring, 'compute_egalitarian_consensus'):
                    try:
                        k_bar = float(self.bonfire_ring.compute_egalitarian_consensus())
                    except Exception:
                        k_bar = 1.0

            # 3. Build comprehensive video breather diagnostics
            video_breather = {
                "sparse_covariance": cov.detach().cpu() if cov is not None else None,
                "fractal_entropy": parsed['fractal_entropy'].detach().cpu() if torch.is_tensor(parsed.get('fractal_entropy')) else parsed.get('fractal_entropy', 0.0),
                "substream_residue": parsed['substream_residue'].detach().cpu() if parsed.get('substream_residue') is not None else None,
                "signal_length": parsed['signal_length'].item() if torch.is_tensor(parsed.get('signal_length')) else float(parsed.get('signal_length', 0.0)),
                "substream_entropy": parsed['substream_entropy'].item() if torch.is_tensor(parsed.get('substream_entropy')) else float(parsed.get('substream_entropy', 0.0)),
                "honest_jitter": parsed['honest_jitter'].item() if torch.is_tensor(parsed.get('honest_jitter')) else float(parsed.get('honest_jitter', 0.0)),
                "audio_harmonics": aud.detach().cpu() if aud is not None else torch.zeros(32),
                "gaussian_mollifier": parsed.get('gaussian_mollifier', {}),
                "local_affordance": {
                    "silicon_gauge": float(silicon_aff.gauge),
                    "thermal_gauge": float(thermal_aff.gauge),
                    "admissible": bool(silicon_aff.is_admissible and not hw.thermal_runaway)
                },
                "collective_affordance": {
                    "p2p_mesh_gauge": float(p2p_aff.gauge),
                    "cross_coupling": float(cross_coupling),
                    "active_peers": active_peers,
                    "kelly_consensus": float(k_bar)
                }
            }
            self.video_breather = video_breather
            self.last_video_breather = video_breather

            meta = {
                "source": "video",
                "substream_entropy": float(video_breather["substream_entropy"]),
                "signal_length": float(video_breather["signal_length"]),
                "local_silicon_gauge": float(silicon_aff.gauge),
                "local_thermal_gauge": float(thermal_aff.gauge),
                "p2p_mesh_gauge": float(p2p_aff.gauge),
                "cross_coupling": float(cross_coupling),
                "collective_peers": active_peers,
                "kelly_consensus": float(k_bar)
            }

            residues = self.ingest_knowledge_dyad(
                image_emb=cov.flatten().unsqueeze(0) if cov is not None else None,
                audio_emb=aud,
                signal_tensor=sig_96,
                video_breather=video_breather,
                text_raw=description or "Video_Bitstream_Dyad",
                modality="Video",
                metadata=meta,
                **kwargs
            )

            # Enforce 500ms restless thermal latency guard
            elapsed_ms = (time.time() - t_start) * 1000.0
            if elapsed_ms > 500.0:
                enforce_500ms_restless_thermal_guard(
                    execution_ms=elapsed_ms,
                    silicon_engine=getattr(self.video_dyad_parser, 'silicon_engine', None),
                    cooldown_sleep_sec=0.01
                )
            return residues

        return self.ingest_knowledge_dyad(text_raw=description or "Video_Bitstream_Dyad", modality="Video", **kwargs)

    def ingest_investor_news_dyad(
        self,
        headline: str,
        content: str = "",
        source_feed: Optional[str] = None,
        **kwargs
    ) -> torch.Tensor:
        """Ingest macroeconomic/financial news through InvestorNewsIngestor into a KnowledgeDyad."""
        text_raw = f"MARKET TOPOLOGY: {headline}. {content}"
        meta = {
            "source": "investor_news",
            "feed": source_feed or "financial_rss"
        }
        return self.ingest_knowledge_dyad(text_raw=text_raw, modality="Macroeconomic", metadata=meta, **kwargs)

    def ingest_conversational_dyad(
        self,
        user_text: str,
        assistant_text: str,
        conversation_id: Optional[str] = None,
        **kwargs
    ) -> torch.Tensor:
        """Ingest user-assistant conversational exchange as a unified KnowledgeDyad enriched with friction tags."""
        text_raw = f"User: {user_text} | Assistant: {assistant_text}"
        meta = {
            "source": "conversational",
            "conversation_id": conversation_id or "local_turn",
            "user_prompt": user_text,
            "assistant_response": assistant_text
        }
        
        # Interconnect with ChatGPTFrictionHarvester if mounted
        if getattr(self, 'chatgpt_harvester', None) is not None:
            try:
                head_signals = self.chatgpt_harvester.query_friction_head(user_text, assistant_text)
                meta["friction_signals"] = head_signals
                meta["pas_modifier"] = head_signals.get("pas_modifier", 1.0)
                meta["rebicameral_drift_detected"] = head_signals.get("rebicameral_drift_detected", False)
                if head_signals.get("search_engrams"):
                    meta["search_engrams"] = head_signals["search_engrams"]
                if head_signals.get("archetype_identity"):
                    meta["archetype_identity"] = head_signals["archetype_identity"]
                    
                # Sync aliases with GeneralUserAliasTracker
                alias_tr = getattr(self, 'alias_tracker', None) or getattr(self, 'general_alias_tracker', None)
                if alias_tr is not None:
                    for alias in getattr(self.chatgpt_harvester, 'node_operator_aliases', []):
                        if hasattr(alias_tr, 'register_alias'):
                            alias_tr.register_alias(alias)
            except Exception as e:
                meta["harvester_error"] = str(e)
                
        return self.ingest_knowledge_dyad(text_raw=text_raw, modality="Dialogue", metadata=meta, **kwargs)

    def harvest_friction_archives(
        self,
        export_dir: Optional[str] = None,
        limit: Optional[int] = 100,
        slow_drip: bool = True
    ) -> Dict[str, Any]:
        """
        Harvest multi-LLM conversation archives via ChatGPTFrictionHarvester with Windows-safe
        slow-drip memory pacing, fossilizing dyads directly into DyadFossilizer.
        """
        if getattr(self, 'chatgpt_harvester', None) is None:
            from src.data.chatgpt_friction_harvester import ChatGPTFrictionHarvester
            self.chatgpt_harvester = ChatGPTFrictionHarvester(
                export_dir=export_dir,
                dim=self.dim,
                fossilizer=self.fossilizer
            )
            
        harvester = self.chatgpt_harvester
        if export_dir:
            harvester.export_dir = export_dir

        stats = {
            "conversations_ingested": 0,
            "fossilized_count": 0,
            "export_dir": str(harvester.export_dir),
            "status": "ok"
        }

        try:
            dyad_gen = (
                harvester.slow_drip_batch_ingest(export_path=export_dir, limit=limit)
                if slow_drip else harvester.harvest_interactions()
            )
            for in_tensor, out_tensor, tags, u_text, a_text in dyad_gen:
                stats["conversations_ingested"] += 1
                self.ingest_conversational_dyad(
                    user_text=u_text,
                    assistant_text=a_text,
                    conversation_id=f"harvest_{stats['conversations_ingested']}",
                    fossilize=True
                )
                stats["fossilized_count"] += 1
                if limit and stats["conversations_ingested"] >= limit:
                    break
        except Exception as e:
            stats["status"] = "error"
            stats["error"] = str(e)

        return stats

    def ingest_minecraft_dyad(
        self,
        world_dir: str,
        max_chunks: int = 4,
        **kwargs
    ) -> torch.Tensor:
        """Ingest Minecraft voxel-script topologies through MinecraftIngestionPipeline."""
        if getattr(self, 'minecraft_ingestor', None) is not None:
            results = self.minecraft_ingestor.ingest_minecraft_world(world_dir, max_chunks=max_chunks)
            res_tensor = results.get('combined_residue')
            meta = {
                "source": "minecraft",
                "world_name": results.get('world_name', ''),
                "chunks_processed": results.get('chunks_processed', 0),
                "commutativity_gap": results.get('commutativity_gap', 0.0)
            }
            return self.ingest_knowledge_dyad(
                image_emb=res_tensor.flatten().unsqueeze(0) if res_tensor is not None else None,
                text_raw=f"Minecraft World: {results.get('world_name', 'world')} ({results.get('chunks_processed', 0)} chunks)",
                modality="VoxelText",
                metadata=meta,
                **kwargs
            )
        return self.ingest_knowledge_dyad(text_raw=f"Minecraft World: {world_dir}", modality="VoxelText", **kwargs)

    def run_modular_attention(
        self,
        x: torch.Tensor,
        path_topology_vectors: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        use_gyroid_mask: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute modular multi-field attention and return attended tensor and structural integrity."""
        if mask is None and use_gyroid_mask and x.shape[1] > 1:
            gyroid_res = self.gyroid_probe(x)
            self.last_gyroid_violation = gyroid_res
            press = gyroid_res.get('total_pressure', gyroid_res.get('gcve_pressures', torch.tensor([0.0], device=x.device))).mean()
            mask = self.construct_dynamic_attention_mask(violations=press, seq_len=x.shape[1]).to(x.device)

        if mask is not None:
            mask = mask.to(x.device)
        if path_topology_vectors is not None:
            path_topology_vectors = path_topology_vectors.to(x.device)

        out = self.modular_attention(x, mask=mask, path_topology_vectors=path_topology_vectors)
        integrity = self.modular_attention.validate_structural_integrity()
        return out, integrity

    def ingest_universal_artifact(
        self,
        filepath: Any,
        **kwargs
    ) -> torch.Tensor:
        """
        Ingests arbitrary multi-modal artifacts (code, documents, audio, video, 3D)
        via UniversalTopologyConverter into fossilized knowledge dyads.
        """
        from pathlib import Path
        if not hasattr(self, 'universal_converter') or self.universal_converter is None:
            from src.data.universal_topology_converter import UniversalTopologyConverter
            self.universal_converter = UniversalTopologyConverter(target_dim=self.dim)
            
        data = self.universal_converter.process_artifact(filepath)
        spec = data.get("spectral_tensor", None)
        desc = data.get("linguistic_description", f"Artifact {filepath}")
        meta = {
            "source": "universal_artifact",
            "filepath": str(filepath),
            "crt_pressures": data.get("crt_pressures", {}),
            "defect_anomalies": data.get("defect_anomalies", [])
        }
        return self.ingest_knowledge_dyad(
            signal_tensor=spec,
            text_raw=desc,
            modality="UniversalArtifact",
            metadata=meta,
            **kwargs
        )

    def ingest_local_dataset(
        self,
        datasets_root: Optional[str] = None,
        dataset_name: str = 'mnist',
        limit: int = 100,
        **kwargs
    ) -> List[torch.Tensor]:
        """
        Drip-feeds samples from local datasets (MNIST, CIFAR) into knowledge dyads.
        """
        from src.data.local_dataset_ingestor import LocalDatasetIngestor
        root = datasets_root or getattr(getattr(self, 'local_dataset_ingestor', None), 'root', 'data/local_datasets')
        dev = next(self.parameters()).device if list(self.parameters()) else torch.device('cpu')
        ingestor = LocalDatasetIngestor(datasets_root=str(root), device=str(dev))
        
        results = []
        gen = ingestor.cifar10_generator(limit=limit) if dataset_name.lower() in ['cifar', 'cifar10', 'cifar-10'] else ingestor.mnist_generator(limit=limit)
        for conv in gen:
            label_text = conv.turns[0].text if conv.turns else f"{dataset_name} sample"
            img_emb = conv.turns[1].embedding if len(conv.turns) > 1 else None
            meta = conv.context or {}
            meta['dataset'] = dataset_name
            t = self.ingest_knowledge_dyad(
                text_raw=label_text,
                image_emb=img_emb,
                modality=f"LocalDataset_{dataset_name}",
                metadata=meta,
                **kwargs
            )
            results.append(t)
        return results

    def ingest_google_cloud(
        self,
        project_id: str,
        query: str,
        client_manager: Optional[Any] = None,
        **kwargs
    ) -> List[torch.Tensor]:
        """Queries BigQuery through GoogleCloudIngestor and ingests resulting conversations."""
        from src.data.google_cloud_ingestor import GoogleCloudIngestor
        from src.data.google_client_manager import GoogleClientManager
        mgr = client_manager or GoogleClientManager()
        ingestor = GoogleCloudIngestor(mgr)
        convs = ingestor.query_bigquery(project_id=project_id, query=query)
        tensors = []
        for conv in convs:
            if isinstance(conv, dict):
                u_txt = str(conv.get('user_text', conv.get('prompt', conv.get('input', ''))))
                a_txt = str(conv.get('assistant_text', conv.get('response', conv.get('output', ''))))
                cid = conv.get('conversation_id', conv.get('id', None))
                t = self.ingest_conversational_dyad(user_text=u_txt, assistant_text=a_txt, conversation_id=cid, **kwargs)
            else:
                t = self.ingest_knowledge_dyad(text_raw=str(conv), modality="BigQuery", **kwargs)
            tensors.append(t)
        return tensors

    def ingest_google_drive(
        self,
        folder_id: str = 'root',
        client_manager: Optional[Any] = None,
        **kwargs
    ) -> List[Dict[str, Any]]:
        """Lists and discovers nutrients in Google Drive folders via GoogleDriveIngestor."""
        from src.data.google_drive_ingestor import GoogleDriveIngestor
        from src.data.google_client_manager import GoogleClientManager
        mgr = client_manager or GoogleClientManager()
        ingestor = GoogleDriveIngestor(mgr)
        return ingestor.list_folder_contents(folder_id=folder_id)

    def audit_codec_and_compression_bridge(
        self,
        state: torch.Tensor,
        text: str = "gyroidic_state",
    ) -> Dict[str, Any]:
        """
        Unified non-Voxelboxter Codec, Conformal Log-Polar, StructuralEntanglementNet,
        ConjugateColorTransport, CodecCRTBridge, and Predictive Arithmetic Coding audit.
        """
        s_flat = state.detach().float().flatten()
        dev = s_flat.device
        report: Dict[str, Any] = {}

        # 1. Conformal Log-Polar (Escher Foveal Scale/Rotation Invariance)
        if getattr(self, 'conformal_projector', None) is not None:
            side = max(4, int(math.isqrt(max(16, s_flat.numel()))))
            padded = F.pad(s_flat, (0, max(0, side * side - s_flat.numel())))[:side * side]
            grid = padded.view(1, side, side)
            conformal_out = self.conformal_projector(grid)
            report['conformal_log_polar_shape'] = list(conformal_out.shape)
            report['conformal_log_polar_norm'] = float(conformal_out.norm().item())

        # 2. GyroidicCodec + CodecCRTBridge + Predictive Arithmetic Compression
        if getattr(self, 'gyroidic_codec', None) is not None:
            codec_res = self.gyroidic_codec.encode(text, image=s_flat, use_mandelbulb_prefold=False)
            report['entanglement_ratio'] = float(codec_res.diagnostics.get('entanglement_ratio', 0.0))
            report['commutativity_gap'] = float(codec_res.commutativity_gap)
            if getattr(self, 'codec_crt_bridge', None) is not None:
                crt_recon = self.codec_crt_bridge.reconstruct(codec_res.text_residues)
                report['codec_crt_bridge_active'] = True
                report['codec_crt_bridge_norm'] = float(crt_recon.norm().item())
            if hasattr(self.gyroidic_codec, 'compress_residue_stream'):
                report['predictive_compression'] = self.gyroidic_codec.compress_residue_stream(
                    codec_res, use_predictive_arithmetic=True
                )

        # 3. StructuralEntanglementNet (image_extension -> src/codec)
        if getattr(self, 'structural_entanglement_net', None) is not None:
            img3 = F.pad(s_flat, (0, max(0, 3 * 16 * 16 - s_flat.numel())))[:3 * 16 * 16].view(1, 3, 16, 16)
            with torch.no_grad():
                sen_out = self.structural_entanglement_net(img3.to(next(self.structural_entanglement_net.parameters()).device))
            report['structural_entanglement_net_norm'] = float(sen_out.norm().item())

        # 4. ConjugateColorTransport (OKLab Brenier push-forward)
        if getattr(self, 'conjugate_color_transport', None) is not None:
            rgb_pts = torch.sigmoid(F.pad(s_flat, (0, max(0, 24 - s_flat.numel())))[:24]).view(1, 8, 3)
            cct_res = self.conjugate_color_transport.transport_colors(rgb_pts, kappa=0.15)
            transported = cct_res[0] if isinstance(cct_res, tuple) else cct_res
            cct_diag = cct_res[1] if isinstance(cct_res, tuple) and len(cct_res) > 1 else None
            report['conjugate_color_transport_active'] = True
            report['conjugate_color_transport_norm'] = float(transported.norm().item())
            if isinstance(cct_diag, dict):
                report['conjugate_color_vorticity'] = float(cct_diag.get('vorticity', 0.0))

        self.telemetry_state['codec_compression_bridge'] = report
        return report

    def audit_bft_and_non_dual_economy(
        self,
        state: torch.Tensor,
        cycle_coords: Optional[List[List[float]]] = None,
        num_peers: int = 4,
        max_byzantine_faults: int = 1,
    ) -> Dict[str, Any]:
        """
        Unified Non-Zero-Sum Economics, BFT Quorum (n >= 3f + 1), Non-Euler Shamir,
        Bezout Supremacy (rejecting Fermat's Little Theorem), and Tutte Matching audit.
        """
        from src.core.non_dual_coin import transact, EconomicAbortException

        s_flat = state.detach().float().flatten()
        report: Dict[str, Any] = {}

        # 1. Byzantine Fault Tolerance Quorum Gate (n >= 3f + 1) + BonfireNomadicRing L'Hopital Consensus
        bft_quorum_satisfied = int(num_peers) >= (3 * int(max_byzantine_faults) + 1)
        report['bft_quorum_satisfied'] = bool(bft_quorum_satisfied)
        report['bft_min_honest_threshold'] = 2 * int(max_byzantine_faults) + 1

        if getattr(self, 'bonfire_ring', None) is not None:
            report['bonfire_k_bar'] = float(self.bonfire_ring.compute_egalitarian_consensus())
            if cycle_coords is not None and len(cycle_coords) >= 3 and hasattr(self.bonfire_ring, 'non_euler_shamir'):
                shares = self.bonfire_ring.non_euler_shamir.split_closed_topology_sequence(
                    cycle_coords=cycle_coords,
                    threshold=max(2, min(len(cycle_coords), 2)),
                    num_shares=max(3, int(num_peers)),
                )
                recon = self.bonfire_ring.non_euler_shamir.reconstruct_closed_topology_sequence(shares[:2])
                report['non_euler_shamir_closed'] = bool(recon.get('closure', {}).get('is_closed', False))

        # 2. Non-Dual Coin: CerumenPotWallet slogdet volume + Chern-Simons Mohr-Coulomb abort + TripsodicLedger
        vol1 = float(self.sys1_wallet.get_volume())
        vol2 = float(self.sys2_wallet.get_volume())
        economic_abort = False
        try:
            _ = transact(self.sys1_wallet, self.sys2_wallet, self.chern_simons_validator)
            self.tripsodic_ledger.rhythm_tick()
        except EconomicAbortException:
            economic_abort = True
        report['sys1_wallet_slogdet_volume'] = vol1
        report['sys2_wallet_slogdet_volume'] = vol2
        report['mohr_coulomb_economic_abort'] = economic_abort
        report['tripsodic_global_volume'] = float(self.tripsodic_ledger.global_volume)

        # 3. Carnot-Mobius Thermodynamic Ledger (defeats wash-trading shell games)
        if getattr(self, 'carnot_ledger', None) is not None:
            try:
                carnot_in = F.pad(s_flat, (0, max(0, self.dim - s_flat.numel())))[:self.dim].unsqueeze(0)
                carnot_res = self.carnot_ledger(
                    torch.tensor([0.5], device=carnot_in.device),
                    torch.tensor([0.2], device=carnot_in.device),
                    carnot_in,
                    depth_N=1,
                )
                if isinstance(carnot_res, dict):
                    report['carnot_mobius_active'] = True
                    report['carnot_waste_heat'] = float(carnot_res.get('p_waste', 0.0)) if not isinstance(carnot_res.get('p_waste', 0.0), torch.Tensor) else float(carnot_res['p_waste'].mean().item())
            except Exception as carnot_err:
                report['carnot_mobius_active'] = False
                report['carnot_mobius_error'] = str(carnot_err)

        # 4. Bezout Supremacy over Fermat's Little Theorem + Tutte Matching (Dead Logic Rejection)
        if getattr(self, 'enhanced_bezout_crt', None) is not None:
            bez_in = F.pad(s_flat, (0, max(0, self.dim - s_flat.numel())))[:self.dim].unsqueeze(0)
            _, bez_diag = self.enhanced_bezout_crt.refresh_bezout_coefficients(bez_in)
            report['bezout_condition_number'] = float(bez_diag.get('bezout_condition_number', 1.0))

        if getattr(self, 'admr_solver', None) is not None and hasattr(self.admr_solver, 'audit_tutte_matching'):
            report['tutte_matching'] = self.admr_solver.audit_tutte_matching(s_flat)

        # 5. Rogue Predictor Defense (Byzantine / adversarial peer filtering)
        if getattr(self, 'rogue_predictor_defense', None) is not None:
            report['rogue_predictor_defense_active'] = True

        self.telemetry_state['bft_non_dual_economy'] = report
        return report

    def audit_domain_transversality_and_survival(
        self,
        state: torch.Tensor,
        pas_h: float = 0.5,
        artifact_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Cross-domain Transversality (NOT direct flat embeddings) & Topological Survival Expansion.
        Couples:
          1. AlexanderWildEmbeddingOperator (RP^4 shear transversality T_x(M_1) + T_x(M_2) = T_x(RP^4)),
          2. TypedComputeAffordance.gauge_transform (ALGORITHMIC -> TOPOLOGICAL domain isolation),
          3. UniversalTopologyConverter <-> VideoDyadParser (non-mantissa + Gaussian Mollifier),
          4. Topological Survival Systems (FossilizedSurvivalLattice on pas_h < 0.2 atrophy,
             TopologicalErosionFBM surface weathering, and EnergyBasedSolitonHealer).
        """
        s_flat = state.detach().float().flatten()
        s_in = F.pad(s_flat, (0, max(0, self.dim - s_flat.numel())))[:self.dim].unsqueeze(0)
        report: Dict[str, Any] = {
            "direct_embedding_bypassed": True,
            "transversal_domains_verified": False,
        }

        # 1. Typed Compute Affordance Cross-Domain Gauge Transform (ALGORITHMIC -> TOPOLOGICAL)
        try:
            from src.core.hardware_monitor import get_typed_affordance, ComputeAffordanceType
            algo_aff = get_typed_affordance(ComputeAffordanceType.ALGORITHMIC)
            topo_aff = algo_aff.gauge_transform(ComputeAffordanceType.TOPOLOGICAL, coupling=0.85)
            report["affordance_gauge_transform"] = {
                "origin": algo_aff.affordance_type.value,
                "target": topo_aff.affordance_type.value,
                "gauge": float(topo_aff.gauge),
                "admissible": bool(topo_aff.is_admissible),
            }
        except Exception:
            pass

        # 2. Alexander 1924 Wild Embedding Transversality (Shear Planes in RP^4)
        if getattr(self, "alexander_operator", None) is not None:
            try:
                alex_rep = self.alexander_operator(s_in)
                report["alexander_is_transversal"] = bool(alex_rep.is_transversal)
                report["alexander_singularity_risk"] = float(alex_rep.wild_singularity_risk)
                report["alexander_shear_flux"] = float(alex_rep.shear_flux)
                report["transversal_domains_verified"] = True
            except Exception as e:
                report["alexander_error"] = str(e)

        # 3. UniversalTopologyConverter <-> VideoDyadParser structural proxy bridge
        if artifact_path is not None and getattr(self, "universal_converter", None) is not None:
            try:
                utc_res = self.universal_converter.process_artifact(artifact_path)
                report["utc_format"] = utc_res.get("format")
                report["utc_has_video_dyad_atoms"] = "video_dyad_atoms" in utc_res
                report["utc_ufsc_sieve"] = utc_res.get("ufsc_sieve", {})
            except Exception as e:
                report["utc_error"] = str(e)

        # 4. Topological Survival Systems Expansion
        # 4a. Archaeological FossilizedSurvivalLattice (constitutional fallback ONLY on pas_h < 0.2)
        if pas_h < 0.2 and getattr(self, "survival_lattice", None) is not None:
            try:
                primes = self.survival_lattice.get_primes()
                report["survival_lattice_triggered"] = True
                report["survival_lattice_primes_count"] = int(primes.numel())
            except Exception:
                report["survival_lattice_triggered"] = False
        else:
            report["survival_lattice_triggered"] = False

        # 4b. TopologicalErosionFBM (non-teleological weathering using pas_h atrophy gate)
        if getattr(self, "erosion_filter", None) is not None:
            try:
                eroded = self.erosion_filter(s_in, s_in, intensity=0.05, pas_h=pas_h)
                report["erosion_survival_norm"] = float(eroded.norm().item())
            except Exception:
                pass

        # 4c. EnergyBasedSolitonHealer (soliton fracture survival)
        if getattr(self, "soliton_healer", None) is not None:
            try:
                healed = self.soliton_healer(s_in)
                healed_t = healed[0] if isinstance(healed, tuple) else healed
                report["soliton_healer_active"] = True
                report["soliton_healer_norm"] = float(healed_t.norm().item())
            except Exception:
                report["soliton_healer_active"] = False

        # 4d. Fractal Fundamental-Domain Isolation (LightHorus Coxeter {3,3,7} + CerumenPot + Affordance-Reset Dwell)
        if getattr(self, "fractal_meta_functional", None) is not None and hasattr(
            self.fractal_meta_functional, "isolate_fractal_fundamental_domain"
        ):
            try:
                fi = self.fractal_meta_functional.isolate_fractal_fundamental_domain(s_in)
                report["fractal_isolation"] = {
                    k: v for k, v in fi.items() if k != "isolated_state"
                }
            except Exception as e:
                report["fractal_isolation_error"] = str(e)

        # 5. Quasicrystal E8 -> H4 600-Cell Cut-and-Project, Phason Flips & 14-Mode Lattice Bridge
        try:
            from src.topology.einstein_monotile import get_einstein_tessellation
            tess = get_einstein_tessellation()
            qc_bridge = tess.bridge_quasicrystal_600_cell_and_14mode_lattice(s_in)
            report["quasicrystal_e8_h4_bridge"] = {
                "monotile_14_modes": qc_bridge["monotile_14_modes"],
                "emergent_u1_elastic_twist_A_mu": qc_bridge["emergent_u1_elastic_twist_A_mu"],
                "e8_h4_acceptance_ratio": qc_bridge["e8_h4_acceptance_ratio"],
                "e8_h4_phason_flip_count": qc_bridge["e8_h4_phason_flip_count"],
            }
        except Exception as e:
            report["quasicrystal_error"] = str(e)

        # 6. Dual-Lineage Bouligand Unification (Yves Bouligand Chiral EM + Georges Bouligand Point-Cross)
        try:
            from src.core.birkhoff_projection import BouligandBirkhoffManifold
            b_manifold = BouligandBirkhoffManifold(n=4)
            yves_res = b_manifold.compute_yves_bouligand_chiral_homogenization(s_in)
            georges_res = b_manifold.compute_georges_bouligand_point_cross_and_exponent(s_in)
            report["yves_bouligand_chiral"] = {
                "bloch_projector_homogenized_t_inv": yves_res["bloch_projector_homogenized_t_inv"],
                "bragg_pippard_effective_eps": yves_res["bragg_pippard_effective_eps"],
                "chiral_bandgap_center": yves_res["chiral_bandgap_center"],
                "moire_twisted_magnetic_contrast": yves_res["moire_twisted_magnetic_contrast"],
            }
            report["georges_bouligand_fractal"] = {
                "point_cross_count": georges_res["point_cross_count"],
                "b_subdifferential_operator_norm": georges_res["b_subdifferential_operator_norm"],
                "bouligand_fractal_exponent": georges_res["bouligand_fractal_exponent"],
            }
        except Exception as e:
            report["bouligand_lineage_error"] = str(e)

        # 7. Non-Abelian SU(2) Gauge Optics, DFM Twisted Cocycle & Chiral BF Flux Locking
        if hasattr(self, "larynx") and hasattr(self.larynx, "chern_simons"):
            try:
                gauge_res = self.larynx.chern_simons.compute_su2_anisotropic_gauge_optics_and_dfm(s_in)
                report["non_abelian_gauge_optics"] = gauge_res
            except Exception as e:
                report["non_abelian_gauge_error"] = str(e)

        # 8. Energy-Based Affordance Landscape & Canonical EBM Learning Systems Stack
        try:
            from src.core.hardware_monitor import compute_energy_based_affordance_landscape
            ebm_landscape = compute_energy_based_affordance_landscape(
                energy_monitor=getattr(self, "structural_energy_monitor", None),
                codes_framework=getattr(self, "codes_framework", None),
                valence_functional=getattr(self, "valence", None),
                soliton_healer=getattr(self, "soliton_healer", None),
                moment_transport=getattr(self, "moment_transport", None),
                state=s_in,
            )
            report["ebm_affordance_landscape"] = ebm_landscape
            report["ebm_learning_systems"] = ebm_landscape.get("coupled_ebm_systems", {})
        except Exception as e:
            report["ebm_affordance_error"] = str(e)

        self.telemetry_state["domain_transversality_survival"] = report
        return report

    def get_fractal_meta_state(self) -> torch.Tensor:
        """
        Return the current detached fractal meta-state tensor for downstream
        PyBevy / Voxelboxter terrain deformation and Silicon Sovereignty pipelines.
        """
        live = getattr(self, "current_state", None)
        if isinstance(live, torch.Tensor) and live.numel() > 0:
            return live.detach().clone()
        prev = getattr(self, "meta_state_prev", None)
        if isinstance(prev, torch.Tensor) and prev.numel() > 0:
            return prev.detach().clone()
        return torch.zeros(1, self.dim, device=self.device)



