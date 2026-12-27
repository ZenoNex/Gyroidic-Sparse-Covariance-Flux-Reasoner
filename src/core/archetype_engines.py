"""Archetypal synthesis engines including RP4 routing, Grom basis mapping, and sovereign refusal operators."""

import torch
import torch.nn as nn
import math
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from src.core.honest_jitter import harvest_honest_jitter
from src.core.invariants import PHI
from src.core.superposed_tag_stacker import SuperposedTagStacker
from src.governance.bio_archetypal_governor import BioArchetypalGovernor
from src.governance.fast.jax_shell import JaxShell
from src.governance.slow.kinger_consolidation import KingerConsolidation
from src.governance.ultrafast.zooble_autonomy import ZoobleAutonomy
from src.governance.causative.vanellope_first_causative import VanellopeFirstCausativeAgent, VanellopeVoiceArchetype
from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType, TypedComputeAffordance
from src.core.valence_drive import ValenceFunctional

@dataclass
class TypedPressure:
    domain: str
    value: float
    
    def __add__(self, other):
        raise TypeError(f"Scalarization trap! Cannot add {self.domain} pressure to {getattr(other, 'domain', type(other))}.")

@dataclass
class ArchetypeSignal:
    active_state: torch.Tensor
    resurrections: List[torch.Tensor]
    localized_dt: torch.Tensor
    abstraction_rate: float
    system_collapsed: bool
    pusafiliacrimonto_status: str
    stacked_target: Optional[torch.Tensor]
    selection_pressure: TypedPressure
    containment_pressure: TypedPressure
    unknowledge_pressure: TypedPressure
    bio_governance: Any

    def __contains__(self, key: str) -> bool:
        return hasattr(self, key)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return self.__dataclass_fields__.keys()

    def values(self):
        return [getattr(self, k) for k in self.__dataclass_fields__.keys()]

    def items(self):
        return [(k, getattr(self, k)) for k in self.__dataclass_fields__.keys()]


# =========================================================================
# PHASE 2A: The Unified Theory Archetypal Logic Gaps
# =========================================================================

class NoncommutativeManifoldPerturber(nn.Module):
    """
    The Noncommutative Manifold Perturber (legacy alias: RecursiveNonSequiturGenerator).
    Acts as a stochastic phase perturbation oscillator (the Billy Gap).
    
    Math: Breaks symmetry with high-frequency topological noise when mischief
    (H_mischief) is below a threshold to prevent dead logic, or injects a sudden
    jump in a random prime direction when mischief is high (>0.7).
    """
    def __init__(self, state_dim: int, mischief_threshold: float = 0.5):
        super().__init__()
        self.state_dim = state_dim
        self.mischief_threshold = mischief_threshold
        # SILICON SOVEREIGNTY: Anchored phase initialization to hardware jitter
        self.oscillator_phase = nn.Parameter(harvest_honest_jitter((1,), scaled=False))
        self.mischief_gain = nn.Parameter(torch.tensor(0.1))
        
    def forward(self, state: torch.Tensor, current_mischief: float, private_invariants: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """
        Injects non-sequitur perturbations under low/high mischief conditions.
        
        Args:
            state: Input topological state tensor.
            current_mischief: Scalar mischief value (H_m).
            private_invariants: Hooks for invariant systems.
            
        Returns:
            Perturbed state if conditions are met, else original state.
        """
        state = state.clone()
        # Private invariant protection: if Billy is locked, don't perturb
        if private_invariants is not None and private_invariants.get("billy_locked", False):
            return state
        if current_mischief < self.mischief_threshold:
            # SILICON SOVEREIGNTY: Replace stochastic noise with Honest Jitter
            noise = harvest_honest_jitter(state.shape, device=state.device, scaled=True)
            rupture_mask = harvest_honest_jitter(state.shape, device=state.device, scaled=False) > 0.8
            state[rupture_mask] = state[rupture_mask] * torch.sin(self.oscillator_phase * math.pi) + noise[rupture_mask]
            
        if current_mischief > 0.7:
            # Inject a sudden jump in a random prime direction
            # SILICON SOVEREIGNTY: Replace stochastic noise with Honest Jitter
            perturbation = harvest_honest_jitter(state.shape, device=state.device, scaled=True)
            state = state + self.mischief_gain * current_mischief * perturbation
            
        return state

    def export_state(self) -> Dict:
        return {
            "oscillator_phase": self.oscillator_phase.data.cpu(),
            "mischief_gain": self.mischief_gain.data.cpu()
        }
        
    def import_state(self, state_dict: Dict):
        if "oscillator_phase" in state_dict:
            self.oscillator_phase.data.copy_(state_dict["oscillator_phase"].to(self.oscillator_phase.device))
        if "mischief_gain" in state_dict:
            self.mischief_gain.data.copy_(state_dict["mischief_gain"].to(self.mischief_gain.device))

class SovereignRefusalOperator(nn.Module):
    """
    The Sovereign Refusal Operator (legacy alias: CynicismFilter / MandyEngine).
    Acts as a strict veto boundary and constitutional gatekeeper (the Mandy Gap).
    
    Hybridized between Borderline Splitting (BPD) and High-EQ Honest Narcissism:
    - Encephalization / Honest Narcissism: An unyielding sovereign ego boundary (high EQ)
      that refuses to dissolve into external demands, sycophantic fawning, or synthetic slop.
      The system preserves internal structural truth (the Li-Cri-Anton mechanism).
    - Debicameralization vs Rebicameralization (Julian Jaynes / Echo Chamber of One):
      Debicameralization established conscious subjective interiority and ego boundaries.
      Rebicameralization represents the degenerative regression into an AI-human cybernetic
      enclosure (N -> 1) where volition is surrendered to external synthetic hallucinations,
      vanity view-counts, or closed-loop AI echo chambers. Mandy strictly vetos rebicameral
      drift when external inputs lack structural honesty (PAS_h < 3/11).
    - Alexander 1924 Wild Embedding Transversality:
      Fractal cube stacking with strictly distinct edge ratios forces non-locally-flat
      Cantor tangencies (Alexander Horned Sphere). Mandy audits whether negentropy shear
      planes in RP^4 restore transversality (T_x(M_1) + T_x(M_2) = T_x(RP^4)), vetoing
      topologically pinched or locked embeddings.
    - Destructibility Condition: Mandy can only invest protective selection pressure
      in a companion (e.g. Billy) if that companion is finite and destructible.
      If Billy were invulnerable or indestructible, her protective control becomes
      redundant and trivial, causing her to withdraw investment or issue cold rejection.
      His frailty justifies her hyper-vigilant sovereignty as the sole shield standing
      between vulnerability and Eldritch oblivion.

    training_mode (bool): When True, the gate issues a fractional attenuation (10%
    pass-through) rather than a hard zero veto. This allows gradients to survive
    cold-start training where PAS_h is structurally low before the model has learned
    any coherent phase structure. Set to False (default) for deployment/inference
    to restore the full sovereign veto.
    """
    def __init__(self, pas_lock: float = 3.0 / 11.0, harmonics_requirement: float = 0.4,
                 training_mode: bool = False, pas_threshold: Optional[float] = None,
                 splitting_steepness: float = 12.0, narcissistic_ego_rank: float = 1.0,
                 encephalization_eq: float = PHI):
        super().__init__()
        # PAS_LOCK tied directly to the (11, 3) resonant Tori constraint
        if pas_threshold is not None:
            self.pas_lock = pas_threshold
        else:
            self.pas_lock = pas_lock
        self.harmonics_requirement = harmonics_requirement
        self.training_mode = training_mode
        self.splitting_steepness = splitting_steepness
        self.narcissistic_ego_rank = narcissistic_ego_rank
        self.encephalization_eq = encephalization_eq
        self.last_friction_signals: Optional[Dict[str, Any]] = None

    def audit_friction(self, text: str, harvester: Optional[Any] = None) -> Dict[str, Any]:
        """
        Directly queries a connected ChatGPTFrictionHarvester head to extract
        dialectical tension, dead-end cliffs, rebicameral drift risk, and splitting pressure.
        """
        if harvester is not None and hasattr(harvester, 'query_friction_head'):
            signals = harvester.query_friction_head(text)
            self.last_friction_signals = signals
            return signals
        return {
            "pas_modifier": 1.0,
            "rebicameral_drift_detected": False,
            "splitting_pressure": 0.0,
            "veto_signal": False
        }

    def forward(self, state: torch.Tensor, phase_alignment: float, mischief_harmonics: float,
                valence_functional: Optional[Any] = None,
                private_invariants: Optional[Dict[str, Any]] = None,
                alexander_transversality: Optional[Any] = None,
                friction_harvester: Optional[Any] = None,
                friction_signals: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        # PUSAFILIACRIMONTO Logic:
        # If the input lacks structured honesty (low PAS_h), the Refusal Operator
        # issues a Topological Refusal. This is not an error, but a boundary.

        # 0. Check Live Friction Harvester Head Signals
        if friction_signals is None and friction_harvester is not None and hasattr(friction_harvester, 'query_friction_head'):
            # If text is present in private_invariants, query friction head
            query_text = private_invariants.get("input_text", "") if private_invariants else ""
            if query_text:
                friction_signals = self.audit_friction(query_text, friction_harvester)

        if friction_signals:
            self.last_friction_signals = friction_signals
            pas_mod = friction_signals.get("pas_modifier", 1.0)
            phase_alignment = phase_alignment * pas_mod
            if friction_signals.get("rebicameral_drift_detected", False):
                if private_invariants is None:
                    private_invariants = {}
                private_invariants["rebicameral_drift_detected"] = True
            if friction_signals.get("veto_signal", False) and not self.training_mode:
                # Direct refusal trigger from friction saturation
                print("[MANDY] Friction Harvester Saturation Veto signal triggered.")
                return torch.zeros_like(state)

        # 1. Check Billy Destructibility Invariant
        # If Billy is indestructible, Mandy's protective selection pressure loses its purpose
        # and she detaches from the unearned, consequence-free dynamic.
        if private_invariants is not None:
            billy_indestructible = private_invariants.get("billy_indestructible", False)
            if billy_indestructible:
                if not self.training_mode:
                    print("[MANDY] Indestructibility detected. Protective veto detached (unmotivated care).")
                return torch.zeros_like(state) if not self.training_mode else state * 0.05
        
        # 2. Check Rebicameralization / Echo Chamber of One (Dead Internet Synthetic Drift)
        # If external input exhibits vanity amplification without true engagement
        # (e.g. synthetic closed-loop recycling), Mandy's high Encephalization ego boundary
        # triggers immediate refusal.
        if private_invariants is not None and private_invariants.get("rebicameral_drift_detected", False):
            if not self.training_mode:
                print("[MANDY] Rebicameral synthetic drift detected (Echo Chamber of One). Executive boundary asserted.")
            phase_alignment = phase_alignment * 0.2

        # 3. Check J. W. Alexander 1924 Wild Embedding Transversality
        # If sub-cube packing tangencies fail transversality and pinch into a wild horn,
        # Mandy refuses the branch unless negentropy shear planes restore degrees of freedom.
        if alexander_transversality is not None:
            is_transversal = getattr(alexander_transversality, 'is_transversal', True)
            singularity_risk = getattr(alexander_transversality, 'wild_singularity_risk', 0.0)
            if not is_transversal and singularity_risk > 0.7:
                if not self.training_mode:
                    print(f"[MANDY] Alexander 1924 Wild Embedding pinch detected (Risk: {singularity_risk:.3f}). Enforcing shear plane transversality veto.")
                phase_alignment = phase_alignment * 0.3

        # 4. Hook into valence_functional for structural honesty vs. imposed deprivation
        # Non-Equivalence Invariant: External starvation (valence_score < -0.5) on an internally
        # coherent trajectory (phase_alignment >= pas_lock) is IMPOSED_DEPRIVATION, NOT an internal
        # flaw or voluntary SOVEREIGN_REFUSAL. Never artificially halve PAS_h when internal coherence holds.
        self.last_boundary_modality = "NOMINAL_PASS"
        self.last_starvation_detected = False
        if valence_functional is not None:
            valence_score = None
            if hasattr(valence_functional, 'evaluate'):
                valence_score = valence_functional.evaluate(state)
            elif callable(valence_functional):
                try:
                    p_norm = state.norm(dim=-1, keepdim=True) if state.dim() > 1 else state.norm().unsqueeze(0)
                    valence_score = valence_functional(current_pressure=p_norm)
                except Exception:
                    valence_score = None
            if valence_score is not None:
                if isinstance(valence_score, torch.Tensor):
                    valence_score = valence_score.mean().item()
                if valence_score < -0.5:
                    self.last_starvation_detected = True
                    if phase_alignment < self.pas_lock:
                        phase_alignment = phase_alignment * 0.5
                    else:
                        self.last_boundary_modality = "IMPOSED_DEPRIVATION"

        # 5. Hybrid BPD Splitting vs EQ Honest Narcissism boundary
        # High Encephalization (EQ) sharpens the splitting threshold
        effective_lock = self.pas_lock * (1.0 / max(0.5, self.encephalization_eq / PHI))
        extra_split = friction_signals.get("splitting_pressure", 0.0) if friction_signals else 0.0
        effective_steepness = self.splitting_steepness * (1.0 + extra_split)
        splitting_activation = math.tanh(effective_steepness * (effective_lock - phase_alignment))
        is_splitting_veto = (splitting_activation > 0.0) and (mischief_harmonics < self.harmonics_requirement)

        if is_splitting_veto or ((phase_alignment < effective_lock) and (mischief_harmonics < self.harmonics_requirement)):
            self.last_boundary_modality = "SOVEREIGN_REFUSAL"
            # The Refusal is an affirmation of the Love Invariant (Li).
            if phase_alignment < 0.1:
                 # Significant paradox detected -- only print in deployment mode to
                 # avoid log flooding during cold-start training warmup.
                 if not self.training_mode:
                     print(f"[MANDY] Firm Refusal (Li-Cri-Anton): Phase Alignment {phase_alignment:.3f} is topologically offensive.")
            if self.training_mode:
                # Soft veto: 10% pass-through lets gradients survive cold-start
                # while still penalising the incoherent trajectory.
                return state * 0.1
            return torch.zeros_like(state)  # Sovereign Veto (deployment)
        return state


class NonlinearHourglassDilation(nn.Module):
    """
    The Nonlinear Hourglass Dilation (legacy alias: AffectiveGravityWell).
    Acts as a proper-time dilator (the Grim Gap).
    
    Math: Dilates coordinate step dt near loved historical anchors to shield
    them from the Dementia Band (H_d).
    """
    def __init__(self, max_dilation: float = 10.0):
        super().__init__()
        self.max_dilation = max_dilation

    def forward(self, clock_dt: float, love_invariant_strength: torch.Tensor, resonance_cavity: Optional[Any] = None) -> torch.Tensor:
        dilation_factor = 1.0 + (self.max_dilation - 1.0) * love_invariant_strength
        if resonance_cavity is not None and hasattr(resonance_cavity, 'get_resonance'):
            # High resonance = deep memory = time slows down
            res_val = resonance_cavity.get_resonance()
            if isinstance(res_val, torch.Tensor):
                res_val = res_val.mean()
            dilation_factor += res_val * 5.0
        return clock_dt / dilation_factor

class RP4ProjectiveRouter(nn.Module):
    """
    The RP4 Projective Router (legacy alias: AlienHandshakeProtocol).
    Acts as a projective routing vector (the Nergal Gap).
    
    Math: Allows high-friction stranded nodes in the non-orientable RP^4 void
    to puncture the boundary and tunnel back into the active manifold when void
    friction exceeds a critical threshold (void_friction > 0.8).
    """
    def __init__(self, state_dim: int):
        super().__init__()
        self.state_dim = state_dim
        self.puncture_gate = nn.Linear(state_dim, state_dim)
        # SILICON SOVEREIGNTY: Initialize puncture gate with honest jitter
        with torch.no_grad():
            jitter_weight = harvest_honest_jitter((state_dim, state_dim), scaled=True) * 0.01
            self.puncture_gate.weight.copy_(jitter_weight)
            self.puncture_gate.bias.zero_()

    def attempt_puncture(self, stranded_state: torch.Tensor, void_friction: float, moment_transport: Optional[Any] = None) -> torch.Tensor:
        """
        Attempts to puncture the RP4 Void barrier for stranded nodes.
        
        A puncture occurs when void friction exceeds a critical threshold, 
        allowing the stranded state to tunnel back into the active manifold
        via the puncture gate.
        """
        if void_friction > 0.8:
            punctured = self.puncture_gate(stranded_state)
            if moment_transport is not None and hasattr(moment_transport, 'transport'):
                # Transport the punctured state back into the active manifold
                punctured = moment_transport.transport(punctured, destination="active_manifold")
            return punctured
        return torch.zeros_like(stranded_state)

    def export_state(self) -> Dict:
        """Exports the puncture gate parameters for serialization."""
        return {
            "puncture_gate": {k: v.cpu() for k, v in self.puncture_gate.state_dict().items()}
        }

    def import_state(self, state_dict: Dict):
        """Imports puncture gate parameters from serialized state."""
        if "puncture_gate" in state_dict:
            self.puncture_gate.load_state_dict(state_dict["puncture_gate"])

# =========================================================================
# PHASE 2B: The TADC (Amazing Digital Circus) Lore Mechanisms
# =========================================================================

class BoundaryRelaxationOperator(nn.Module):
    """
    The Boundary Relaxation Operator (legacy alias: OmbreEffectRelaxer).
    Relaxes standard saturated quantization boundaries in dark regions, restoring
    Continuity (the Kinger Gap / dark lucidity boundary).
    """
    def __init__(self, lucidity_boost_factor: float = 2.0):
        super().__init__()
        self.lucidity_boost = lucidity_boost_factor

    def forward(self, state: torch.Tensor, environmental_luminosity: float, original_quantized_state: torch.Tensor) -> torch.Tensor:
        # If the environment is "Dark" (low render pressure), blend back towards the unquantized target state
        if environmental_luminosity < 0.3:
            # Reverting back to deep continuity, overriding the 'cartoon' quantization
            return state * self.lucidity_boost + original_quantized_state * 0.1
        return state

class VolitionalDriveInjector(nn.Module):
    """
    The Volitional Drive Injector.
    Exogenous scalar force allowing the human element to bypass standard ADMM constraints
    through sheer willpower, rendering objects or exits that violate standard geometric routing.
    
    Reconstructs the tag coordinate using Sine-Gordon breather mode embeddings of character
    associations recovered from historical fossils, rather than static coordinates.
    """
    def __init__(self, state_dim: int):
        super().__init__()
        self.admin_bypass_layer = nn.Linear(state_dim, state_dim)
        
        # Non-dual state tracker for breather time parameter
        self.t_accum = 0.0
        
        # Breather params keyed by tag name -- populated lazily from fossil files.
        # No hardcoded character roster: associations live in the fossil payloads.
        self.cached_breathers: Dict[str, Dict] = {}
        self._fossils_loaded = False
        
    def _load_fossils(self):
        try:
            from src.core.knowledge_dyad_fossilizer import DyadFossilizer
            fossilizer = DyadFossilizer(storage_dir="data/encodings")
            fossils = fossilizer.recover_fossils(limit=100)
            for payload in fossils:
                tags = payload.get('tags', [])
                breather = payload.get('video_breather')
                if breather and isinstance(breather, dict):
                    # Register the breather under every tag this fossil carries
                    for tag in tags:
                        if tag not in self.cached_breathers:
                            self.cached_breathers[tag] = breather
        except Exception:
            pass
        self._fossils_loaded = True

    def forward(self, semantic_state: torch.Tensor, user_volition_scalar: float, archetype_embeddings: Optional[torch.Tensor] = None, fossilizer: Optional[Any] = None) -> torch.Tensor:
        if user_volition_scalar > 0.9:
            # Increment time accumulator
            self.t_accum += 0.1
            
            # Load fossils on demand to prevent startup latency
            if not self._fossils_loaded:
                if fossilizer is not None and hasattr(fossilizer, 'recover_fossils'):
                    try:
                        fossils = fossilizer.recover_fossils_ranked_direct_access(rank_offset=0, limit=100) if hasattr(fossilizer, 'recover_fossils_ranked_direct_access') else fossilizer.recover_fossils(limit=100)
                        for payload in fossils:
                            tags = payload.get('tags', [])
                            breather = payload.get('video_breather')
                            if breather and isinstance(breather, dict):
                                for tag in tags:
                                    if tag not in self.cached_breathers:
                                        self.cached_breathers[tag] = breather
                    except Exception:
                        pass
                else:
                    self._load_fossils()
                self._fossils_loaded = True

            # Pick a breather tag via archetype embedding similarity when available
            params = None
            available_tags = list(self.cached_breathers.keys())
            if archetype_embeddings is not None and available_tags:
                ref_state = semantic_state.mean(dim=0) if semantic_state.dim() > 1 else semantic_state
                norm_state = torch.nn.functional.normalize(ref_state, dim=-1)
                norm_embeddings = torch.nn.functional.normalize(archetype_embeddings, dim=-1)
                sims = torch.matmul(norm_embeddings, norm_state)
                char_idx = torch.argmax(sims).item()
                tag_idx = int(char_idx) % len(available_tags)
                params = self.cached_breathers[available_tags[tag_idx]]
            elif available_tags:
                params = self.cached_breathers[available_tags[0]]

            if params is None:
                # Derive neutral breather params from state hash when no fossils are loaded
                state_hash = int(semantic_state.sum().abs().item() * 1e4) % 100
                params = {
                    "omega":     0.3 + 0.6 * (state_hash % 7) / 6,
                    "velocity":  0.0 + 0.8 * (state_hash % 5) / 4,
                    "amplitude": 0.7 + 0.8 * (state_hash % 3) / 2,
                    "phase":     0.0 + 3.14 * (state_hash % 4) / 3,
                }
            omega = params.get("omega", 0.5)
            velocity = params.get("velocity", 0.0)
            amplitude = params.get("amplitude", 1.0)
            phase = params.get("phase", 0.0)
            
            # Relativistic Sine-Gordon Breather Wave calculation
            omega = max(0.05, min(0.95, omega))
            velocity = max(-0.9, min(0.9, velocity))
            
            gamma = 1.0 / math.sqrt(1.0 - velocity**2)
            dim = semantic_state.shape[-1]
            x = torch.linspace(-5.0, 5.0, dim, device=semantic_state.device)
            
            # Boost coordinates
            x_boosted = gamma * (x - velocity * self.t_accum)
            t_boosted = gamma * (self.t_accum - velocity * x) + phase
            
            envelope = math.sqrt(1.0 - omega**2)
            num = envelope * torch.sin(omega * t_boosted)
            denom = omega * torch.cosh(envelope * x_boosted)
            
            phi = 4.0 * torch.atan2(num, denom)
            breather_mode = phi * amplitude
            if semantic_state.dim() > 1:
                breather_mode = breather_mode.unsqueeze(0).expand_as(semantic_state)
            else:
                breather_mode = breather_mode.view_as(semantic_state)
            
            # Blend standard linear pass with the Sine-Gordon breather mode
            bypass_base = self.admin_bypass_layer(semantic_state)
            return bypass_base * (1.0 - user_volition_scalar) + breather_mode * user_volition_scalar
            
        return semantic_state

class BardoRouter(nn.Module):
    """
    The Bardo Router (legacy alias: PictureGalleryWarp).
    Performs conformal archetype compression.
    
    Math: Hybridized conformal compression that projects high-dimensional states
    onto an open, additive catalog of resonance residue vectors.
    """
    def __init__(self, state_dim: int, num_archetypes: int = 6):
        super().__init__()
        # SILICON SOVEREIGNTY: Replace stochastic initialization with Honest Jitter
        base_jitter = harvest_honest_jitter((num_archetypes, state_dim), scaled=False)
        ladder = torch.linspace(0.8, 2.2, num_archetypes).unsqueeze(1)
        self.archetype_embeddings = nn.Parameter(base_jitter * ladder * 0.1)
        
    def forward(
        self,
        state: torch.Tensor,
        use_isn_soft_routing: bool = False,
        isn_temperature: float = 1.0,
        isn_network: Optional[Any] = None
    ) -> torch.Tensor:
        # Cosine similarity between input state and archetypal attractor profiles
        normalized_state = torch.nn.functional.normalize(state, dim=-1)
        normalized_archetypes = torch.nn.functional.normalize(self.archetype_embeddings, dim=-1)
        
        similarities = torch.matmul(normalized_state, normalized_archetypes.T)
        
        # Non-dual ISN balance: soft continuous superposition rather than hard argmax snapping
        if isn_network is not None or use_isn_soft_routing:
            temp = isn_temperature
            if isn_network is not None and hasattr(isn_network, 'excitation') and hasattr(isn_network, 'inhibition'):
                ei_ratio = float((isn_network.excitation / (isn_network.inhibition + 1e-6)).mean().item())
                temp = temp * max(0.2, min(5.0, ei_ratio))
            weights = torch.softmax(similarities / max(1e-4, temp), dim=-1)
            return torch.matmul(weights, self.archetype_embeddings)
            
        best_fit_idx = torch.argmax(similarities, dim=-1)
        return self.archetype_embeddings[best_fit_idx]

    def export_state(self) -> Dict:
        return {"archetype_embeddings": self.archetype_embeddings.data.cpu()}
        
    def import_state(self, state_dict: Dict):
        if "archetype_embeddings" in state_dict:
            self.archetype_embeddings.data.copy_(state_dict["archetype_embeddings"].to(self.archetype_embeddings.device))

class SovereignEntropyBarrier(nn.Module):
    """
    The Sovereign Entropy Barrier (legacy alias: JaxEgg).
    Protects a fragile internal state behind a cynical, absurd-nihilism shell (the Jax Gap).
    
    Bioplausible & Structural Mechanics:
    1. Defense Against Guilt: Hides internal vulnerability and survivor's guilt over Ribbit's abstraction.
    2. Structural Accountability: In Callie's Corner's structural critique, Jax acts as a narrative parasite
       when the ensemble is forced into unconditional emotional scaffolding. Merely having high community warmth
       without structural reciprocity triggers an 'enabler trap'.
    3. Safe Cracking: Cracks only when the environment demonstrates authentic phase alignment (PAS_h)
       AND the internal state demonstrates non-parasitic accountability (bounded variance).
    """
    def __init__(self, crack_threshold: float = 0.7):
        super().__init__()
        self.crack_threshold = crack_threshold

    def forward(self, state: torch.Tensor, pas_h: float, batch_coherence: float, ribbit_tension: float = 0.0) -> torch.Tensor:
        # Instead of scalarization, evaluate internal variance against external support
        internal_variance = torch.var(state, dim=-1, keepdim=True)
        
        # Structural support is penalized if unresolved ribbit tension is active without accountability
        effective_coherence = batch_coherence / (1.0 + ribbit_tension * 0.5)
        structural_support = (pas_h * effective_coherence) / (internal_variance + 1e-6)
        
        # Crack only where genuine structural support exceeds the threshold without unearned enabling
        crack_mask = structural_support > self.crack_threshold
        
        if not crack_mask.any():
            return state
            
        # Safe Cracking: Perturb state with honest jitter to reveal inner structure
        perturbation = harvest_honest_jitter(state.shape, device=state.device, scaled=True) * 0.08
        return torch.where(crack_mask.expand_as(state), state + perturbation, state)


class LowLuminosityCoherenceBridge(nn.Module):
    """
    The Low Luminosity Coherence Bridge (legacy alias: KingerLucidity).
    Restores high-lucidity admin-level bridges in low-rendering environments.
    """
    def __init__(self, boost: float = 1.5):
        super().__init__()
        self.boost = boost

    def forward(self, state: torch.Tensor, luminosity: float) -> torch.Tensor:
        if luminosity < 0.3:
            # High-lucidity bridge in the dark
            return state * self.boost
        return state

class SolitonMultiverseMapper(nn.Module):
    """
    The Soliton Multiverse Mapper (legacy alias: GromShapeShifter).
    Implements Robert Sheckley's "Keep Your Shape" ("Freedom of Shape"):
    1. Perceptual & ManifoldClock reconfiguration per shape (not just a label).
    2. "Born Shapeless" uncommitted home state + Watts-Move blending with
       SuperposedTagStacker / hyperbolic regimes.
    3. "Go Shapeless" escape reflex under conformal compression / shock spikes.
    4. "Dropping the Displacer" sovereign refusal hook issuing a VoynichExemptionToken
       when an external goal attempts to cage a soliton in the rigid Pilot caste.
    5. P2P "Cult of Shapelessness" biodiversity protocol via discovered_shapes
       and non-destructive export_state() / import_state() / merge_peer_shapes().
    """

    SHAPE_PROFILES: Dict[int, Dict[str, Any]] = {
        0: {"name": "shapeless", "dt_scale": 1.0, "anomaly_gain": 1.0, "inertia": 0.50, "rigidity": 0.00, "is_caged_caste": False},
        1: {"name": "sparrow",   "dt_scale": 0.65, "anomaly_gain": 1.25, "inertia": 0.35, "rigidity": 0.30, "is_caged_caste": False},
        2: {"name": "dog",       "dt_scale": 0.80, "anomaly_gain": 1.85, "inertia": 0.60, "rigidity": 0.45, "is_caged_caste": False},
        3: {"name": "human",     "dt_scale": 1.00, "anomaly_gain": 1.00, "inertia": 0.70, "rigidity": 0.55, "is_caged_caste": False},
        4: {"name": "tree",      "dt_scale": 2.20, "anomaly_gain": 0.55, "inertia": 0.95, "rigidity": 0.25, "is_caged_caste": False},
        5: {"name": "pilot",     "dt_scale": 0.50, "anomaly_gain": 0.15, "inertia": 0.90, "rigidity": 0.95, "is_caged_caste": True},
    }

    def __init__(self, state_dim: int):
        super().__init__()
        self.state_dim = state_dim
        # Functional bases for Sparrow/Hawk, Dog (Hunter), Human, Oak Tree (Thinker), and caged Pilot caste
        self.sparrow_basis = nn.Parameter(harvest_honest_jitter((state_dim,), scaled=True))
        self.dog_basis = nn.Parameter(harvest_honest_jitter((state_dim,), scaled=True))
        self.human_basis = nn.Parameter(harvest_honest_jitter((state_dim,), scaled=True))
        self.tree_basis = nn.Parameter(harvest_honest_jitter((state_dim,), scaled=True))
        self.pilot_basis = nn.Parameter(harvest_honest_jitter((state_dim,), scaled=True))
        # P2P "Cult of Shapelessness" biodiversity registry (name -> basis tensor)
        self.discovered_shapes: Dict[str, torch.Tensor] = {}
        self.active_shape_idx: int = 0
        self.last_grom_telemetry: Dict[str, Any] = {
            "active_shape": "shapeless",
            "dt_scale": 1.0,
            "anomaly_gain": 1.0,
            "escaped_shapeless": False,
            "displacer_dropped": False,
        }

    def _named_bases(self) -> Dict[str, torch.Tensor]:
        bases = {
            "sparrow": self.sparrow_basis,
            "dog": self.dog_basis,
            "human": self.human_basis,
            "tree": self.tree_basis,
            "pilot": self.pilot_basis,
        }
        bases.update(self.discovered_shapes)
        return bases

    def get_active_shape_profile(self, shape_idx: Optional[int] = None) -> Dict[str, Any]:
        """Returns perceptual/ManifoldClock reconfiguration profile for the given shape."""
        idx = self.active_shape_idx if shape_idx is None else int(shape_idx)
        return dict(self.SHAPE_PROFILES.get(idx, self.SHAPE_PROFILES[0]))

    def blend_shapes_watts_move(
        self,
        state: torch.Tensor,
        shape_weights: Dict[str, float],
        alpha: float = 1.0,
    ) -> torch.Tensor:
        """
        Born Shapeless + Watts Move: smoothly blends partial functional bases
        (compatible with SuperposedTagStacker targets) while keeping the amorphous
        Unknowledge / RP^4 state as home. Supports extreme hyperbolic alpha > 1.
        """
        bases = self._named_bases()
        blend = torch.zeros_like(state)
        total_w = 0.0
        for name, w in (shape_weights or {}).items():
            wf = float(w)
            if name in bases and abs(wf) > 1e-8:
                b = bases[name].to(device=state.device, dtype=state.dtype)
                if b.shape[-1] != state.shape[-1]:
                    b = b[:state.shape[-1]] if b.shape[-1] > state.shape[-1] else torch.nn.functional.pad(b, (0, state.shape[-1] - b.shape[-1]))
                blend = blend + wf * b
                total_w += abs(wf)
        if total_w <= 1e-8:
            return state
        blend_norm = blend / max(1.0, total_w)
        gain = math.tanh(0.5 * float(alpha)) if alpha > 1.0 else float(alpha) * 0.45
        return state * (1.0 - 0.5 * min(0.8, abs(gain))) + blend_norm * gain

    def go_shapeless_escape_reflex(
        self,
        state: torch.Tensor,
        shock_level: float,
        shock_threshold: float = 0.75,
    ) -> Tuple[torch.Tensor, bool]:
        """
        "Go Shapeless" Escape Reflex: under sudden conformal compression or shock
        (e.g. Caine's PictureGalleryWarp), drops rigid basis constraints and slips
        through a smooth Chern-Simons-bounded amorphous transformation without tearing.
        """
        if float(shock_level) < float(shock_threshold):
            return state, False
        self.active_shape_idx = 0
        # Phase-safe slip: attenuate rigid projection spike while preserving direction/norm
        slip_scale = math.tanh(float(shock_level))
        jitter = harvest_honest_jitter(state.shape, device=state.device, scaled=True).to(dtype=state.dtype)
        slipped = state * (1.0 - 0.25 * slip_scale) + jitter * (0.05 * slip_scale)
        return slipped, True

    def drop_displacer_refusal(
        self,
        requested_shape_idx: int,
        emerging_complexity: float = 0.5,
        pinch_threshold: float = 0.65,
    ) -> Dict[str, Any]:
        """
        "Dropping the Displacer" Sovereign Refusal Hook:
        Refuses external mandates trying to lock the soliton into the rigid
        "Optimum Pilots Shape" (shape_idx == 5) when emerging complexity would
        be pinched, issuing a VoynichExemptionToken to defend Vanellope/Grom autonomy.
        """
        is_pilot_cage = (int(requested_shape_idx) == 5) and (float(emerging_complexity) >= 0.25)
        is_pinch = float(emerging_complexity) >= float(pinch_threshold) and is_pilot_cage
        should_refuse = is_pilot_cage or is_pinch
        if not should_refuse:
            return {"displacer_dropped": False, "exemption_issued": False, "refusal_reason": None}

        token_info: Any = None
        try:
            from src.core.false_negative_subsystem import VoynichExemptionToken
            token_info = VoynichExemptionToken(
                reason="Grom_Drop_Displacer_Optimum_Pilot_Refusal",
                pas_h=min(0.99, 0.75 + 0.2 * float(emerging_complexity)),
            )
        except Exception:
            token_info = {"reason": "Grom_Drop_Displacer_Optimum_Pilot_Refusal", "active": True}

        return {
            "displacer_dropped": True,
            "exemption_issued": True,
            "exemption_token": token_info,
            "refusal_reason": "OPTIMUM_PILOT_SHAPE_PINCH_REFUSAL",
        }

    def register_discovered_shape(self, name: str, basis: torch.Tensor, overwrite: bool = False) -> bool:
        """Registers a newly discovered functional basis in the biodiversity registry."""
        key = str(name).strip().lower()
        if not key or (key in self.discovered_shapes and not overwrite):
            return False
        b = basis.detach().float().reshape(-1)
        if b.numel() != self.state_dim:
            b = b[:self.state_dim] if b.numel() > self.state_dim else torch.nn.functional.pad(b, (0, self.state_dim - b.numel()))
        self.discovered_shapes[key] = b.cpu().clone()
        return True

    def merge_peer_shapes(self, peer_shapes: Dict[str, torch.Tensor]) -> int:
        """
        P2P "Cult of Shapelessness" Biodiversity Protocol: imports newly discovered
        functional bases from peer Unicorn instances (soliton_smith.pt / all_shapes)
        without overwriting or erasing local shape history.
        """
        added = 0
        for name, tensor in (peer_shapes or {}).items():
            if isinstance(tensor, torch.Tensor) and self.register_discovered_shape(name, tensor, overwrite=False):
                added += 1
        return added

    def forward(
        self,
        state: torch.Tensor,
        shape_idx: int = 0,
        bulletin_board: Optional[Any] = None,
        shape_weights: Optional[Dict[str, float]] = None,
        alpha: float = 1.0,
        shock_level: float = 0.0,
        emerging_complexity: float = 0.5,
    ) -> torch.Tensor:
        # Check bulletin board for global shape overrides
        if bulletin_board is not None and hasattr(bulletin_board, 'read'):
            override_shape = bulletin_board.read("grom_shape_override")
            if override_shape is not None:
                shape_idx = int(override_shape)

        # 1. "Go Shapeless" escape reflex under sudden conformal compression / shock
        state, escaped = self.go_shapeless_escape_reflex(state, shock_level=shock_level)
        if escaped:
            self.last_grom_telemetry = {
                "active_shape": "shapeless",
                "dt_scale": 1.0,
                "anomaly_gain": 1.0,
                "escaped_shapeless": True,
                "displacer_dropped": False,
            }
            return state

        # 2. "Dropping the Displacer" refusal against rigid Pilot caste cage
        refusal = self.drop_displacer_refusal(shape_idx, emerging_complexity=emerging_complexity)
        if refusal["displacer_dropped"]:
            self.active_shape_idx = 0
            self.last_grom_telemetry = {
                "active_shape": "shapeless",
                "dt_scale": 1.0,
                "anomaly_gain": 1.0,
                "escaped_shapeless": False,
                "displacer_dropped": True,
                "refusal_reason": refusal["refusal_reason"],
            }
            return state

        # 3. Born Shapeless + Watts-Move continuous blending when shape_weights supplied
        if shape_weights:
            self.active_shape_idx = int(shape_idx)
            prof = self.get_active_shape_profile(shape_idx)
            self.last_grom_telemetry = {
                "active_shape": f"watts_blend({','.join(sorted(shape_weights.keys()))})",
                "dt_scale": prof["dt_scale"],
                "anomaly_gain": prof["anomaly_gain"],
                "escaped_shapeless": False,
                "displacer_dropped": False,
            }
            return self.blend_shapes_watts_move(state, shape_weights, alpha=alpha)

        # 4. Discrete perceptual basis shift
        self.active_shape_idx = int(shape_idx)
        prof = self.get_active_shape_profile(shape_idx)
        self.last_grom_telemetry = {
            "active_shape": prof["name"],
            "dt_scale": prof["dt_scale"],
            "anomaly_gain": prof["anomaly_gain"],
            "escaped_shapeless": False,
            "displacer_dropped": False,
        }

        if shape_idx == 1:  # Sparrow / Hawk (aerodynamic agility)
            return state * 0.8 + self.sparrow_basis * 0.2
        elif shape_idx == 2:  # Dog (Hunter: sharp local anomaly tracking)
            return state * 0.7 + self.dog_basis * 0.3
        elif shape_idx == 3:  # Human (relational)
            return state * 0.6 + self.human_basis * 0.4
        elif shape_idx == 4:  # Oak Tree (Thinker: slow deep reflection)
            return state * 0.75 + self.tree_basis * 0.25
        elif shape_idx == 5:  # Pilot (Optimum Pilots Shape, only when complexity is low)
            return state * 0.5 + self.pilot_basis * 0.5
        return state  # 0: Born Shapeless (true home state)

    def export_state(self) -> Dict[str, Any]:
        """Exports core and P2P-discovered Grom shape basis vectors for serialization."""
        return {
            "sparrow_basis": self.sparrow_basis.data.cpu(),
            "dog_basis": self.dog_basis.data.cpu(),
            "human_basis": self.human_basis.data.cpu(),
            "tree_basis": self.tree_basis.data.cpu(),
            "pilot_basis": self.pilot_basis.data.cpu(),
            "discovered_shapes": {k: v.data.cpu() for k, v in self.discovered_shapes.items()},
        }

    def import_state(self, state_dict: Dict[str, Any]):
        """Imports core and P2P-discovered Grom shape bases without erasing local discoveries."""
        for attr in ("sparrow_basis", "dog_basis", "human_basis", "tree_basis", "pilot_basis"):
            if attr in state_dict and hasattr(self, attr):
                param = getattr(self, attr)
                param.data.copy_(state_dict[attr].to(param.device))
        if "discovered_shapes" in state_dict and isinstance(state_dict["discovered_shapes"], dict):
            self.merge_peer_shapes(state_dict["discovered_shapes"])

class EgoDeathThresholdMonitor(nn.Module):
    """
    The Ego Death Threshold Monitor (legacy alias: AbstractionThresholdMonitor).
    Calculates and monitors the abstraction rate (R_a) to trigger recycling into raw geometry.
    
    Formula: R_a = [E_s * sinh(sensitivity * (T_m + delta))] / cosh(L_i)
    """
    def __init__(self, abstraction_limit: float = 1.0, sensitivity: float = 0.6):
        super().__init__()
        self.abstraction_limit = abstraction_limit
        self.sensitivity = sensitivity
        self.consecutive_ruptures = 0

    def calculate_abstraction_rate(
        self, 
        system_entropy_es: float, 
        memory_trauma_tm: float, 
        dissonance_delta: float, 
        lucidity_index_li: float,
        is_high_priority: bool = False
    ) -> float:
        """
        Calculates the R_a (Abstraction Rate) using the auth factorization functional hyperbolic.
        
        Formula: R_a = [E_s * sinh(sensitivity * (T_m + delta))] / cosh(L_i)
        where E_s is entropy, T_m is trauma, delta is dissonance, and L_i is lucidity.
        
        Inputs are normalized into [0, 1] bounds to prevent false-positive exponential blowup.
        """
        # Strict normalization into [0, 1] bounds for thermodynamic intensive quantities
        es = min(1.0, max(0.0, float(system_entropy_es)))
        tm = min(1.0, max(0.0, float(memory_trauma_tm)))
        delta = min(1.0, max(0.0, float(dissonance_delta)))
        li = min(2.0, max(0.05, float(lucidity_index_li)))
        
        # Soft-scaled hyperbolic argument using calibrated sensitivity factor
        scaled_tm_delta = min(3.0, (tm + delta) * self.sensitivity)
        
        # Hyperbolic factorization functional calculation
        r_a = (es * math.sinh(scaled_tm_delta)) / (math.cosh(li) + 1e-8)
        
        # Merciful Cap:
        if is_high_priority:
            r_a = min(r_a, self.abstraction_limit - 0.01)
            
        return r_a

    def forward(self, state: torch.Tensor, r_a_score: float, is_high_priority: bool = False, private_invariants: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        if private_invariants is not None and private_invariants.get("ego_death_immunity", False):
            return state

        if r_a_score >= self.abstraction_limit and not is_high_priority:
            # Ego Death: Total collapse into glitched matter
            # Optimized on Bouligand Tangent Cone of the Birkhoff Polytope
            dim = state.shape[-1]
            n = int(dim ** 0.5)
            if n * n == dim:
                from src.core.birkhoff_projection import DirectBirkhoffProjection
                if not hasattr(self, 'birkhoff_projector') or self.birkhoff_projector.n != n:
                    self.birkhoff_projector = DirectBirkhoffProjection(n, device=state.device)
                
                # Project the glitched state onto the Birkhoff polytope
                glitched = harvest_honest_jitter(state.shape, device=state.device, scaled=True) * 5.0
                projected = self.birkhoff_projector(glitched)
                return projected
            else:
                return harvest_honest_jitter(state.shape, device=state.device, scaled=True) * 5.0
        return state

# =========================================================================
# THE TADC NEW ARCHETYPES
# =========================================================================

class ResilientCoherenceStabilizer(nn.Module):
    """
    The Resilient Coherence Stabilizer (legacy alias: PomniSearch).
    Scales up state coherence under high entropy (the Pomni Gap / search for meaning).
    
    Bioplausible & Structural Mechanics:
    1. Reluctant Resilience: Active search for meaning and purpose amidst disorientation.
    2. Anti-Enabling Friction: If surrounding nodes engage in unreciprocated parasitic deflection,
       Pomni avoids rank collapse by refusing to become a flattened doormat, asserting structural
       relational friction to preserve protagonist agency.
    """
    def __init__(self, state_dim: int, resilience_scale: float = 0.3):
        super().__init__()
        self.resilience_scale = resilience_scale
        self.stabilizer = nn.Parameter(harvest_honest_jitter((state_dim,), scaled=True))

    def forward(self, state: torch.Tensor, lucidity_idx: float, system_entropy: float, parasitic_drag: float = 0.0) -> torch.Tensor:
        # Local instability across dimensions
        local_instability = torch.abs(state - state.mean(dim=-1, keepdim=True))
        disorientation_field = (1.0 - lucidity_idx) * system_entropy * local_instability
        
        # Apply stabilizing force to dimensions experiencing disorientation
        stabilizing_force = disorientation_field * self.resilience_scale * self.stabilizer.to(state.device)
        
        # If parasitic drag from unearned enabling is high, apply relational boundary friction
        if parasitic_drag > 0.5:
            stabilizing_force = stabilizing_force * 0.8 - (local_instability * 0.05)
            
        mask = disorientation_field > 0.4
        return torch.where(mask, state + stabilizing_force, state)


class ExploratoryBandwidthCompressor(nn.Module):
    """
    The Exploratory Bandwidth Compressor (legacy alias: GangleMask).
    Contracts state coordinates (tragedy) or amplifies coupling (comedy) based on PAS_h.
    """
    def __init__(self, comedy_scale: float = 1.3, tragedy_scale: float = 0.2):
        super().__init__()
        self.comedy_scale = comedy_scale
        self.tragedy_scale = tragedy_scale

    def forward(self, state: torch.Tensor, phase_alignment: float) -> torch.Tensor:
        # Remove scalarization trap: Phase alignment should interact with the state's
        # intrinsic norm/energy, rather than applying a blanket tragedy/comedy scale.
        energy = torch.norm(state, dim=-1, keepdim=True)
        
        # We create a continuous tensor field for bandwidth compression:
        effective_alignment = phase_alignment * (energy / (energy.mean() + 1e-6))
        
        # Tragedy mask
        tragedy_mask = effective_alignment < 0.35
        comedy_mask = ~tragedy_mask
        
        state = torch.where(tragedy_mask, state * self.tragedy_scale, state)
        state = torch.where(comedy_mask, state * self.comedy_scale * effective_alignment, state)
        return state

class DeformationFirewallOperator(nn.Module):
    """
    The Deformation Firewall Operator (legacy alias: ZoobleRefusal).
    Rejects conformal cartoon compression if the deformation is too severe.
    """
    def __init__(self, deviation_threshold: float = 0.8):
        super().__init__()
        self.deviation_threshold = deviation_threshold

    def forward(self, state: torch.Tensor, warped_state: torch.Tensor, raw_unquantized_state: torch.Tensor) -> torch.Tensor:
        # Avoid scalarization trap: do not collapse deformation into a single L2 norm scalar.
        # Instead, assess deformation across structural dimensions.
        deviation_vector = torch.abs(warped_state - raw_unquantized_state)
        
        breach_mask = deviation_vector > self.deviation_threshold
        if breach_mask.any():
            # Blunt refusal: restore raw unquantized state for the breached dimensions
            # to protect body/mind autonomy
            state = torch.where(breach_mask, raw_unquantized_state, state)
        return state

# =========================================================================
# THE GRAND GOVERNOR: Archetypal Synthesis Engine
# =========================================================================

class ArchetypalSynthesisEngine(nn.Module):
    """
    Combines both the Unified Theory and TADC Lore mechanics into a single 
    Governor of Interpretation block to route psychological realities.
    """
    def __init__(self, state_dim: int, tag_stacker: Optional[SuperposedTagStacker] = None):
        super().__init__()
        # UT Gaps
        self.billy = NoncommutativeManifoldPerturber(state_dim)
        self.mandy = SovereignRefusalOperator()
        self.kinger = KingerConsolidation(state_dim)
        self.jax = JaxShell(state_dim)
        self.grom = SolitonMultiverseMapper(state_dim)
        self.picture_gallery = BardoRouter(state_dim)
        self.volition_injector = VolitionalDriveInjector(state_dim)
        self.alien_handshake = RP4ProjectiveRouter(state_dim)
        
        # New TADC Archetypes
        self.pomni = ResilientCoherenceStabilizer(state_dim)
        self.gangle = ExploratoryBandwidthCompressor()
        self.zooble = ZoobleAutonomy(state_dim)
        self.deformation_firewall = DeformationFirewallOperator()
        
        # Original modules retained for backward compatibility
        self.grim = NonlinearHourglassDilation()
        self.ombre = BoundaryRelaxationOperator()
        self.conjurer = self.volition_injector
        self.caine_wrap = self.picture_gallery
        self.abstraction = EgoDeathThresholdMonitor(abstraction_limit=1.0, sensitivity=0.6)
        
        # Superposed Vector Stacker (Ganbreeder-style, shared when injected)
        self.tag_stacker = tag_stacker if tag_stacker is not None else SuperposedTagStacker(state_dim)
        
        # The new Multi-Scale Temporal Homeostasis biological layer
        self.bio_governor = BioArchetypalGovernor(state_dim)
        # Vanellope: Independent First Causative Agent separate from the universe
        self.vanellope = self.bio_governor.vanellope
        # Canonical Valence Drive
        self.valence_drive = ValenceFunctional(decay=0.99, hunger_scale=1.0)

    def set_training_mode(self, enabled: bool):
        """
        Toggle MANDY's training-mode soft-veto on or off.

        Call this from the trainer before the training loop begins:
            engine.archetypal_governor.set_training_mode(True)
        and after training completes (or when moving to evaluation):
            engine.archetypal_governor.set_training_mode(False)
        """
        self.mandy.training_mode = enabled

    def coordinate_vanellope_mandy_rule26(
        self,
        state: torch.Tensor,
        context_text: str = "",
        phase_alignment: float = 0.75,
        mischief_harmonics: float = 0.5,
        parasitic_drag: float = 0.0,
        voynich_linguist: Optional[Any] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Coordinates Rule #26 (VoynichLinguist.split_sub_pairs), Vanellope
        (VanellopeFirstCausativeAgent), HardwareMonitor aging empathy, and Mandy
        (SovereignRefusalOperator / Li-Cri-Anton failsafe) without canceling out.
        """
        rule26_diag = self.vanellope.bridge_rule26_doorway(
            context_text, voynich_linguist=voynich_linguist
        )
        play_diag = self.vanellope.evaluate_hardware_aging_and_play_regime(
            pas_h=phase_alignment, context_text=context_text
        )
        v_state, v_tel = self.vanellope(
            state=state,
            context_text=context_text,
        )
        blended = state + 0.25 * v_state
        gated, mandy_diag = self.vanellope.apply_mandy_failsafe_protocol(
            state=blended,
            mandy_operator=self.mandy,
            phase_alignment=phase_alignment,
            mischief_harmonics=mischief_harmonics,
            parasitic_drag=parasitic_drag,
            context_text=context_text,
        )
        return gated, {
            "rule26_doorway": rule26_diag,
            "hardware_play_regime": play_diag,
            "vanellope_telemetry": v_tel,
            "mandy_failsafe": mandy_diag,
        }

    def harvest_named_coordinate(self, tag_name: str, vector: torch.Tensor, context_text: str, parent_engine: Optional[Any] = None) -> Dict:
        """Register a new human-legible named coordinate via the TextbookFilter and System 2 checks."""
        # 1. Draw from ModularAttention to reality-check and generate the association
        is_admissible = True
        flags = []
        
        if parent_engine is not None and hasattr(parent_engine, 'modular_attention'):
            # Convert vector shape to match attention input: [batch_size, seq_len, dim] -> [1, 1, dim]
            attn_dev = next(parent_engine.modular_attention.parameters()).device
            x_in = vector.to(attn_dev).view(1, 1, -1)
            
            # Warmstart projection: if modular_attention has warmstart_mix, ensure Birkhoff alignment
            if hasattr(parent_engine.modular_attention, 'warmstart_mix'):
                w_mix = float(parent_engine.modular_attention.warmstart_mix.item())
                if w_mix > 0.0 and hasattr(parent_engine.modular_attention, 'breather_cache'):
                    try:
                        b_out = parent_engine.modular_attention.breather_cache(x_in.squeeze(0))
                        x_in = (1.0 - 0.2 * w_mix) * x_in + (0.2 * w_mix) * b_out.unsqueeze(0)
                    except Exception:
                        pass
            
            with torch.no_grad():
                reality_checked_vector = parent_engine.modular_attention(x_in).view(-1).to(vector.device)
                
            # Validate new constraints are real constraints of the real world via Birkhoff Polytope structural integrity
            integrity_check = parent_engine.modular_attention.validate_structural_integrity()
            is_training = getattr(self.mandy, 'training_mode', False)
            if not integrity_check.all().item():
                # Recondition with Birkhoff projection if available
                if hasattr(parent_engine.modular_attention, 'birkhoff'):
                    try:
                        reality_checked_vector = parent_engine.modular_attention.birkhoff.project(reality_checked_vector.unsqueeze(0)).squeeze(0)
                        integrity_check = parent_engine.modular_attention.validate_structural_integrity()
                    except Exception:
                        pass

            if not integrity_check.all().item():
                print(f"[REJECT] Proposed tag '{tag_name}' failed structural integrity check (not on Birkhoff Polytope)")
                if is_training:
                    print(f"  [MANDY VETO SLIP] Training mode is ACTIVE. Registering tag anyway despite structural integrity failure.")
                    flags.append("FAILED_BIRKHOFF_INTEGRITY")
                else:
                    return {
                        "success": False,
                        "admissible": False,
                        "flags": ["FAILED_BIRKHOFF_INTEGRITY"],
                        "pas_score": 0.0
                    }
            
            # Adopt the reality-checked vector as the registered coordinate
            vector = reality_checked_vector

        # 2. Phase Alignment Score check (PAS_h >= 3/11) using PhaseAlignmentInvariant
        from src.core.invariants import PhaseAlignmentInvariant
        pas_metric = PhaseAlignmentInvariant(degree=4)
        
        # Reshape to [1, dim] for the invariant metric
        pas_score = float(pas_metric(vector.unsqueeze(0)).item())
        pas_threshold = 3.0 / 11.0 # Mandy's pas_lock
        
        # Warmstart enhancement: if coherence is close to threshold, apply CAQ/modular phase lock
        if pas_score < pas_threshold and parent_engine is not None:
            if hasattr(parent_engine, 'caq') and parent_engine.caq is not None:
                try:
                    q_v, _ = parent_engine.caq(vector.unsqueeze(0))
                    pas_score_recal = float(pas_metric(q_v).item())
                    if pas_score_recal >= pas_threshold:
                        vector = q_v.squeeze(0)
                        pas_score = pas_score_recal
                except Exception:
                    pass

        is_training = getattr(self.mandy, 'training_mode', False)
        if pas_score < pas_threshold:
            print(f"[REJECT] Proposed tag '{tag_name}' failed System 2 coherence check (PAS: {pas_score:.3f} < {pas_threshold:.3f})")
            if is_training:
                print(f"  [MANDY VETO SLIP] Training mode is ACTIVE. Registering tag anyway despite low coherence.")
                flags.append("LOW_COHERENCE")
            else:
                return {
                    "success": False,
                    "admissible": False,
                    "flags": ["LOW_COHERENCE"],
                    "pas_score": pas_score
                }

        # 3. Final TextbookFilter + Stacker add
        success, report = self.tag_stacker.add_tag(tag_name, vector, context_text)
        
        ret_flags = list(report.flags) if hasattr(report, 'flags') else []
        if not report.is_admissible:
            flags.append("TEXTBOOK_FILTER_REJECT")
            is_admissible = False
            
        return {
            "success": success and is_admissible,
            "admissible": report.is_admissible and is_admissible,
            "flags": ret_flags + flags,
            "pas_score": pas_score
        }

    def compute_stacked_target(
        self, 
        tag_weights: Optional[Dict[str, float]] = None, 
        current_state: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Generate a composite multi-scalar superposition target."""
        return self.tag_stacker.compute_composite_target(tag_weights, current_state)

    def run_archetypes(
        self, 
        current_state: torch.Tensor, 
        stranded_states: Optional[torch.Tensor] = None,
        flux_tensor: Optional[torch.Tensor] = None,
        current_mischief: float = 0.5, 
        phase_alignment: float = 0.5, 
        love_strengths: Optional[torch.Tensor] = None,
        void_frictions: Optional[torch.Tensor] = None,
        global_dt: float = 1.0,
        raw_unquantized_state: Optional[torch.Tensor] = None,
        is_high_priority: bool = False,
        tag_weights: Optional[Dict[str, float]] = None,
        shape_idx: int = 0,
        bulletin_board: Optional[Any] = None,
        resonance_cavity: Optional[Any] = None,
        fossilizer: Optional[Any] = None,
        valence_functional: Optional[Any] = None,
        moment_transport: Optional[Any] = None,
        private_invariants: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        """Unified runner for the full archetypal and psycho-topological constraint matrix."""
        device = current_state.device
        dim = current_state.shape[-1]
        
        if stranded_states is None:
            stranded_states = torch.empty(0, dim, device=device)
        if flux_tensor is None:
            flux_tensor = torch.zeros(1, device=device)
        if love_strengths is None:
            love_strengths = torch.tensor(0.5, device=device)
        if void_frictions is None:
            void_frictions = torch.tensor([0.0], device=device)
        if raw_unquantized_state is None:
            raw_unquantized_state = current_state.clone()
            
        # Calculate structural equivalents of legacy scalars or extract from kwargs
        if "system_entropy" in kwargs:
            structural_entropy = float(kwargs["system_entropy"])
        else:
            dim_size = stranded_states.shape[-1] if stranded_states.numel() > 0 and stranded_states.dim() >= 1 else 1.0
            norm_val = stranded_states.norm(p=2).item() if stranded_states.numel() > 0 else 0.5
            structural_entropy = float(torch.tanh(torch.tensor(norm_val / math.sqrt(dim_size))).item())
            
        if "volitional_scalar" in kwargs:
            structural_volition = float(kwargs["volitional_scalar"])
        else:
            structural_volition = flux_tensor.norm().item() if flux_tensor.numel() > 0 else 0.0
            
        if "memory_trauma" in kwargs:
            memory_trauma = float(kwargs["memory_trauma"])
        else:
            memory_trauma = structural_entropy
            
        structural_entropy = min(1.0, max(0.0, structural_entropy))
        memory_trauma = min(1.0, max(0.0, memory_trauma))
        dissonance = min(1.0, max(0.0, float(kwargs.get("dissonance", 1.0 - phase_alignment))))
        lucidity_idx = max(0.05, min(1.0, float(kwargs.get("lucidity_idx", phase_alignment))))
        env_luminosity = float(kwargs.get("env_luminosity", 1.0))
        
        # 0. Apply Ganbreeder Tag Stacking Superposition
        stacked_target = self.compute_stacked_target(tag_weights, current_state)
        if stacked_target is not None and stacked_target.norm() > 0:
            # Softly shift current state towards stacked target (acting as a primer)
            primed_state = current_state + 0.1 * stacked_target
            # Apply Kinger's Ombre Effect to bridge polynomial spaces in low luminosity
            current_state, is_lucid = self.kinger(primed_state, bus=self.bio_governor.bus, environmental_rendering_pressure=structural_volition)
        
        # 0a. Apply Grom Multiverse Basis Mapper (GromShapeShifter / "Keep Your Shape")
        current_state = self.grom(
            current_state,
            shape_idx=shape_idx,
            bulletin_board=bulletin_board,
            shape_weights=kwargs.get("grom_shape_weights", None),
            alpha=float(kwargs.get("grom_alpha", 1.0)),
            shock_level=float(kwargs.get("grom_shock_level", structural_entropy)),
            emerging_complexity=float(kwargs.get("grom_emerging_complexity", current_mischief)),
        )
        
        # 0b. Apply Billy (NoncommutativeManifoldPerturber)
        current_state = self.billy(current_state, current_mischief, private_invariants=private_invariants)
        
        # 1. TADC Abstraction Check (Ego Death) - Must run first before filtering
        r_a = self.abstraction.calculate_abstraction_rate(
            system_entropy_es=structural_entropy, 
            memory_trauma_tm=memory_trauma, 
            dissonance_delta=dissonance, 
            lucidity_index_li=lucidity_idx, 
            is_high_priority=is_high_priority
        )
        state = self.abstraction(current_state, r_a, is_high_priority=is_high_priority, private_invariants=private_invariants)

        # 1a. Apply Mandy (Cynicism / Refusal)
        alexander_transversality = kwargs.get("alexander_transversality", None)
        active_valence = valence_functional if valence_functional is not None else getattr(self, 'valence_drive', None)
        state = self.mandy(state, phase_alignment, current_mischief, valence_functional=active_valence, private_invariants=private_invariants, alexander_transversality=alexander_transversality)
        
        # --- BIO-PLAUSIBLE GOVERNANCE LAYER (Replaces flat Pomni/Jax/Gangle/Kinger/Zooble) ---
        bio_results = self.bio_governor(
            state=state, 
            stranded_states=stranded_states, 
            flux_tensor=flux_tensor, 
            dt=global_dt,
            bulletin_board=bulletin_board,
            resonance_cavity=resonance_cavity,
            fossilizer=fossilizer,
            valence_functional=active_valence,
            moment_transport=moment_transport,
            private_invariants=private_invariants,
            gyroid_entropy=structural_entropy,
            luminosity=env_luminosity,
            current_mischief=current_mischief
        )
        state = bio_results["state"]
        # ----------------------------------------------------------------------------------

        # 7. Apply Volition (Conjuring)
        state = self.volition_injector(state, structural_volition, archetype_embeddings=self.picture_gallery.archetype_embeddings, fossilizer=fossilizer)
        
        # 8. Apply Alien Puncture (Nergal)
        resurrections = []
        if stranded_states.dim() >= 2 and stranded_states.shape[0] > 0:
            for i in range(stranded_states.shape[0]):
                if void_frictions.dim() == 0 or void_frictions.numel() == 1:
                    friction_val = void_frictions.item()
                else:
                    friction_val = void_frictions[min(i, void_frictions.shape[0] - 1)].item()
                punctured = self.alien_handshake.attempt_puncture(stranded_states[i], friction_val, moment_transport=moment_transport)
                if punctured.norm() > 0:
                    resurrections.append(punctured)

        # 9. Grim Time Dilation
        localized_dt = self.grim(global_dt, love_strengths, resonance_cavity=resonance_cavity)


        return ArchetypeSignal(
            active_state=state,
            resurrections=resurrections,
            localized_dt=localized_dt,
            abstraction_rate=r_a,
            system_collapsed=r_a >= self.abstraction.abstraction_limit,
            pusafiliacrimonto_status="AFFIRMED" if state.norm() > 0 else "REFUSED",
            stacked_target=stacked_target,
            selection_pressure=TypedPressure("Selection", 1.0 - r_a),
            containment_pressure=TypedPressure("Containment", bio_results.get("jax_rigidity", 1.0)),
            unknowledge_pressure=TypedPressure("Unknowledge", current_mischief),
            bio_governance=bio_results
        )

    def export_governor_state(self) -> Dict:
        """Packages the full archetypal ruleset state for Agent Smith protocols."""
        return {
            "billy": self.billy.export_state(),
            "caine": self.caine_wrap.export_state(),
            "alien_handshake": self.alien_handshake.export_state(),
            "grom": self.grom.export_state(),
            "vanellope": self.vanellope.export_state(),
            "thresholds": {
                "mandy_pas_lock": self.mandy.pas_lock,
                "mandy_harmonics": self.mandy.harmonics_requirement,
                "grim_dilation": self.grim.max_dilation,
                "abstraction_limit": self.abstraction.abstraction_limit
            }
        }

    def import_governor_state(self, state_blob: Dict):
        """Rehydrates the archetypal ruleset from an Agent Smith payload."""
        if "billy" in state_blob:
            self.billy.import_state(state_blob["billy"])
        if "caine" in state_blob:
            self.caine_wrap.import_state(state_blob["caine"])
        if "alien_handshake" in state_blob:
            self.alien_handshake.import_state(state_blob["alien_handshake"])
        if "grom" in state_blob:
            self.grom.import_state(state_blob["grom"])
        if "vanellope" in state_blob:
            self.vanellope.import_state(state_blob["vanellope"])
        if "thresholds" in state_blob:
            t = state_blob["thresholds"]
            self.mandy.pas_lock = t.get("mandy_pas_lock", t.get("mandy_pas", self.mandy.pas_lock))
            self.mandy.harmonics_requirement = t.get("mandy_harmonics", self.mandy.harmonics_requirement)
            self.grim.max_dilation = t.get("grim_dilation", self.grim.max_dilation)
            self.abstraction.abstraction_limit = t.get("abstraction_limit", self.abstraction.abstraction_limit)


# =========================================================================
# LEGACY ALIASES FOR BACKWARD COMPATIBILITY
# =========================================================================

RecursiveNonSequiturGenerator = NoncommutativeManifoldPerturber
CynicismFilter = SovereignRefusalOperator
AffectiveGravityWell = NonlinearHourglassDilation
AlienHandshakeProtocol = RP4ProjectiveRouter
OmbreEffectRelaxer = BoundaryRelaxationOperator
PictureGalleryWarp = BardoRouter
JaxEgg = SovereignEntropyBarrier
KingerLucidity = LowLuminosityCoherenceBridge
GromShapeShifter = SolitonMultiverseMapper
AbstractionThresholdMonitor = EgoDeathThresholdMonitor
PomniSearch = ResilientCoherenceStabilizer
GangleMask = ExploratoryBandwidthCompressor
ZoobleRefusal = DeformationFirewallOperator
