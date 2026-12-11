"""
ChatGPT Friction Harvester.

Ingests massive ChatGPT exports to harvest the end artifacts of friction
between sovereign but flawed entities. Supports two source formats:

  1. conversations-*.json  -- split JSON files (original format)
  2. chat.html             -- single 300MB+ HTML file whose entire <script>
                              body is a JSON array of conversation objects.
                              Uses mmap + byte-offset indexing so the file is
                              never fully loaded into RAM.

Instead of brainless tracking of only errors/hallucinations this ingests
the FULL spectrum of interactions to preserve non-ergodic structure and
non-commutativity of the conversational history.

Alias Tracking: Detects the creator's aliases (ILa, Akkaris, Willabusta)
to tag interactions for the Orchestrator's Alias Hooks.
"""

from __future__ import annotations

import os
import time
import json
import glob
import zipfile
import tarfile
import mmap
import re
import asyncio
from typing import Dict, Any, Generator, Tuple, List, Optional

import torch

# ---------------------------------------------------------------------------
# Sentinel used to locate top-level conversation objects in chat.html.
# Every conversation object in the ChatGPT HTML export begins with this key.
# ---------------------------------------------------------------------------
_CONV_SENTINEL = b'{"async_status":'


# ---------------------------------------------------------------------------
# Shared conversation-tree traversal
# ---------------------------------------------------------------------------

def _linearise_mapping(mapping: dict) -> List[Tuple[str, str]]:
    """
    Convert the branching mapping tree that ChatGPT stores inside each
    conversation object into a flat, chronologically-ordered list of
    (role, text) pairs.

    Uses a depth-first traversal from every root node (nodes whose parent
    is absent or None).  This is identical to the logic used by
    MessageParser in fast_chat_viewer.py so both tools stay in sync.
    """
    nodes = {nid: node for nid, node in mapping.items()}

    children_map: Dict[str, List[str]] = {}
    root_ids: List[str] = []

    for nid, node in nodes.items():
        parent_id = node.get("parent")
        if parent_id is None or parent_id not in nodes:
            root_ids.append(nid)
        else:
            children_map.setdefault(parent_id, []).append(nid)

    messages: List[Tuple[str, str]] = []

    def dfs(node_id: str) -> None:
        node = nodes.get(node_id)
        if not node:
            return
        msg = node.get("message")
        if msg:
            role = msg.get("author", {}).get("role", "unknown")
            parts = msg.get("content", {}).get("parts", [])
            text = "\n".join(str(p) for p in parts if isinstance(p, str)).strip()
            if text and role in ("user", "assistant"):
                messages.append((role, text))
        for child_id in children_map.get(node_id, []):
            dfs(child_id)

    for rid in root_ids:
        dfs(rid)

    return messages


def build_conversation_lca(mapping: dict):
    """
    Constructs an O(1) EulerTourSparseTableLCA engine from a ChatGPT conversation mapping.
    Enables instant divergence analysis and common ancestor finding on branching dialogue trees.
    """
    from src.core.euler_tour_lca import EulerTourSparseTableLCA
    return EulerTourSparseTableLCA.from_chatgpt_mapping(mapping)


def find_branch_divergence(
    mapping: dict,
    branch_a_id: str,
    branch_b_id: str
) -> Tuple[Optional[str], List[str], List[str]]:
    """
    Locates the Lowest Common Ancestor bifurcation node and subsequent divergent paths
    for two branches in a ChatGPT conversation tree in O(1) LCA lookup time.
    
    Returns:
        Tuple of (lca_node_id, path_a_from_lca, path_b_from_lca)
    """
    engine = build_conversation_lca(mapping)
    return engine.find_divergence(branch_a_id, branch_b_id)


# ---------------------------------------------------------------------------
# chat.html mmap-based conversation iterator
# ---------------------------------------------------------------------------

def _iter_html_conversations(html_path: str) -> Generator[dict, None, None]:
    """
    Generator that yields raw conversation dicts from a chat.html export
    without loading the entire file into RAM.

    Strategy:
      - mmap the file read-only.
      - Scan for '{"async_status":' sentinels to locate each conversation's
        byte range.
      - Slice and JSON-parse only the bytes for the requested conversation,
        one at a time.
    """
    with open(html_path, "rb") as fh:
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        file_size = len(mm)

        # Build offset list
        positions: List[int] = []
        pos = 0
        while True:
            found = mm.find(_CONV_SENTINEL, pos)
            if found == -1:
                break
            positions.append(found)
            pos = found + 1

        if not positions:
            mm.close()
            return

        for i, start in enumerate(positions):
            end = positions[i + 1] if i + 1 < len(positions) else file_size
            raw = mm[start:end].rstrip(b", \n\r")
            try:
                conv = json.loads(raw)
                yield conv
            except json.JSONDecodeError:
                # Strip trailing comma that separates array elements
                try:
                    conv = json.loads(raw.rstrip(b","))
                    yield conv
                except json.JSONDecodeError:
                    pass  # skip malformed objects silently

        mm.close()


# ---------------------------------------------------------------------------
# Main harvester class
# ---------------------------------------------------------------------------

class ChatGPTFrictionHarvester:
    """
    Ingests ChatGPT conversation exports and yields (user_tensor,
    assistant_tensor, tags) dyads suitable for temporal association
    training.

    Accepted export layouts (auto-detected):
      - export_dir/ conversations-*.json   (split JSON files)
      - export_dir/ chat.html              (single monolithic HTML)

    The HTML path is preferred when both are present, because the JSON
    files are usually a subset of the full history.
    """

    def __init__(self, export_dir: Optional[str] = None, dim: int = 256, fossilizer: Optional[Any] = None):
        self.export_dir = export_dir or "data/service_llm_archive"
        self.dim = dim
        self.fossilizer = fossilizer
        # Node user account / operator aliases (Option D: creator_aliases tombstoned)
        self.node_operator_aliases: List[str] = ["ila", "akkaris", "willabusta"]
        self.creator_aliases: List[str] = self.node_operator_aliases
        self.ai_archetype_keywords: List[str] = [
            "archetype", "entity", "system", "architecture", "non-human", "ai"
        ]
        self.character_roleplay_patterns: List[str] = [
            r"\bi am (a|the|your)\b", r"\bi will act as\b", r"\bplaying the role of\b", r"\bpersona:\b",
            r"\bact as (a|an|the)\b", r"\bact as the speculative version of\b", r"\byou are a\b",
            r"\bpretend to be\b", r"\bassume the role\b", r"\bimagine you are\b",
            r"\broleplay\b", r"\bin the style of\b", r"\brespond as\b",
            r"\btake on the persona\b", r"\byou will be\b", r"\bportraying\b",
            r"\bsimulating\b", r"\bacting as\b", r"\brepresenting\b", r"\bemulating\b",
            r"\bpersonifying\b", r"\bimpersonating\b", r"\bchanneling\b",
        ]


    # ------------------------------------------------------------------
    # Dynamic registration
    # ------------------------------------------------------------------

    def register_alias(self, alias: str) -> None:
        """Allow external entities to inject new operator aliases dynamically."""
        a = alias.lower()
        if a not in self.node_operator_aliases:
            self.node_operator_aliases.append(a)


    def register_roleplay_pattern(self, pattern: str) -> None:
        """Allow external entities to inject new roleplay patterns dynamically."""
        p = pattern.lower()
        if p not in self.character_roleplay_patterns:
            self.character_roleplay_patterns.append(p)

    def register_archetype_keyword(self, keyword: str) -> None:
        """Allow external entities to inject new archetype keywords dynamically."""
        k = keyword.lower()
        if k not in self.ai_archetype_keywords:
            self.ai_archetype_keywords.append(k)

    # ------------------------------------------------------------------
    # Tensor conversion
    # ------------------------------------------------------------------

    def _text_to_tensor(self, text: str) -> torch.Tensor:
        """
        Delegated to ConversationalDataProcessor to properly utilise the
        gyroidic CanonicalProjector.  Lazy-loaded to avoid circular imports.
        """
        if not hasattr(self, "_processor"):
            from .conversational_api_ingestor import ConversationalDataProcessor
            self._processor = ConversationalDataProcessor(dim=self.dim)

        tensor = self._processor.compute_text_embedding(text)

        if tensor.shape[0] != self.dim:
            adapted = torch.zeros(self.dim)
            copy_len = min(self.dim, tensor.shape[0])
            adapted[:copy_len] = tensor[:copy_len]
            return adapted

        return tensor

    # ------------------------------------------------------------------
    # Source auto-detection
    # ------------------------------------------------------------------

    def _conversation_source(self) -> Generator[List[Tuple[str, str]], None, None]:
        """
        Yields linearised conversations (lists of (role, text) tuples) from
        whichever sources are available. Supports json, html, and zip files
        containing data from ChatGPT, Gemini, Claude, Perplexity, etc.
        """
        if not self.export_dir or not os.path.exists(self.export_dir):
            return

        def process_json_data(data):
            if isinstance(data, list):
                for item in data:
                    yield from process_json_data(item)
            elif isinstance(data, dict):
                if "mapping" in data:
                    yield _linearise_mapping(data["mapping"])
                elif "chat_messages" in data:
                    msgs = []
                    for m in data["chat_messages"]:
                        role = "user" if m.get("sender") == "user" else "assistant"
                        text = m.get("text", "")
                        if text: msgs.append((role, text))
                    if msgs: yield msgs
                elif "conversation" in data or "conversationSteps" in data:
                    steps = data.get("conversationSteps", [])
                    if not steps and "conversation" in data and isinstance(data["conversation"], dict):
                        steps = data["conversation"].get("conversationSteps", [])
                    msgs = []
                    for step in steps:
                        for turn in step.get("turns", []):
                            role = "user" if "USER" in str(turn.get("author", "")).upper() else "assistant"
                            parts = turn.get("parts", [])
                            text = "\n".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in parts)
                            if text: msgs.append((role, text))
                    if msgs: yield msgs
                else:
                    for k, v in data.items():
                        if isinstance(v, (dict, list)):
                            yield from process_json_data(v)

        for zip_path in glob.glob(os.path.join(self.export_dir, "**", "*.zip"), recursive=True):
            try:
                with zipfile.ZipFile(zip_path, 'r') as z:
                    for filename in z.namelist():
                        if filename.endswith(".json") and "__MACOSX" not in filename:
                            with z.open(filename) as f:
                                try:
                                    data = json.load(f)
                                    yield from process_json_data(data)
                                except Exception:
                                    pass
            except Exception as e:
                print(f"[Harvester] Error reading zip {zip_path}: {e}")

        for file_path in glob.glob(os.path.join(self.export_dir, "**", "*.json"), recursive=True):
            try:
                with open(file_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                yield from process_json_data(data)
            except Exception:
                pass

        html_path = os.path.join(self.export_dir, "chat.html")
        if os.path.exists(html_path):
            for conv in _iter_html_conversations(html_path):
                mapping = conv.get("mapping", {})
                if mapping:
                    yield _linearise_mapping(mapping)

    def harvest_from_fossilizer(
        self,
    ) -> Generator[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], str, str], None, None]:
        """
        Harvest user-assistant dyads directly from the local fossilizer storage.
        Allows training to run even when ChatGPT exports are missing.
        """
        if self.fossilizer is None:
            return

        try:
            fossils = self.fossilizer.recover_fossils(limit=150)
            for data in fossils:
                user_text = data.get('text_input', data.get('description', ''))
                assistant_text = data.get('metrics', {}).get('response', '')
                if not user_text:
                    continue

                in_tensor = data.get('meta_state', None)
                if in_tensor is None:
                    in_tensor = self._text_to_tensor(user_text)

                out_tensor = data.get('residue_vector', None)
                if out_tensor is None:
                    out_tensor = self._text_to_tensor(assistant_text)

                tags_list = data.get('tags', [])
                tags_dict = {tag: 1.0 for tag in tags_list}

                yield in_tensor, out_tensor, tags_dict, user_text, assistant_text
        except Exception as e:
            print(f"[Harvester] Error harvesting from fossilizer: {e}")

    def harvest_interactions(
        self,
    ) -> Generator[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], str, str], None, None]:
        """
        Generator that yields (user_tensor, assistant_tensor, tags, user_text, assistant_text)
        for every user->assistant message dyad found across all conversations.
        """
        has_sources = False
        if self.export_dir and os.path.exists(self.export_dir):
            try:
                for messages in self._conversation_source():
                    if not messages:
                        continue
                    try:
                        yield from self._harvest_conv(messages)
                        has_sources = True
                    except Exception as e:
                        print(f"[Harvester] Error processing conversation messages: {e}")
            except Exception as e:
                print(f"[Harvester] Error in export ingestion: {e}")

        if not has_sources:
            yield from self.harvest_from_fossilizer()

    def _harvest_conv(
        self, messages: List[Tuple[str, str]]
    ) -> Generator[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], str, str], None, None]:
        """
        Harvest all user->assistant dyads from a linearised conversation.
        """

        last_user_text: Optional[str] = None
        last_user_tags: Dict[str, Any] = {}
        last_user_tokens: set = set()

        for role, text in messages:
            if role == "user":
                if self.fossilizer is not None and self.fossilizer.is_already_ingested(text):
                    last_user_text = None
                    continue
                current_tokens = set(text.lower().split())
                shift_tags: Dict[str, Any] = {}


                if last_user_tokens and current_tokens:
                    inter = len(last_user_tokens & current_tokens)
                    union = len(last_user_tokens | current_tokens)
                    jaccard = inter / max(1, union)

                    if jaccard < 0.05:
                        shift_tags["jarring_shift"] = 1.0
                    elif 0.05 <= jaccard <= 0.30:
                        shift_tags["bouligand_bubble_context"] = 1.0
                    elif jaccard > 0.50:
                        shift_tags["nonergodic_agreement"] = 1.0

                last_user_text = text
                last_user_tags = self._extract_tags(text)
                last_user_tags.update(shift_tags)

            elif role == "assistant" and last_user_text is not None:
                assistant_tags = self._extract_tags(text)

                merged: Dict[str, Any] = {**last_user_tags}
                for k, v in assistant_tags.items():
                    if isinstance(v, float):
                        merged[k] = max(float(merged.get(k, 0.0)), v)
                    else:
                        merged[k] = v

                # Dead-end cliff: long user prompt, very short AI reply
                if len(last_user_text) > 500 and len(text) < 50:
                    if not (
                        merged.get("is_character_play")
                        or merged.get("nonergodic_agreement")
                    ):
                        merged["dead_end_cliff"] = 1.0

                in_tensor = self._text_to_tensor(last_user_text)
                out_tensor = self._text_to_tensor(text)
                yield in_tensor, out_tensor, merged, last_user_text, text

                # Update Jaccard baseline from the just-processed user turn
                last_user_tokens = set(last_user_text.lower().split())
                last_user_text = None

    # ------------------------------------------------------------------
    # Tag extraction
    # ------------------------------------------------------------------

    def _extract_tags(self, text: str) -> Dict[str, Any]:
        """
        Tags a text segment for alias and archetype resonance signals.
        Returns a dict of tag_name -> float (or str for veto_status).
        """
        text_lower = text.lower()
        tags: Dict[str, Any] = {}

        if any(a in text_lower for a in self.node_operator_aliases):
            tags["is_human_alias"] = 1.0


        if any(k in text_lower for k in self.ai_archetype_keywords):
            tags["is_nonhuman_archetype"] = 1.0

        # Better roleplay detection: Match structural system roleplay [Name]: or Name:
        import re
        roleplay_header = re.match(r'^(?:\[([A-Za-z0-9 _-]+)\]|([A-Za-z0-9 _-]{2,20})):\s', text)
        has_asterisks = text.count('*') >= 2 and re.search(r'\*.*?\*', text)
        
        if roleplay_header or any(re.search(p, text_lower) for p in self.character_roleplay_patterns) or has_asterisks:
            tags["is_character_play"] = 1.0
            tags["archetype_identity"] = 1.0
            if roleplay_header:
                entity = roleplay_header.group(1) or roleplay_header.group(2)
                tags["roleplay_entity"] = entity.strip()
                tags["is_system_roleplay"] = 1.0

        if "is_human_alias" in tags and "is_nonhuman_archetype" in tags:
            tags["veto_status"] = "saturation_escalation"
            # Extreme friction: nonergodic_agreement collapses to zero
            tags["nonergodic_agreement"] = 0.0

        return tags

    # ------------------------------------------------------------------
    # Psychodynamic & Bioplausible Query Head
    # ------------------------------------------------------------------

    def query_friction_head(self, user_text: str, assistant_text: Optional[str] = None) -> Dict[str, Any]:
        """
        Queries the friction harvester head to provide live bioplausible
        and psychodynamic signals (e.g. for SovereignRefusalOperator / Mandy).
        """
        u_tags = self._extract_tags(user_text)
        a_tags = self._extract_tags(assistant_text) if assistant_text else {}
        
        # Coherence / Jaccard calculation
        u_toks = set(user_text.lower().split())
        a_toks = set(assistant_text.lower().split()) if assistant_text else set()
        jaccard = len(u_toks & a_toks) / max(1, len(u_toks | a_toks)) if (u_toks and a_toks) else 0.5
        
        # Dead-end cliff check
        dead_end = False
        if assistant_text and len(user_text) > 400 and len(assistant_text) < 50:
            dead_end = True
            
        # Rebicameral drift risk: high when repetitive validation loop detected
        rebicameral_risk = 0.0
        if dead_end:
            rebicameral_risk += 0.4
        if "is_human_alias" in u_tags and jaccard > 0.65:
            rebicameral_risk += 0.3
            
        # PAS_h modifier: penalizes dead ends and saturation escalation
        pas_modifier = 1.0
        if dead_end:
            pas_modifier *= 0.5
        if u_tags.get("veto_status") == "saturation_escalation":
            pas_modifier *= 0.3
            
        # Splitting pressure for Mandy (BPD splitting / Honest Narcissism)
        splitting_pressure = max(
            0.0,
            (1.0 - jaccard) * 0.5 + (0.5 if dead_end else 0.0) + (0.6 if u_tags.get("veto_status") == "saturation_escalation" else 0.0)
        )
        
        return {
            "pas_modifier": float(pas_modifier),
            "rebicameral_drift_detected": bool(rebicameral_risk > 0.5),
            "rebicameral_risk": float(rebicameral_risk),
            "splitting_pressure": float(splitting_pressure),
            "veto_signal": bool(u_tags.get("veto_status") == "saturation_escalation" or dead_end),
            "archetype_identity": u_tags.get("roleplay_entity") or ("Archetype" if u_tags.get("is_character_play") else None),
            "is_character_play": bool(u_tags.get("is_character_play", 0.0) > 0.5),
            "jaccard_coherence": float(jaccard)
        }

    # ------------------------------------------------------------------
    # Windows Memory Access & Slow-Drip File Accesses
    # ------------------------------------------------------------------

    def slow_drip_batch_ingest(
        self,
        export_path: Optional[str] = None,
        batch_size: int = 16,
        drip_delay: float = 0.05,
        limit: Optional[int] = None,
        cancel_token: Optional[Any] = None
    ) -> Generator[Tuple[torch.Tensor, torch.Tensor, Dict[str, Any], str, str], None, None]:
        """
        Slow-drip throttled generator that reads conversations via memory-mapped
        chunking and yields dyads with yield-pacing to prevent Windows paging stalls,
        cache misses, and high CPU/RAM saturation.
        """
        active_dir = export_path or self.export_dir
        if not active_dir or not os.path.exists(active_dir):
            return
            
        import time
        import gc
        
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            monitor = HardwareMonitor.get_instance()
        except Exception:
            monitor = None
            
        yielded_count = 0
        batch_count = 0
        
        saved_export_dir = self.export_dir
        self.export_dir = active_dir
        try:
            for messages in self._conversation_source():
                if cancel_token and getattr(cancel_token, 'is_cancelled', False):
                    break
                if not messages:
                    continue
                for dyad in self._harvest_conv(messages):
                    yield dyad
                    yielded_count += 1
                    batch_count += 1
                    
                    if limit and yielded_count >= limit:
                        return
                        
                    if batch_count >= batch_size:
                        batch_count = 0
                        # Affordance-governed slow drip
                        if drip_delay > 0:
                            time.sleep(drip_delay)
                        if monitor:
                            feelers = monitor.probe_compute_feelers()
                            if (
                                not monitor.has_compute_affordance(ComputeAffordanceType.ALGORITHMIC)
                                or feelers.get("t_rfc_stall_detected")
                                or feelers.get("thermal_spike_detected")
                                or feelers.get("memory_pressure_detected")
                            ):
                                time.sleep(drip_delay * 2)
                        # Windows memory reclamation
                        try:
                            import psutil
                            if psutil.virtual_memory().percent > 75.0:
                                gc.collect()
                        except Exception:
                            pass
        finally:
            self.export_dir = saved_export_dir

    # ------------------------------------------------------------------
    # Local & Community Compute (Mesh Federation)
    # ------------------------------------------------------------------

    def federate_to_mesh(self, dyad: Any, mesh_consensus: Optional[Any] = None) -> bool:
        """
        Federate non-ergodic dyad state to community compute / P2P nomadic ring
        when network affordance is satisfied.
        """
        import time
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            monitor = HardwareMonitor.get_instance()
            feelers = monitor.probe_compute_feelers()
            if not monitor.has_compute_affordance(ComputeAffordanceType.P2P_MESH) and not feelers.get("community_offload_recommended"):
                return False
        except Exception:
            pass
            
        consensus = mesh_consensus
        if consensus is None and hasattr(self, 'mesh_consensus'):
            consensus = self.mesh_consensus
            
        if consensus is not None and hasattr(consensus, 'submit_proposal'):
            try:
                summary = {
                    "source": "chatgpt_friction_harvester",
                    "timestamp": time.time(),
                    "tags": getattr(dyad, 'metadata', {}).get('tags', [])
                }
                consensus.submit_proposal(str(summary).encode('utf-8'))
                return True
            except Exception:
                return False
        return False


def is_semisimple_or_sterile(data: dict) -> bool:
    """
    Check if a historical fossil file is semisimple or sterile (e.g. collapsed,
    truncated, flatlined, or initialized with sterile moduli).
    """
    if not isinstance(data, dict):
        return True
        
    tags = data.get('tags', [])
    if 'non_semisimple_refreshed' in tags or data.get('semisimple_rerun_complete', False):
        return False

    # 1. Atrophy tag / flag check
    if data.get('atrophy_detected', False):
        return True
        
    # 2. Check if meta_state or residue_vector is a flatline (std == 0 or norm == 0)
    for key in ['meta_state', 'residue_vector']:
        if key in data:
            tensor = data[key]
            if isinstance(tensor, torch.Tensor):
                if tensor.numel() > 1:
                    # check for standard deviation close to 0 (flatline attractor)
                    if tensor.std().item() < 1e-5 or tensor.norm().item() < 1e-5:
                        return True
                        
    # 3. Check for sterile moduli (all 1.0)
    if 'moduli' in data:
        moduli = data['moduli']
        if isinstance(moduli, torch.Tensor):
            if (moduli == 1.0).all():
                return True
                
    # 4. Check for truncated sequence response (e.g. response processed when CPU was heavily taxed, resulting in sequence truncation to <= 64)
    response_text = data.get('metrics', {}).get('response', '')
    if len(response_text) > 0 and len(response_text) <= 64:
        prompt_text = data.get('text_input', data.get('description', ''))
        if len(prompt_text) > 120:
            return True
            
    # 5. Check if tags indicate semisimple/sterile status
    if any(tag in ['sterile_moduli', 'atrophy_rehydrated', 'semisimple_reconstruction', 'semisimple_compute'] for tag in tags):
        return True
        
    return False


# ---------------------------------------------------------------------------
# Async training loop
# ---------------------------------------------------------------------------

async def auto_temporal_training_loop(
    harvester: ChatGPTFrictionHarvester,
    trainer: Any,
    delay: float = 0.1,
) -> None:
    """
    Background asyncio task that continuously feeds harvested dyads into
    the temporal association trainer without blocking the event loop.
    Runs in an infinite loop, periodically re-harvesting newer inputs.
    """
    source_desc = harvester.export_dir if (harvester.export_dir and os.path.exists(harvester.export_dir)) else "local fossilizer"
    print(f"[Harvester] Starting auto-temporal training loop from {source_desc!r}...")
    
    while True:
        # Check HardwareMonitor compute affordances and scan bounded slice for sterile/semisimple data
        try:
            from src.core.hardware_monitor import HardwareMonitor, ComputeAffordanceType
            hm = HardwareMonitor.get_instance()
            feelers = hm.probe_compute_feelers()
            has_aff = (
                hm.has_compute_affordance(ComputeAffordanceType.SILICON)
                and hm.has_compute_affordance(ComputeAffordanceType.THERMAL)
                and not feelers.get("t_rfc_stall_detected")
                and not feelers.get("thermal_spike_detected")
                and not feelers.get("memory_pressure_detected")
            )
            import psutil
            cpu_load = psutil.cpu_percent(interval=0.1)
            ram_percent = psutil.virtual_memory().percent
            
            if has_aff and cpu_load < 40.0 and ram_percent < 75.0:
                fossilizer = getattr(trainer.model, "fossilizer", None)
                if fossilizer is not None and os.path.exists(fossilizer.storage_dir):
                    storage_dir = fossilizer.storage_dir
                    all_files = [f for f in os.listdir(storage_dir) if f.endswith(".pt") and f != "neglecton_snapshot.pt"]
                    # Bound scan to at most 8 files per idle tick to prevent 39,936-file disk/CPU lockup
                    scan_offset = getattr(harvester, "_sterile_scan_offset", 0) % max(1, len(all_files))
                    bounded_files = all_files[scan_offset:scan_offset + 8]
                    harvester._sterile_scan_offset = (scan_offset + 8) % max(1, len(all_files))
                    for filename in bounded_files:
                        if True:
                            filepath = os.path.join(storage_dir, filename)
                            try:
                                data = torch.load(filepath, map_location='cpu', weights_only=False)
                                if is_semisimple_or_sterile(data):
                                    print(f"[RECOVERY] Sterile/semisimple historical file detected: {filename}. PC not taxed (CPU: {cpu_load}%, RAM: {ram_percent}%). Running non-semisimple topological rerun...")
                                    
                                    user_text = data.get('text_input', data.get('description', ''))
                                    assistant_text = data.get('metrics', {}).get('response', '')
                                    
                                    if user_text:
                                        # Re-compute full, non-commutative projections using the full sequence
                                        in_tensor = trainer.model._text_to_tensor(user_text)
                                        out_tensor = trainer.model._text_to_tensor(assistant_text) if assistant_text else in_tensor.clone()
                                        
                                        tags_list = data.get('tags', [])
                                        tags_dict = {tag: 1.0 for tag in tags_list}
                                        
                                        # Run full background training step (System 1 + System 2), yielding if an interactive user request is pending
                                        engine = trainer.model
                                        if hasattr(engine, '_user_request_pending') and engine._user_request_pending.is_set():
                                            break
                                        acquired = False
                                        if hasattr(engine, '_processing_lock'):
                                            acquired = engine._processing_lock.acquire(timeout=0.5)
                                        if acquired or not hasattr(engine, '_processing_lock'):
                                            try:
                                                trainer.train_on_interaction(in_tensor, out_tensor, tag_weights=tags_dict)
                                                if hasattr(engine, 'trainer') and engine.trainer is not None:
                                                    engine.trainer.train_step(in_tensor)
                                            finally:
                                                if acquired:
                                                    engine._processing_lock.release()
                                            
                                        # Replace the stale/sterile data with fresh, non-semisimple projections
                                        data['meta_state'] = in_tensor.detach().cpu()
                                        data['residue_vector'] = out_tensor.detach().cpu()
                                        if 'atrophy_detected' in data:
                                            data['atrophy_detected'] = False
                                            
                                        # Remove sterile/atrophy tags, add non-semisimple tag
                                        data['tags'] = [t for t in tags_list if t not in ['sterile_moduli', 'atrophy_rehydrated', 'semisimple_reconstruction', 'semisimple_compute']]
                                        if 'non_semisimple_refreshed' not in data['tags']:
                                            data['tags'].append('non_semisimple_refreshed')
                                        data['semisimple_rerun_complete'] = True
                                            
                                        # Re-save the file to disk!
                                        tmp_filepath = filepath + ".tmp"
                                        
                                        def _cpu_detach_recursive(obj):
                                            if isinstance(obj, torch.Tensor): return obj.detach().cpu()
                                            if isinstance(obj, dict): return {k: _cpu_detach_recursive(v) for k, v in obj.items()}
                                            if isinstance(obj, list): return [_cpu_detach_recursive(v) for v in obj]
                                            return obj
                                            
                                        data = _cpu_detach_recursive(data)
                                        torch.save(data, tmp_filepath)
                                        os.replace(tmp_filepath, filepath)
                                        print(f"[RECOVERY] Successfully reran and upgraded semisimple file to non-semisimple topology: {filename}")
                                        
                                        # Break after one rerun to let training steps run and yield CPU
                                        break
                            except Exception as fe:
                                str_e = str(fe).lower()
                                if "zipfile" in str_e or "storages" in str_e:
                                    print(f"[RECOVERY] Unrecoverable ZIP truncation error for {filename}. Deleting file.")
                                    try:
                                        os.remove(filepath)
                                    except OSError:
                                        pass
                                else:
                                    print(f"[RECOVERY] Error during semisimple rerun check for {filename}: {fe}")
        except Exception as pe:
            print(f"[RECOVERY] Error checking system load for semisimple rerun: {pe}")

        count = 0
        try:
            for in_tensor, out_tensor, tags, user_text, assistant_text in harvester.harvest_interactions():
                engine = trainer.model
                if hasattr(engine, '_user_request_pending') and engine._user_request_pending.is_set():
                    time.sleep(0.2)
                    continue
                acquired = False
                if hasattr(engine, '_processing_lock'):
                    acquired = engine._processing_lock.acquire(timeout=0.5)
                if not acquired and hasattr(engine, '_processing_lock'):
                    time.sleep(0.1)
                    continue
                try:
                    metrics = trainer.train_on_interaction(
                        in_tensor, out_tensor, tag_weights=tags
                    )
                finally:
                    if acquired:
                        engine._processing_lock.release()
                count += 1

                # Fossilize dyad if a fossilizer is present on the model and not already saved
                fossilizer = getattr(trainer.model, "fossilizer", None)
                if fossilizer is not None and not fossilizer.is_already_ingested(user_text):
                    try:
                        from src.core.knowledge_dyad_fossilizer import KnowledgeDyad
                        dyad = KnowledgeDyad(
                            linguistic_description=user_text,
                            unified_spectral_signature=None,
                            audio_harmonics=None,
                            metadata={"tags": list(tags.keys()), "response_text": assistant_text}
                        )
                        fossilizer.fossilize(dyad, in_tensor, seed_state=out_tensor)
                    except Exception as fe:
                        if count % 100 == 0 or count < 5:
                            print(f"[Harvester] Background fossilization failed: {fe}")

                if count % 100 == 0:
                    tc = metrics.get("temporal_coherence", 0) if metrics else 0
                    print(f"[Harvester] Ingested {count} dyads. Temporal Coherence: {tc:.3f}")

                await asyncio.sleep(max(delay, 0.25))
                
        except Exception as e:
            print(f"[Harvester] Training loop iteration error: {e}")
            
        # Throttle idle sleep interval: back off to 60s when idle to preserve CPU
        idle_sleep = 60.0 if count == 0 else 15.0
        await asyncio.sleep(idle_sleep)

