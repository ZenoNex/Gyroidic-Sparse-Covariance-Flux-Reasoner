# Data Pipeline

> Conversational API ingestion, runtime pressure generation, and textbook-quality filtering.

---

## 1. Conversational API Ingestor

**Source**: [`src/data/conversational_api_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/conversational_api_ingestor.py) (1,461 lines)

Unified conversational data ingestion from multiple API sources.

### Data Model

| Dataclass | Fields |
|-----------|--------|
| `ConversationTurn` | `speaker_id`, `text`, `timestamp`, `embedding`, `affordance_gradients` |
| `Conversation` | `conversation_id`, `turns[]`, `context`, `source`, `labels`, `pressure_signature` |

### Ingestors

| Class | Source | Capabilities |
|-------|--------|-------------|
| `HuggingFaceConversationalIngestor` | HF Hub API | LMSYS-chat-1m, OASST2, UltraChat. Direct API + `datasets` lib. Synthetic fallback when HF unavailable |
| `RedditConversationalIngestor` | Reddit API | OAuth2 auth, subreddit posts, threaded comments  conversation trees |
| `ConvoKitIngestor` | ConvoKit library | Labeled corpora (Wikipedia talk, Supreme Court, etc.) |

### Orchestrator

`ConversationalAPIIngestor`  coordinates all three ingestors:
- `ingest_huggingface_dataset(dataset_id, max_samples)`  parsed `Conversation[]`
- `ingest_reddit_subreddit(subreddit, max_posts)`  threaded `Conversation[]`
- `ingest_convokit_corpus(corpus_name)`  labeled `Conversation[]`
- Caching via JSON serialization to `data/conversational_cache/`

### Processor

`ConversationalDataProcessor` transforms raw conversations for the gyroidic system:
- `compute_text_embedding(text)`  `[1, dim]` via `CanonicalProjector`
- `compute_affordance_gradients(text)`  dict of soft signals (code, math, conversation, API, etc.)
- `generate_pressure_signature(conversation)`  polynomial CRT-based pressure tensor

---

## 2. Pressure Ingestor

**Source**: [`src/data/pressure_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/pressure_ingestor.py) (673 lines)

Runtime code generation for constraint forcing. **No polite APIs. No silent failures.**

### Phase Model

```mermaid
graph LR
    U["UNDISCOVERED"] --> D["DISCOVERED"]
    D --> I["INDEXED"]
    I --> M["MATERIALIZED"]
    M --> V["VERIFIED"]
    D -.->|fail| F["FAILED"]
    I -.->|fail| F
    M -.->|fail| F
```

Each source transitions through 4 phases, with code generated dynamically per phase:

| Phase | Method | Purpose |
|-------|--------|---------|
| Discover | `_generate_discover_code(source)` | Locate data sources, detect formats |
| Index | `_generate_index_code(source, state)` | Build structural index from discovered data |
| Fetch | `_generate_fetch_code(source, state)` | Retrieve and convert to constraint tensors |
| Verify | `_generate_verify_code(source, state)` | Validate constraints against expected properties |

### Key Design

- **Assume failure, prove success**: `assume_failure()`  must call `prove_success()` with evidence
- `SourceDescriptor`: grammar defining discover/index/fetch/verify patterns per source
- `force_pressure_ingestion(source_names)`  materializes across all sources
- `get_constraint_batch(batch_size)`  `[batch, dim]` tensors for gyroidic expansion

---

## 3. Textbook Filter

**Source**: [`src/data/textbook_filter.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/textbook_filter.py) (116 lines)

Topological quality filter replacing the legacy heuristic/LSTM classifier with **structural invariant admissibility**. Rather than evaluating superficial syntax via learned style, it delegates directly to [`TopologicalIngestionValidator`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/core/topological_ingestion_validator.py) (310 lines) across a shared [`PolynomialCoprimeConfig`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/core/polynomial_coprime.py).

### Quality Dimensions (Topological Invariants)

| Dimension | Invariant Check | Structural Meaning |
|-----------|-----------------|-------------------|
| `structural_honesty` | `soliton_entropy > 1e-6` | Anti-lobotomy filter; requires non-zero soliton entropy. |
| `self_contained` | `holonomic_rank >= max(1, int(0.3 * K))` | Enforces internal constraint structure against polynomial coprime basis. |
| `instructive` | `not is_lazarus_void` | Rejects data trapped in high cohomological dimension ($d_{\text{cohom}} \ge K/2$). |
| `algorithmic` | `pas_h > 0.1` | Preserves phase alignment with gyroidic manifold ($\text{PAS}_h$ resonant, not noisy). |
| `clarity` | `holonomic_rank > 0` | Guarantees rank stability across rational snapping layers. |

### Admissibility

Admissible if and only if **ALL** dimension gates pass independently:

```python
QualityReport.is_admissible = all(dimension_gates.values())
```

| Method | Purpose |
|--------|---------|
| `assess(text, source)` -> `QualityReport` | Evaluates single text across all 5 topological gates. |
| `filter_batch(texts)` -> `[{text, admissible, report}]` | Batch filtration preserving topological metadata. |
| `get_statistics(reports)` -> aggregate stats | Calculates admission rate, average soliton entropy, and holonomic rank. |

---

## 4. Sovereign Lore Ingestor (ArXiv + SearXNG)

**Source**: [`src/data/knowledge_ingestor.py`](../../../src/data/knowledge_ingestor.py)

Background slow-drip ingestion pipeline fetching high-density lore residues from ArXiv (OAI-PMH and Atom API) and the Open Web via a privacy-preserving **SearXNG** integration (with strict `robots.txt` compliance and `BeautifulSoup` content extraction).

### Fast Index Deduplication

On engine startup, instead of performing a costly $O(N)$ scan of all `.pt` files and executing `torch.load` to verify previous runs, `ArXivSovereignIngestor._load_fossilized_arxiv_ids` queries the pre-existing fast `.fossil_index.json` index (`fossilizer.fossil_index`). This eliminates start-up delays entirely.

### Dynamic Meta-State Steering

Rather than cycling hardcoded topics uniformly, the ingestor dynamically samples categories based on the reasoner's live `meta_state` trajectory:

1. **Archetypal Vector Signatures**: Every category maps deterministically to an orthogonal signature vector in engine space:
   ```python
   v = _get_category_signature(category_name)
   ```
2. **Cosine Alignment**: Computes similarities between live `meta_state` and category vectors.
3. **Softmax Sampling**: Feeds similarities into Softmax ($T=0.2$) to construct a steerable probability distribution, drawing the next ingest query.

### Active Category Corpus (Science & Humanities)

Specifically includes hard-to-find humanities and societal overlaps to maintain philosophical depth:

| Domain | ArXiv Set Identifier | Description |
|---|---|---|
| **Mathematics** | `math`, `math.LO` | General Math and Mathematical Logic |
| **Quantum Physics** | `physics:quant-ph` | Quantum Physics / Topology |
| **AI & ML** | `cs:AI` | Artificial Intelligence |
| **History of Math** | `math.HO` | History and Overview of Mathematics |
| **History of Physics** | `physics:hist-ph` | **Deep Humanities**: History/Philosophy of Physics |
| **Computers & Society** | `cs:CY` | Digital Humanities, Ethics, and Social Regulation |
| **Sociophysics** | `physics:physics.soc-ph` | Physics-based social/economic modeling |
| **Computational Linguistics** | `cs:CL` | Language and Computational Philosophy |
| **Cognitive Science** | `q-bio.NC` | Neurons, Cognition, and Emergence |
| **HCI** | `cs:HC` | Human-Computer / Sociotechnical Interaction |
| **Theoretical Econ** | `econ:TH` | Mathematical Economics |
| **Quantitative Finance** | `q-fin:GN` | General Finance / Socio-economic dynamics |

---

## 5. IVSTEncoder (Intrinsic Volume and Spectral Tensor)

**Implementation**: [`models/modular_embeddings.py`](../../../src/models/modular_embeddings.py) (via `SimpleGraphEncoder` / `IVSTEncoder`)

The `IVSTEncoder` captures non-local topological data across conversation graphs or structural topologies. Instead of simple message-passing, it maps node features into a spectral tensor representation that tracks:

1. **Intrinsic Volume**: Preserves the scale and geometric "weight" of the subgraph (e.g., density of conversation loops or logical dependencies).
2. **Spectral Tensor**: Extracts graph eigenvalues to summarize the topological "shape" without being tied to specific local connectivities. 

This enables the reasoner to intuitively understand the macro-structure of data (e.g. conversational back-and-forth density, mathematical proof depth) without performing exhaustive O(N^2) token comparisons.

---

## 6. Multi-LLM Archive Friction Harvester

**Implementation**: [`data/chatgpt_friction_harvester.py`](../../../src/data/chatgpt_friction_harvester.py)

The `ChatGPTFrictionHarvester` mines structural resistance directly from human-AI conversational datasets. Originally built solely for ChatGPT exports, it now natively supports multi-LLM conversational archives, dynamically parsing exports from **Google Takeout/Gemini, Grok, Claude, and Perplexity**. It features automatic, on-the-fly recursive parsing of raw `.json`, `.html`, and `.zip` archives directly from the `/data/service_llm_archive/` directory without requiring manual extraction. Unlike standard APIs that just extract text, this system tracks non-ergodic phenomena where conversational flow hits "friction".

### Harvester Metrics

| Metric | Description | Resolution |
|--------|-------------|------------|
| **Archetype/Character Tracking** | Detects when the AI or human adopts specific, rigid identities (`archetype_identity`). | Provides topological anchors to categorize the style of friction. |
| **Non-Ergodic Agreement** | Identifies "smooth friction" where complex, atypical resonant cavities align naturally without triggering aborts. | Learns what healthy, non-trivial agreement looks like. |
| **Dead-End Cliffs** | Tags interactions where massive user context results in a vacuous/dismissive AI response (`dead_end_cliff`). | Explicitly marks dead logic to prevent the system from learning it. |
| **Jarring Subject Shifts** | Detects abrupt context switches (Bouligand Bubbles) using Jaccard bag-of-words similarity on consecutive user messages. | Highlights topological ruptures in conversational momentum. |

---

## 7. Semantic Link Dropzone, Non-API Text Ingestion, & 137-Bin Terminal Ribbon

**Source**: [`src/ui/diegetic_terminal.html`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/ui/diegetic_terminal.html), [`src/ui/diegetic_backend.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/ui/diegetic_backend.py)

Provides an interactive, drag-and-drop and clipboard-driven ingestion portal in the Diegetic Terminal:
- **Semantic Link Ingestion**: Automatically resolves and digests ArXiv, Wikipedia, IPFS, DOIs, and web URLs.
- **Non-Link Free Text & Code Dyads**: Non-URL input strings and multi-line markdown/code snippets dropped into `#semantic-link-dropzone` bypass URL downloaders, directly engaging `DataAssociationLayer`, `GyroidicCodec`, and `DyadFossilizer` to mint permanent associative dyads.
- **Extended Linguistic Charset**: Preserves full Greek alphabets, mathematical operators, and agglutinative Voynich bracket notations without character truncation or flattening.
- **137-Bin Pusafiliacrimonto Spectral Ribbon & Dynamic `#love-display`**: Upgrades `#spectral-ribbon` (`initRibbon`, `updateRibbon`, `fingerprintToVector`) from 96 bins to **137 bins** (`0..31` L/R, `32..63` Cr/G, `64..95` Cb/B, `96..127` Pusafiliacrimonto luminance/valence harmonics, `128..136` edge/curvature/Cayley singularity bands) and replaces the static `L: 3.127` header text with a live Pusafiliacrimonto spectral summary, while preserving 96-dim `{L, Cr, Cb}` compatibility in `DiegeticPhysicsEngine._build_fp_bias()` / `fingerprint_proj`.

## 8. Open Science Ingestor

**Source**: [`src/data/open_science_ingestor.py`](../../../src/data/open_science_ingestor.py)

The `OpenScienceIngestor` integrates high-density scientific datasets (including LIGO strain streams and EuropePMC paper queries) into the reasoner's manifold.

### Dynamic Modality Handling
- **LIGO Strain Integration**: Fetches real gravitational wave strain time-series data from GWOSC APIs. If offline or missing dependencies, it falls back to a prime-ladder Chebyshev-Chebyshev oscillator simulation.
- **EuropePMC Integration**: Retrieves full text metadata from open-access PMC literature databases for scientific text filtering.
- **Hardware-Sovereign Fallbacks**: All ingestion failures trigger high-fidelity deterministic simulations rather than silent bypasses, preserving local substrate stability.


## 9. Data Ingestion & Parsing Pipelines

This section was auto-generated to document classes discovered in the codebase that were previously floating free from the architectural map.

### `ConstraintDataset`
**Location:** [`src/training/trainer.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/training/trainer.py)

**Description:**
Dataset wrapping constraint tensors for gyroidic training loops.

---

### `DatasetInfo`
**Location:** [`src/data/local_data_loader.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/local_data_loader.py)

**Description:**
Metadata about a discovered local dataset.

---

### `GltfSplatIngestionPipeline`
**Location:** [`src/data/gltf_splat_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/gltf_splat_ingestor.py)

**Description:**
Ingestion pipeline for 3D Gaussian splat and GLTF mesh data.

---

### `GoogleCloudIngestor`
**Location:** [`src/data/google_cloud_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/google_cloud_ingestor.py)

**Description:**
Ingestor for Google Cloud Platform services. Provides specialized methods for BigQuery and GCS data extraction.

---

### `GoogleDriveIngestor`
**Location:** [`src/data/google_drive_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/google_drive_ingestor.py)

**Description:**
Ingestor for Google Drive content. Provides functionality to list folders, filter for "Nutrient" shards, and download content for manifold integration.

---

### `InvestorNewsIngestor`
**Location:** [`src/core/investor_news_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/core/investor_news_ingestor.py)

**Description:**
News feed ingestor extracting market sentiment signals and macro sentiment tensors.

---

### `LocalDatasetIngestor`
**Location:** [`src/data/local_dataset_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/local_dataset_ingestor.py)

**Description:**
Ingestor for local assets found in DeepLearningStudio paths.

---

### `MCAReader`
**Location:** [`src/data/minecraft_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/minecraft_ingestor.py)

**Description:**
Anvil region file (.mca) parser.
Reads region file headers and decompresses specific chunk NBT compounds.

---

### `MinecraftIngestionPipeline`
**Location:** [`src/data/minecraft_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/minecraft_ingestor.py)

**Description:**
Coordinates region file scans, script extractions, and spatial voxel projections while preserving the caller-supplied `PolynomialCoprimeConfig` across `TopologicalIngestionValidator` and `VoxelSpectralProjector`.
Fuses spatial NBT/Block parameters with textual scripts as Voxel-Text Dyads (`JarModExtractor._parse_zip` extracts bounded `.lua`, `.txt`, `.json`, `.cfg`, and `.prop` entries alongside `MOD_SIGNATURE` and `RAW_BYTE_STRUCT`).
Feeds directly into the cleanroom mechanics suite ([`src/environment/cleanroom_mechanics.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/environment/cleanroom_mechanics.py)):
- Extracted chest `Items` NBT compounds map string `id` deterministically via `hashlib.blake2s(..., digest_size=4)` to integer `ItemStack.item_id` (preserving `Count` and `tag` in `ItemMetadata`) and serialize into [`ExpandedInventorySystem`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/environment/cleanroom_mechanics.py) (`results["expanded_inventory"]`).
- Paletted voxel chunk grids supply spatial ground-truth for [`ResourceDistributionInspector`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/environment/cleanroom_mechanics.py) Chebyshev depth distributions.
- Sign tile-entity `(x, y, z)` coordinates and `level.dat` `Player`/`Pos` spawn and death coordinates populate [`JourneyTopoRadar`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/environment/cleanroom_mechanics.py) (`add_waypoint`, `record_death_fossil`, `results["topo_radar"]`).

---

### `NBTReader`
**Location:** [`src/data/minecraft_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/minecraft_ingestor.py)

**Description:**
Stream-based decoder for Named Binary Tag (NBT) format.
Supports all tag types, lists, compounds, and array payloads, preserving full nested metadata dictionaries for [`ItemMetadata`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/environment/cleanroom_mechanics.py) and [`ItemStack`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/environment/cleanroom_mechanics.py) containers without lossy flattening.

---

### `SimpleTemporalDataset`
**Location:** [`src/training/enhanced_temporal_training.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/training/enhanced_temporal_training.py)

**Description:**
Simple temporal dataset for testing.

---

### `SovereignConversationalIngestor`
**Location:** [`src/data/conversational_api_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/conversational_api_ingestor.py)

**Description:**
Sovereign Ingestor Hub for zero-auth and cloud-sourced data.

Integrates Stack Exchange, HN, Drive, and GCP manifolds into
the Reasoner's unified conversational pipeline.

---

### `SovereignIngestor`
**Location:** [`src/data/sovereign_ingestor.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/data/sovereign_ingestor.py)

**Description:**
Orchestrator for zero-auth "Sovereign" data sources and immutable local datasets.

Bypasses centralized platform constraints in favor of direct API access (Hacker News Firebase, Stack Exchange) and local repository snapshots:
- **IRC Log Ingestion:** Fuzzy decoding (`latin-1` / `utf-8`) preserving topological friction across unmapped IRC byte sequences.
- **MADOC Snapshot Ingestion:** Multi-format ingestion (Parquet, JSONL, JSON, CSV) from the Multi-Platform Aggregated Dataset of Online Communities (Reddit, Voat, Bluesky, Koo). Reconstructs conversation thread hierarchies from parent-child post linkages and extracts linguistic complexity metrics under Option D.

---

### `TopologicalIngestionValidator`
**Location:** [`src/core/topological_ingestion_validator.py`](file:///d:/programming/python/Gyroidic%20Sparse%20Covariance%20Flux%20Reasoner/src/core/topological_ingestion_validator.py)

**Description:**
Deterministic topological gate for the ingestion boundary.

Replaces:
- TextbookFilter LSTM classifier (learned, probabilistic)
- SparseRepunitProbe at wrong position (fixed-threshold, arithmetic)
- Bastardized VoynichLinguist in minecraft_ingestor (zero-vector input)
- Missing validation in diegetic_backend bimodal panels

Validates by computing structural rank of data against the active
polynomial coprime configuration. Sterile data (low rank, low soliton
entropy, high cohomological dimension) is refused at the door.

---



## 10. Open Rolling Cache Orbital Telemetry & Decentralized P2P DHT

**Sources**: 
- [`src/data/sovereign_ingestor.py`](../../../src/data/sovereign_ingestor.py) (`SovereignIngestor.ingest_orbital_stac_telemetry`, `normalize_differential_telemetry`)
- [`src/data/economic_news_linker.py`](../../../src/data/economic_news_linker.py) (`EconomicAgentLinker.evaluate_physical_telemetry_arbitrage`)
- [`src/data/universal_topology_converter.py`](../../../src/data/universal_topology_converter.py) (`UniversalTopologyConverter.ingest_bep_dht_metadata`)

### Public Cached Orbital Feeds (No Private Downlinks Required)
To capture physical macroeconomic realities without relying on delayed, heavily managed centralized financial reports or fragile private ground stations, the system ingests open cached Cloud-Optimized GeoTIFFs (COGs) and STAC catalog items:
- **Sentinel-5P TROPOMI (`sentinel-5p-l2-netcdf`)**: Daily tropospheric $\text{NO}_2$ and $\text{CH}_4$ (methane) column densities measuring regional industrial throughput, petrochemical refining, and flaring.
- **Sentinel-1 SAR (`sentinel-1-grd`)**: Cloud-penetrating C-band synthetic aperture radar providing vessel counts, maritime chokepoint backlogs, and port container dwell times.
- **VIIRS DNB (`viirs-dnb`)**: Daily nocturnal radiance composites tracking electric grid stability, blackout recoveries, and urban economic density.
- **Sentinel-2 L2A & Landsat 8/9**: Surface reflectance and floating roof tank crescent shadows.

### Epistemic Rules for Satellite Telemetry
1. **Instrument Gain Drift Subtraction**: Ambient ground reference is subtracted from target proxy pixels before evaluation.
2. **Target Ontology Routing**: Physical volumes route exclusively to infrastructure landlords (PAA, EPD, ENB, port authorities, regional refiners) rather than speculative derivative futures (WTI, SPY, freight spot rates).
3. **Wobble-to-Noise Epistemic Veto**: If measurement uncertainty exceeds weekly physical wobble ($\sigma \ge \text{wobble}$), the system emits a `Topological Refusal (NaN)` rather than committing ungrounded noise.

### Decentralized P2P DHT Swarm Ingestion (BEP 51, BEP 9, BEP 10, BEP 52)
The reasoner ingests rolling swarm announcements across BitTorrent Distributed Hash Tables without downloading full file payloads:
- **BEP 51**: DHT Infohash Indexing and scrape telemetry.
- **BEP 9 / BEP 10**: Extension protocol handshake and `ut_metadata` descriptor exchange.
- **BEP 52**: BitTorrent v2 hybrid SHA-256 infohash support.
- **Prime-Stride UFSC Sieve**: Folds 1D announcement streams into prime widths (including $p = 197$) to extract steganographic solitons and filter ergodic slop.

---

## 11. Rehybridization Addendum (2026-11-13)

- **Feeler Cache Fix**: [`HardwareMonitor.probe_compute_feelers()`](../../../src/core/hardware_monitor.py) now caches its 1.0s TTL result instead of returning early before `_feelers_cache` assignment.
- **Unified Meta-State & Democratic Steering**: `ArXivSovereignIngestor` (`ingest_latest_math`, `start_sovereign_loop`), `SovereignConversationalIngestor._steer_selection`, and `InvestorNewsIngestor.ingest_market_topologies` now steer using `compute_bounded_correlation` + `LazarusSoftmax` with live `pas_h` / `prev_pas` and `HardwareMonitor.get_instance().probe_compute_feelers()` gating.
- **Singleton & Feeler Gating**: `SovereignIngestor`, `OpenScienceIngestor`, and `ChatGPTFrictionHarvester` now use `HardwareMonitor.get_instance()` and respect `t_rfc_stall_detected`, `thermal_spike_detected`, `memory_pressure_detected`, and `community_offload_recommended`.
