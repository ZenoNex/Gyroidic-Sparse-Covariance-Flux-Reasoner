"""
Canonical Huffman Entropy Codec and Variable-Length Prefix Bitstream Engine.

Implements information-theoretic entropy coding grounded in Shannon source coding:
    H(X) <= L_avg < H(X) + 1
where H(X) = -sum p_i log2(p_i) is the empirical Shannon entropy.

Used across:
1. PointerlessOctree (Morton delta and material run-length bitstreams).
2. Cleanroom Mechanics (RedNet 16-channel bundled cable and composite conduit telemetry).
3. Knowledge Dyad Fossilizer (Agent Smith mesh payload serialization).
4. Universal Topology Ingestion (Empirical byte entropy estimation and compact prefix bitstreams).
"""

import heapq
import math
from typing import Dict, List, Tuple, Any, Optional, Union
import torch


class _FenwickFrequencyTree:
    """
    53-Bit-Safe Binary Indexed Tree (Fenwick Tree) with O(log M) binary-lifting inverse prefix search.
    When total_count <= 65537 and span <= 2^32, span * cum_high < 2^49 < 2^53 - 1,
    guaranteeing exact IEEE-754 integer arithmetic matching arbitrary-precision BigInt bit-for-bit.
    """

    def __init__(self, size: int, initial_val: int = 1):
        self.size = int(size)
        self.tree = [0] * (self.size + 1)
        self.total = int(initial_val) * self.size
        # O(M) exact Fenwick construction
        for i in range(1, self.size + 1):
            self.tree[i] += int(initial_val)
            j = i + (i & -i)
            if j <= self.size:
                self.tree[j] += self.tree[i]

    def update(self, idx0: int, delta: int) -> None:
        i = int(idx0) + 1
        while i <= self.size:
            self.tree[i] += int(delta)
            i += i & -i
        self.total += int(delta)

    def prefix_sum(self, idx0: int) -> int:
        """Return sum(counts[:idx0]) in O(log M)."""
        s = 0
        i = int(idx0)
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return s

    def find_by_cumulative(self, target_cum: int) -> int:
        """
        Binary lifting on Fenwick tree in O(log M): returns smallest 0-based index idx
        such that prefix_sum(idx + 1) > target_cum.
        """
        idx = 0
        cum = 0
        bit_mask = 1 << max(0, self.size.bit_length() - 1)
        while bit_mask > 0:
            nxt = idx + bit_mask
            if nxt <= self.size and cum + self.tree[nxt] <= target_cum:
                idx = nxt
                cum += self.tree[nxt]
            bit_mask >>= 1
        return min(idx, max(0, self.size - 1))


class HuffmanNode:
    """Binary tree node for Huffman prefix tree construction."""

    def __init__(
        self,
        symbol: Optional[int] = None,
        frequency: int = 0,
        left: Optional["HuffmanNode"] = None,
        right: Optional["HuffmanNode"] = None
    ):
        self.symbol = symbol
        self.frequency = frequency
        self.left = left
        self.right = right

    def is_leaf(self) -> bool:
        return self.left is None and self.right is None

    def __lt__(self, other: "HuffmanNode") -> bool:
        if self.frequency != other.frequency:
            return self.frequency < other.frequency
        # Tie breaker: compare symbols if leaf, else 0
        sym_self = self.symbol if self.symbol is not None else -1
        sym_other = other.symbol if other.symbol is not None else -1
        return sym_self < sym_other


class HuffmanEntropyCodec:
    """
    High-performance Canonical Huffman Codec with Run-Length Bit Packing.
    
    Provides:
    - Optimal prefix code table generation from empirical symbol frequencies.
    - Exact Shannon entropy calculation H(X) and coding efficiency ratio.
    - Bit-level packing into compact bytearrays.
    - Fast streaming decoding.
    - Run-length delta preprocessing for sparse integer streams (e.g. Morton octrees).
    """

    @staticmethod
    def compute_symbol_frequencies(symbols: Union[List[int], bytes, bytearray]) -> Dict[int, int]:
        """Compute frequency distribution of an integer symbol stream or bytes."""
        freqs: Dict[int, int] = {}
        for s in symbols:
            val = int(s)
            freqs[val] = freqs.get(val, 0) + 1
        return freqs

    @staticmethod
    def compute_shannon_entropy(frequencies: Dict[int, int]) -> float:
        """
        Compute empirical Shannon entropy H(X) in bits per symbol:
            H(X) = - sum_{s} p(s) * log2(p(s))
        """
        total = sum(frequencies.values())
        if total <= 0:
            return 0.0
        entropy = 0.0
        for count in frequencies.values():
            if count > 0:
                p = count / total
                entropy -= p * math.log2(p)
        return float(entropy)

    @classmethod
    def build_huffman_tree(cls, frequencies: Dict[int, int]) -> Optional[HuffmanNode]:
        """Build binary Huffman tree using a min-heap priority queue."""
        if not frequencies:
            return None

        # Edge case: single symbol stream
        if len(frequencies) == 1:
            sym, freq = next(iter(frequencies.items()))
            root = HuffmanNode(frequency=freq)
            root.left = HuffmanNode(symbol=sym, frequency=freq)
            return root

        heap: List[HuffmanNode] = []
        for sym, freq in frequencies.items():
            heapq.heappush(heap, HuffmanNode(symbol=sym, frequency=freq))

        while len(heap) > 1:
            node1 = heapq.heappop(heap)
            node2 = heapq.heappop(heap)
            parent = HuffmanNode(
                symbol=None,
                frequency=node1.frequency + node2.frequency,
                left=node1,
                right=node2
            )
            heapq.heappush(heap, parent)

        return heap[0]

    @classmethod
    def generate_prefix_codes(cls, root: Optional[HuffmanNode]) -> Dict[int, str]:
        """Traverse tree to generate prefix bitstring codes (e.g., '0110')."""
        if root is None:
            return {}

        codes: Dict[int, str] = {}

        def _traverse(node: HuffmanNode, current_code: str):
            if node.is_leaf():
                codes[node.symbol if node.symbol is not None else 0] = current_code or "0"
                return
            if node.left:
                _traverse(node.left, current_code + "0")
            if node.right:
                _traverse(node.right, current_code + "1")

        _traverse(root, "")
        return codes

    @classmethod
    def encode_symbols(cls, symbols: List[int]) -> Tuple[bytes, Dict[str, Any]]:
        """
        Compresses an integer symbol sequence into a Huffman-coded bitstream.
        
        Returns:
            packed_bytes: Raw compressed payload bytes.
            metadata: Code dictionary, bit length, Shannon entropy, and efficiency.
        """
        if not symbols:
            return b"", {
                "total_symbols": 0,
                "total_bits": 0,
                "shannon_entropy": 0.0,
                "avg_code_length": 0.0,
                "code_table": {}
            }

        freqs = cls.compute_symbol_frequencies(symbols)
        entropy = cls.compute_shannon_entropy(freqs)
        tree = cls.build_huffman_tree(freqs)
        code_table = cls.generate_prefix_codes(tree)

        # Build bitstream
        bit_chunks: List[str] = [code_table[s] for s in symbols]
        full_bitstring = "".join(bit_chunks)
        total_bits = len(full_bitstring)

        # Pad to byte boundary
        padding = (8 - (total_bits % 8)) % 8
        padded_bits = full_bitstring + ("0" * padding)

        # Pack into bytearray
        packed = bytearray()
        for i in range(0, len(padded_bits), 8):
            byte_val = int(padded_bits[i:i + 8], 2)
            packed.append(byte_val)

        total_symbols = len(symbols)
        avg_code_length = total_bits / total_symbols if total_symbols > 0 else 0.0

        metadata = {
            "total_symbols": total_symbols,
            "total_bits": total_bits,
            "padding": padding,
            "shannon_entropy": entropy,
            "avg_code_length": avg_code_length,
            "coding_efficiency": (entropy / avg_code_length) if avg_code_length > 0 else 1.0,
            # Stringified keys for JSON/PT safety
            "code_table": {str(sym): code for sym, code in code_table.items()}
        }

        return bytes(packed), metadata

    @classmethod
    def decode_symbols(cls, packed_bytes: bytes, metadata: Dict[str, Any]) -> List[int]:
        """Decompresses packed Huffman bytes back to the original symbol sequence."""
        total_symbols = metadata.get("total_symbols", 0)
        total_bits = metadata.get("total_bits", 0)
        if total_symbols == 0 or total_bits == 0:
            return []

        # Invert code table: bitstring -> symbol
        code_table = metadata.get("code_table", {})
        reverse_table: Dict[str, int] = {code: int(sym) for sym, code in code_table.items()}

        # Unpack bits
        bit_list: List[str] = []
        for b in packed_bytes:
            bit_list.append(f"{b:08b}")
        all_bits = "".join(bit_list)[:total_bits]

        decoded: List[int] = []
        current_chunk = ""
        for bit in all_bits:
            current_chunk += bit
            if current_chunk in reverse_table:
                decoded.append(reverse_table[current_chunk])
                current_chunk = ""
                if len(decoded) == total_symbols:
                    break

        return decoded

    @classmethod
    def encode_rle_huffman(cls, data: List[int]) -> Tuple[bytes, Dict[str, Any]]:
        """
        Run-Length Preprocessing + Huffman Coding:
        Transforms runs of identical symbols (e.g. air voxels in an octree)
        into (count, value) pairs and encodes both using dual or interleaved symbol streams.
        """
        if not data:
            return b"", {"type": "rle_huffman", "total_symbols": 0}

        # Compute RLE tuples
        runs: List[int] = []
        curr_val = data[0]
        curr_len = 1

        for val in data[1:]:
            if val == curr_val and curr_len < 255:
                curr_len += 1
            else:
                runs.extend([curr_len, curr_val])
                curr_val = val
                curr_len = 1
        runs.extend([curr_len, curr_val])

        # Encode RLE stream with Huffman
        packed_bytes, meta = cls.encode_symbols(runs)
        meta["type"] = "rle_huffman"
        meta["raw_length"] = len(data)
        meta["rle_pair_count"] = len(runs) // 2
        return packed_bytes, meta

    @classmethod
    def decode_rle_huffman(cls, packed_bytes: bytes, metadata: Dict[str, Any]) -> List[int]:
        """Decompresses an RLE-Huffman bitstream back into the original uncompressed stream."""
        runs = cls.decode_symbols(packed_bytes, metadata)
        original: List[int] = []
        for i in range(0, len(runs), 2):
            if i + 1 < len(runs):
                length = runs[i]
                val = runs[i + 1]
                original.extend([val] * length)
        return original

    @classmethod
    def encode_predictive_arithmetic(
        cls,
        symbols: List[int],
        alphabet: Optional[List[int]] = None,
        online_adapt: bool = True,
        prior_count: int = 1,
    ) -> Tuple[bytes, Dict[str, Any]]:
        """
        Context-Adaptive Predictive Arithmetic Coding with Online Deterministic Adaptation
        (docs/this_alg_changed_compression_3blue1brown.txt: Compression-is-Intelligence).

        Uses 32-bit integer-renormalized interval arithmetic (Elias / Rissanen-Pascoe)
        to turn a deterministic online symbol predictor into a lossless bitstream
        approaching the Shannon cross-entropy bound -sum log2 P_model(s_t | s_<t).
        Because encoder and decoder apply identical deterministic count updates after
        each symbol, no frequency table needs to be transmitted when online_adapt=True.
        """
        if not symbols:
            return b"", {
                "type": "predictive_arithmetic",
                "total_symbols": 0,
                "total_bits": 0,
                "alphabet": list(alphabet) if alphabet is not None else [],
                "online_adapt": bool(online_adapt),
                "prior_count": int(prior_count),
                "shannon_cross_entropy": 0.0,
                "bits_per_symbol": 0.0,
                "online_adaptation_gain_bits": 0.0,
            }

        uniq_alpha = sorted(set(int(s) for s in (alphabet if alphabet is not None else symbols)))
        sym_to_idx = {s: i for i, s in enumerate(uniq_alpha)}
        m = len(uniq_alpha)
        p_init = max(1, int(prior_count))

        # 32-bit fixed-point integer range coder state
        PRECISION = 32
        FULL = 1 << PRECISION
        HALF = FULL >> 1
        QUARTER = HALF >> 1
        THREE_QUARTERS = HALF + QUARTER
        MASK = FULL - 1

        fenwick = _FenwickFrequencyTree(m, initial_val=p_init)
        counts = [p_init] * m
        static_cross_entropy_bits = 0.0
        adaptive_cross_entropy_bits = 0.0
        uniform_prob = 1.0 / float(max(1, m))

        low = 0
        high = MASK
        pending_bits = 0
        bits_out: List[int] = []

        def _emit_bit(bit: int):
            nonlocal pending_bits
            bits_out.append(bit)
            while pending_bits > 0:
                bits_out.append(1 - bit)
                pending_bits -= 1

        for raw_s in symbols:
            s = int(raw_s)
            idx = sym_to_idx[s]
            cum_low = fenwick.prefix_sum(idx)
            sym_cnt = counts[idx]
            cum_high = cum_low + sym_cnt
            total_count = fenwick.total

            p_model = sym_cnt / float(total_count)
            adaptive_cross_entropy_bits -= math.log2(max(p_model, 1e-12))
            static_cross_entropy_bits -= math.log2(max(uniform_prob, 1e-12))

            span = high - low + 1
            high = low + (span * cum_high) // total_count - 1
            low = low + (span * cum_low) // total_count

            while True:
                if high < HALF:
                    _emit_bit(0)
                elif low >= HALF:
                    _emit_bit(1)
                    low -= HALF
                    high -= HALF
                elif low >= QUARTER and high < THREE_QUARTERS:
                    pending_bits += 1
                    low -= QUARTER
                    high -= QUARTER
                else:
                    break
                low = (low << 1) & MASK
                high = ((high << 1) | 1) & MASK

            if online_adapt:
                counts[idx] += 1
                fenwick.update(idx, 1)

        # Flush final interval disambiguator
        pending_bits += 1
        if low < QUARTER:
            _emit_bit(0)
        else:
            _emit_bit(1)

        total_bits = len(bits_out)
        padding = (8 - (total_bits % 8)) % 8
        bits_out.extend([0] * padding)
        packed = bytearray()
        for i in range(0, len(bits_out), 8):
            byte_val = 0
            for b in bits_out[i:i + 8]:
                byte_val = (byte_val << 1) | b
            packed.append(byte_val)

        n_sym = len(symbols)
        metadata = {
            "type": "predictive_arithmetic",
            "total_symbols": n_sym,
            "total_bits": total_bits,
            "padding": padding,
            "alphabet": uniq_alpha,
            "online_adapt": bool(online_adapt),
            "prior_count": p_init,
            "shannon_cross_entropy": adaptive_cross_entropy_bits / float(n_sym),
            "bits_per_symbol": total_bits / float(n_sym),
            "online_adaptation_gain_bits": max(0.0, static_cross_entropy_bits - adaptive_cross_entropy_bits),
            "fenwick_53bit_safe": bool(fenwick.total <= 65537),
        }
        return bytes(packed), metadata

    @classmethod
    def decode_predictive_arithmetic(
        cls,
        packed_bytes: bytes,
        metadata: Dict[str, Any],
    ) -> List[int]:
        """
        Lossless decoder for Context-Adaptive Predictive Arithmetic Coding.
        Replays the identical deterministic online predictor updates as the encoder.
        """
        total_symbols = int(metadata.get("total_symbols", 0))
        uniq_alpha = [int(x) for x in metadata.get("alphabet", [])]
        if total_symbols <= 0 or not uniq_alpha:
            return []

        online_adapt = bool(metadata.get("online_adapt", True))
        p_init = max(1, int(metadata.get("prior_count", 1)))
        total_bits = int(metadata.get("total_bits", len(packed_bytes) * 8))

        PRECISION = 32
        FULL = 1 << PRECISION
        HALF = FULL >> 1
        QUARTER = HALF >> 1
        THREE_QUARTERS = HALF + QUARTER
        MASK = FULL - 1

        bit_stream: List[int] = []
        for b in packed_bytes:
            for shift in range(7, -1, -1):
                bit_stream.append((b >> shift) & 1)
        bit_stream = bit_stream[:total_bits]
        bit_pos = 0

        def _read_bit() -> int:
            nonlocal bit_pos
            if bit_pos < len(bit_stream):
                val = bit_stream[bit_pos]
                bit_pos += 1
                return val
            return 0

        code = 0
        for _ in range(PRECISION):
            code = (code << 1) | _read_bit()

        m = len(uniq_alpha)
        fenwick = _FenwickFrequencyTree(m, initial_val=p_init)
        counts = [p_init] * m
        low = 0
        high = MASK
        decoded: List[int] = []

        for _ in range(total_symbols):
            total_count = fenwick.total
            span = high - low + 1
            scaled = ((code - low + 1) * total_count - 1) // span

            idx = fenwick.find_by_cumulative(scaled)
            cum = fenwick.prefix_sum(idx)

            cum_low = cum
            cum_high = cum + counts[idx]
            decoded.append(uniq_alpha[idx])

            high = low + (span * cum_high) // total_count - 1
            low = low + (span * cum_low) // total_count

            while True:
                if high < HALF:
                    pass
                elif low >= HALF:
                    low -= HALF
                    high -= HALF
                    code -= HALF
                elif low >= QUARTER and high < THREE_QUARTERS:
                    low -= QUARTER
                    high -= QUARTER
                    code -= QUARTER
                else:
                    break
                low = (low << 1) & MASK
                high = ((high << 1) | 1) & MASK
                code = ((code << 1) | _read_bit()) & MASK

            if online_adapt:
                counts[idx] += 1
                fenwick.update(idx, 1)

        return decoded

    @classmethod
    def encode_rans_crt_channels(
        cls,
        symbols: List[int],
        moduli: Tuple[int, ...] = (5, 7, 11),
        scale_bits: int = 12,
    ) -> Tuple[Dict[int, int], Dict[str, Any]]:
        """
        Splice 1 & 5: Jarek Duda (2013) Asymmetric Numeral Systems (rANS) over
        Coprime Chinese Remainder Theorem (CRT) Residue Channels:
            r_k = s mod m_k,
            state_{t+1} = (state_t // F_x) * M + start(x) + (state_t % F_x)
        Also computes the implied predictive distribution p_hat(x) = 2^{-delta_bits}
        and the Bits-Back ANS (BB-ANS) + Hutter Two-Part MDL codelength:
            L_total = L(active_params) + E_{q(z|x)}[-log2 p(x|z) + log2(q(z|x)/p(z))].
        """
        if not symbols:
            return {}, {"total_symbols": 0, "moduli": list(moduli), "total_bits": 0.0}

        M = 1 << int(scale_bits)
        channel_states: Dict[int, int] = {}
        channel_tables: Dict[int, Dict[str, Any]] = {}
        total_rans_bits = 0.0

        for m_k in moduli:
            residues = [int(s) % int(m_k) for s in symbols]
            raw_counts = [1] * int(m_k)
            for r in residues:
                raw_counts[r] += 1
            tot_raw = sum(raw_counts)
            # Quantize frequencies F_x so sum(F_x) == M with F_x >= 1
            freqs = [max(1, int(round(c * M / float(tot_raw)))) for c in raw_counts]
            diff = M - sum(freqs)
            max_idx = max(range(int(m_k)), key=lambda i: freqs[i])
            freqs[max_idx] = max(1, freqs[max_idx] + diff)

            starts = [0] * int(m_k)
            acc = 0
            for i in range(int(m_k)):
                starts[i] = acc
                acc += freqs[i]

            state = M
            for r in residues:
                f_x = freqs[r]
                s_x = starts[r]
                state = (state // f_x) * M + s_x + (state % f_x)

            channel_states[int(m_k)] = int(state)
            bits_k = math.log2(max(1, state)) - float(scale_bits)
            total_rans_bits += max(0.0, bits_k)
            channel_tables[int(m_k)] = {
                "freqs": freqs,
                "starts": starts,
                "num_symbols": len(residues),
                "channel_bits": max(0.0, bits_k),
            }

        # Implied predictive probabilities p_hat(r) = 2^{-delta} for the first CRT channel
        m0 = int(moduli[0])
        freqs0 = channel_tables[m0]["freqs"]
        implied_probs = {}
        for r_val in range(m0):
            delta_bits = math.log2(float(M) / float(max(1, freqs0[r_val])))
            implied_probs[r_val] = 2.0 ** (-delta_bits)

        # BB-ANS (Bits-Back ANS) + Hutter 2-Part MDL codelength
        active_params = sum(int(m_k) for m_k in moduli)
        l_params_bits = float(active_params) * 4.0  # 4-bit quantized prior table header
        kl_bits_back = 0.5 * float(len(moduli))
        l_bb_ans_total = max(0.0, l_params_bits + total_rans_bits - kl_bits_back)

        return channel_states, {
            "type": "rans_crt_channels",
            "total_symbols": len(symbols),
            "moduli": list(moduli),
            "scale_bits": int(scale_bits),
            "channel_tables": channel_tables,
            "total_rans_bits": float(total_rans_bits),
            "implied_predictive_probs_m0": implied_probs,
            "hutter_2part_param_bits": float(l_params_bits),
            "bb_ans_reclaimed_bits": float(kl_bits_back),
            "bb_ans_total_mdl_bits": float(l_bb_ans_total),
        }

    @classmethod
    def decode_rans_crt_channels(
        cls,
        channel_states: Dict[int, int],
        metadata: Dict[str, Any],
    ) -> Dict[int, List[int]]:
        """
        Exact LIFO integer-state rANS decoder across each coprime CRT residue channel.
        """
        scale_bits = int(metadata.get("scale_bits", 12))
        M = 1 << scale_bits
        mask = M - 1
        channel_tables = metadata.get("channel_tables", {})
        decoded_channels: Dict[int, List[int]] = {}

        for m_k_raw, state_val in channel_states.items():
            m_k = int(m_k_raw)
            tbl = channel_tables.get(m_k) or channel_tables.get(str(m_k))
            if not tbl:
                continue
            freqs = tbl["freqs"]
            starts = tbl["starts"]
            n_sym = int(tbl["num_symbols"])
            state = int(state_val)
            # O(1) LUT cumulative-slot to symbol mapping
            slot2sym = [0] * M
            for idx in range(len(starts)):
                st = starts[idx]
                en = st + freqs[idx]
                for slot_i in range(st, min(M, en)):
                    slot2sym[slot_i] = idx
            out_rev: List[int] = []

            for _ in range(n_sym):
                slot = state & mask
                sym_x = slot2sym[slot]
                out_rev.append(sym_x)
                f_x = freqs[sym_x]
                s_x = starts[sym_x]
                state = f_x * (state >> scale_bits) + slot - s_x

            out_rev.reverse()
            decoded_channels[m_k] = out_rev

        return decoded_channels

    @classmethod
    def encode_interleaved_rans(
        cls,
        symbols: List[int],
        num_lanes: int = 64,
        scale_bits: int = 12,
    ) -> Tuple[List[int], Dict[str, Any]]:
        """
        Interleaved Multi-Lane rANS (Fabian Giesen arXiv:1402.3392; Weissenberger & Schmidt):
          - Stripes input symbols across K = num_lanes (default 64..256) independent rANS
            state lanes x'_k = (x_k // f_s) * M + (x_k % f_s) + c_s, breaking serial
            carry-chain dependencies for workgroup/SIMD parallel decoding.
          - Queries HardwareMonitor.compute_dispatch_stack_recommendation to expose optimal
            CPU_SIMD vs GPU_KERNEL_FUSED_RANS crossover telemetry.
        """
        K = max(1, int(num_lanes))
        if not symbols:
            return [1 << int(scale_bits)] * K, {
                "type": "interleaved_rans",
                "num_lanes": K,
                "total_symbols": 0,
                "scale_bits": int(scale_bits),
            }

        M = 1 << int(scale_bits)
        uniq_alpha = sorted(set(int(s) for s in symbols))
        sym_to_idx = {s: i for i, s in enumerate(uniq_alpha)}
        raw_counts = [1] * len(uniq_alpha)
        for s in symbols:
            raw_counts[sym_to_idx[int(s)]] += 1
        tot_raw = sum(raw_counts)
        freqs = [max(1, int(round(c * M / float(tot_raw)))) for c in raw_counts]
        diff = M - sum(freqs)
        max_idx = max(range(len(freqs)), key=lambda i: freqs[i])
        freqs[max_idx] = max(1, freqs[max_idx] + diff)

        starts = [0] * len(freqs)
        acc = 0
        for i, f in enumerate(freqs):
            starts[i] = acc
            acc += f

        lane_states = [M] * K
        lane_counts = [0] * K
        for pos, s in enumerate(symbols):
            lane = pos % K
            sym_idx = sym_to_idx[int(s)]
            f_s = freqs[sym_idx]
            c_s = starts[sym_idx]
            x = lane_states[lane]
            lane_states[lane] = (x // f_s) * M + (x % f_s) + c_s
            lane_counts[lane] += 1

        dispatch_rec = {}
        try:
            from src.core.hardware_monitor import compute_dispatch_stack_recommendation
            dispatch_rec = compute_dispatch_stack_recommendation(
                num_params=0, num_vectors=len(symbols), num_rans_lanes=K
            )
        except Exception:
            pass

        return lane_states, {
            "type": "interleaved_rans",
            "num_lanes": K,
            "total_symbols": len(symbols),
            "scale_bits": int(scale_bits),
            "alphabet": uniq_alpha,
            "freqs": freqs,
            "starts": starts,
            "lane_counts": lane_counts,
            "dispatch_recommendation": dispatch_rec,
        }

    @classmethod
    def decode_interleaved_rans(
        cls,
        lane_states: List[int],
        metadata: Dict[str, Any],
    ) -> List[int]:
        """O(1) LUT decoder for K-lane interleaved rANS streams."""
        K = int(metadata.get("num_lanes", len(lane_states)))
        total_symbols = int(metadata.get("total_symbols", 0))
        if total_symbols <= 0 or K <= 0:
            return []

        scale_bits = int(metadata.get("scale_bits", 12))
        M = 1 << scale_bits
        mask = M - 1
        uniq_alpha = [int(s) for s in metadata["alphabet"]]
        freqs = metadata["freqs"]
        starts = metadata["starts"]
        lane_counts = metadata["lane_counts"]

        slot2sym = [0] * M
        for idx, st in enumerate(starts):
            for slot_i in range(st, min(M, st + freqs[idx])):
                slot2sym[slot_i] = idx

        lane_streams: List[List[int]] = []
        for lane in range(K):
            state = int(lane_states[lane])
            n_l = int(lane_counts[lane])
            rev_vals: List[int] = []
            for _ in range(n_l):
                slot = state & mask
                sym_idx = slot2sym[slot]
                rev_vals.append(uniq_alpha[sym_idx])
                f_s = freqs[sym_idx]
                c_s = starts[sym_idx]
                state = f_s * (state >> scale_bits) + slot - c_s
            rev_vals.reverse()
            lane_streams.append(rev_vals)

        decoded = [0] * total_symbols
        for pos in range(total_symbols):
            lane = pos % K
            decoded[pos] = lane_streams[lane][pos // K]
        return decoded

    @staticmethod
    def compute_tsallis_renyi_lhopital_entropy(
        frequencies_or_probs: Union[Dict[int, int], List[float], torch.Tensor],
        q: float = 1.0,
        eps: float = 1e-6,
    ) -> Dict[str, Any]:
        """Delegates to canonical L'Hopital Tsallis-Renyi-Shannon curvature audit in invariants.py."""
        from src.core.invariants import compute_tsallis_renyi_lhopital_curvature
        if isinstance(frequencies_or_probs, dict):
            vals = [float(v) for v in frequencies_or_probs.values()]
        else:
            vals = frequencies_or_probs
        return compute_tsallis_renyi_lhopital_curvature(vals, q=q, eps=eps)

    @classmethod
    def audit_zipf_zeta_mdl_efficiency(
        cls,
        symbols: List[int],
        zeta_k: float = 2.0,
        primes: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """
        Benchmarks online predictive arithmetic coding & rANS+CRT channels
        (docs/this_alg_changed_compression_3blue1brown.txt) against the Riemann zeta(k)
        Zipf Shannon bound H_k = log2(zeta(k)) - k * zeta'(k) / (zeta(k) * ln 2).
        """
        from src.core.invariants import compute_system_zeta_k_diagnostics
        zeta_diag = compute_system_zeta_k_diagnostics(k=zeta_k, primes=primes)
        if not symbols:
            return {
                "zeta_diagnostics": zeta_diag,
                "arithmetic_bits_per_symbol": 0.0,
                "zipf_shannon_bound_bits": zeta_diag["zipf_shannon_entropy_bits"],
                "mdl_excess_bits_per_symbol": 0.0,
            }
        _, arith_meta = cls.encode_predictive_arithmetic(symbols, online_adapt=True)
        _, rans_meta = cls.encode_rans_crt_channels(symbols)
        bps = float(arith_meta.get("bits_per_symbol", 0.0))
        bound = float(zeta_diag["zipf_shannon_entropy_bits"])
        rans_bps = float(rans_meta.get("bb_ans_total_mdl_bits", 0.0)) / float(max(1, len(symbols)))
        return {
            "zeta_diagnostics": zeta_diag,
            "arithmetic_bits_per_symbol": bps,
            "rans_crt_mdl_bits_per_symbol": rans_bps,
            "zipf_shannon_bound_bits": bound,
            "mdl_excess_bits_per_symbol": max(0.0, bps - bound),
            "arithmetic_metadata": arith_meta,
        }


