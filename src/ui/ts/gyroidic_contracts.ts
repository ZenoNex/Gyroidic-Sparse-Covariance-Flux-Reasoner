/**
 * Gyroidic Sparse Covariance Flux Reasoner - TypeScript Contracts & Numerical Kernels
 *
 * Canonical typed schemas for backend telemetry, ChiralGraphCompiler artifacts,
 * Pascal/Sierpinski combinatorics, Chebyshev fingerprinting, and System zeta(k)
 * lock-contention & compression MDL diagnostics.
 *
 * Designed for native Node.js 24+ TypeScript execution (`node src/ui/ts/gyroidic_contracts.ts`)
 * as well as browser/bundled ES modules.
 */

export type VetoLevel = "trajectory" | "topology" | "budget";

export type RecoveryStatus =
  | "no_veto"
  | "recovered"
  | "escalated"
  | "budget_skipped"
  | "modulated"
  | "saturation_escalation";

export type LockContentionRegime =
  | "starvation_divergent"
  | "infinite_variance_burst"
  | "finite_variance_stable";

export interface StructuralPressureDTO {
  domain: string;
  value: number;
}

export interface VetoResultDTO {
  status: RecoveryStatus;
  active_vetoes: number;
  recovery_attempted: boolean;
  recovery_succeeded: boolean;
  final_severity: number;
  budget_gates: Record<string, boolean>;
}

export interface ZetaDiagnosticsDTO {
  k: number;
  zeta_k: number;
  zeta_prime_k: number;
  zipf_shannon_entropy_bits: number;
  euler_product_partial: number;
  euler_tail_ratio: number;
  lubin_tate_mean_gamma_l: number;
  lock_tail_k_eff: number;
  lock_contention_regime: LockContentionRegime;
  moser_backoff_bits: number;
  sagawa_ueda_zeta_pred_bits: number;
  net_info_bits: number;
}

export interface CompiledArtifactDTO {
  target: string;
  code: string;
  chirality: number;
  execution_order: string[];
  non_commutative_hash: string;
  metadata: {
    node_count: number;
    edge_count: number;
    module_name: string;
    lean_certificate?: string;
  };
}

export interface SystemStateDTO {
  status?: string;
  pas_h?: number;
  coherence?: number;
  chirality?: number;
  veto?: VetoResultDTO;
  zeta_diagnostics?: ZetaDiagnosticsDTO;
}

/** Exact integer Pascal row C(n, 0..n), optionally reduced mod p. */
export function pascalRow(n: number, mod?: number): number[] {
  if (n < 0 || !Number.isInteger(n)) {
    throw new RangeError(`Pascal row index must be a non-negative integer, got ${n}`);
  }
  const row: number[] = [1];
  let val = 1;
  for (let k = 1; k <= n; k++) {
    val = Math.round((val * (n - k + 1)) / k);
    row.push(val);
  }
  if (mod !== undefined && mod > 0) {
    return row.map((v) => v % mod);
  }
  return row;
}

/** Sierpinski mod-p divisibility grid C(r, c) % p !== 0 for r < order. */
export function sierpinskiModPMask(order: number, prime = 2): number[][] {
  const nRows = Math.max(1, Math.floor(order));
  const p = Math.max(2, Math.floor(prime));
  const out: number[][] = [];
  for (let r = 0; r < nRows; r++) {
    const row = pascalRow(r, p);
    const mask = new Array<number>(nRows).fill(0);
    for (let c = 0; c <= r; c++) {
      mask[c] = row[c] !== 0 ? 1 : 0;
    }
    out.push(mask);
  }
  return out;
}

/**
 * Computes Riemann zeta(k) and zeta'(k) for real k > 1 via Hasse's globally
 * convergent Pascal-binomial alternating transform.
 */
export function hassePascalZeta(k: number, numTerms = 36): { zeta: number; zetaPrime: number } {
  if (k <= 1) {
    return { zeta: Infinity, zetaPrime: -Infinity };
  }
  let etaSum = 0;
  let dEtaSum = 0;
  for (let n = 0; n < numTerms; n++) {
    const row = pascalRow(n);
    let inner = 0;
    let dInner = 0;
    for (let m = 0; m < row.length; m++) {
      const sign = (m & 1) === 1 ? -1 : 1;
      const base = m + 1;
      const term = sign * row[m] * Math.pow(base, -k);
      inner += term;
      dInner += -term * Math.log(base);
    }
    const scale = Math.pow(0.5, n + 1);
    etaSum += scale * inner;
    dEtaSum += scale * dInner;
  }
  const factor = 1 - Math.pow(2, 1 - k);
  const zeta = etaSum / factor;
  const dFactor = Math.pow(2, 1 - k) * Math.LN2;
  const zetaPrime = (dEtaSum * factor - etaSum * dFactor) / (factor * factor);
  return { zeta, zetaPrime };
}

/** Procedurally generates first n prime numbers (matches PrimeResonanceLadder without static list). */
export function generatePrimes(count = 14): number[] {
  const out: number[] = [];
  let candidate = 2;
  while (out.length < count) {
    let isPrime = true;
    for (let d = 2; d * d <= candidate; d++) {
      if (candidate % d === 0) {
        isPrime = false;
        break;
      }
    }
    if (isPrime) out.push(candidate);
    candidate++;
  }
  return out;
}

/** Computes System zeta(k) & Lock Contention Diagnostics matching src/core/invariants.py. */
export function computeSystemZetaK(
  k = 2.0,
  primes: number[] = generatePrimes(14),
  lockWaitMs?: number[],
  mutualInfoBits = 4.0
): ZetaDiagnosticsDTO {
  if (k <= 1.0) {
    return {
      k,
      zeta_k: Infinity,
      zeta_prime_k: -Infinity,
      zipf_shannon_entropy_bits: Infinity,
      euler_product_partial: Infinity,
      euler_tail_ratio: Infinity,
      lubin_tate_mean_gamma_l: 0,
      lock_tail_k_eff: k,
      lock_contention_regime: "starvation_divergent",
      moser_backoff_bits: Infinity,
      sagawa_ueda_zeta_pred_bits: Infinity,
      net_info_bits: -Infinity,
    };
  }
  const { zeta, zetaPrime } = hassePascalZeta(k);
  const zipfEntropy = Math.log2(zeta) - (k * zetaPrime) / (zeta * Math.LN2);

  let eulerPartial = 1.0;
  let gammaSum = 0.0;
  for (const p of primes) {
    if (p < 2) continue;
    eulerPartial *= 1.0 / Math.max(1e-12, 1.0 - Math.pow(p, -k));
    gammaSum += p / (p * p - 1);
  }
  const eulerTail = zeta / Math.max(1e-12, eulerPartial);
  const meanGammaL = primes.length > 0 ? gammaSum / primes.length : 0;

  let tailK = k;
  let moserBits = zipfEntropy;
  let zetaPredBits = Math.max(0.0, Math.log2(Math.max(1.0, eulerTail)));

  if (lockWaitMs && lockWaitMs.length >= 3) {
    const positives = lockWaitMs.map((w) => Math.max(1e-6, w)).sort((a, b) => b - a);
    const mTail = Math.max(2, Math.floor(positives.length / 2));
    const xMin = Math.max(1e-6, positives[mTail - 1]);
    let logSum = 0;
    for (let i = 0; i < mTail; i++) {
      if (positives[i] >= xMin) logSum += Math.log(positives[i] / xMin);
    }
    const meanLog = logSum / Math.max(1, mTail);
    if (meanLog > 1e-6) tailK = 1.0 / meanLog;
    const meanWait = positives.reduce((a, b) => a + b, 0) / positives.length;
    moserBits = Math.log2(1.0 + meanWait);
    zetaPredBits += Math.min(8.0, 0.5 * moserBits);
  }

  let regime: LockContentionRegime = "finite_variance_stable";
  if (tailK <= 1.0) regime = "starvation_divergent";
  else if (tailK <= 2.0) regime = "infinite_variance_burst";

  return {
    k,
    zeta_k: zeta,
    zeta_prime_k: zetaPrime,
    zipf_shannon_entropy_bits: zipfEntropy,
    euler_product_partial: eulerPartial,
    euler_tail_ratio: eulerTail,
    lubin_tate_mean_gamma_l: meanGammaL,
    lock_tail_k_eff: tailK,
    lock_contention_regime: regime,
    moser_backoff_bits: moserBits,
    sagawa_ueda_zeta_pred_bits: zetaPredBits,
    net_info_bits: mutualInfoBits - zetaPredBits,
  };
}

/**
 * Canonical O(K * frameCount) Chebyshev projection with NaN-safe frameSize >= 1 windowing
 * and deterministic Xorshift32 stochastic LSB rounding.
 */
export function chebyshevProject(arr: number[], K = 8): number[] {
  const arrN = arr.length;
  if (arrN === 0) return new Array<number>(K).fill(1.0 / K);

  let vMin = Infinity;
  let vMax = -Infinity;
  for (let i = 0; i < arrN; i++) {
    if (arr[i] < vMin) vMin = arr[i];
    if (arr[i] > vMax) vMax = arr[i];
  }
  const vRange = Math.max(vMax - vMin, 1e-12);
  const xNorm = new Float64Array(arrN);
  for (let i = 0; i < arrN; i++) xNorm[i] = (2 * (arr[i] - vMin)) / vRange - 1;

  const frameCount = K + 1;
  const frameSize = Math.max(1, Math.floor(arrN / frameCount));
  const frameEnergies = new Float64Array(frameCount);
  for (let f = 0; f < frameCount; f++) {
    const start = f * frameSize;
    let energy = 0;
    for (let i = 0; i < frameSize; i++) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / Math.max(1, frameSize - 1)));
      const s = xNorm[Math.min(start + i, arrN - 1)] * w;
      energy += s * s;
    }
    frameEnergies[f] = Math.sqrt(energy / frameSize);
  }

  let eMin = Infinity;
  let eMax = -Infinity;
  for (let f = 0; f < frameCount; f++) {
    if (frameEnergies[f] < eMin) eMin = frameEnergies[f];
    if (frameEnergies[f] > eMax) eMax = frameEnergies[f];
  }
  const eRange = Math.max(eMax - eMin, 1e-12);
  const xF = new Float64Array(frameCount);
  for (let f = 0; f < frameCount; f++) xF[f] = (2 * (frameEnergies[f] - eMin)) / eRange - 1;

  const rawCoeffs = new Float64Array(K);
  const tPrev = new Float64Array(frameCount).fill(1.0);
  const tCurr = new Float64Array(xF);
  for (let f = 0; f < frameCount; f++) rawCoeffs[0] += tPrev[f] / frameCount;
  if (K > 1) {
    for (let f = 0; f < frameCount; f++) rawCoeffs[1] += tCurr[f] / frameCount;
  }
  for (let k = 2; k < K; k++) {
    let acc = 0;
    for (let f = 0; f < frameCount; f++) {
      const tNext = 2 * xF[f] * tCurr[f] - tPrev[f];
      tPrev[f] = tCurr[f];
      tCurr[f] = tNext;
      acc += tNext;
    }
    rawCoeffs[k] = acc / frameCount;
  }

  let coeffSum = 0;
  for (let k = 0; k < K; k++) coeffSum += Math.abs(rawCoeffs[k]);
  const thetaRow = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    thetaRow[k] = coeffSum > 1e-12 ? Math.abs(rawCoeffs[k]) / coeffSum : 1 / K;
  }

  const SCALE = 1024.0;
  let seed = (arrN ^ (K << 8)) >>> 0;
  const rounded: number[] = [];
  for (let k = 0; k < K; k++) {
    const v = thetaRow[k] * SCALE;
    const fl = Math.floor(v);
    const frac = v - fl;
    seed ^= (seed << 13) >>> 0;
    seed ^= (seed >>> 17) >>> 0;
    seed ^= (seed << 5) >>> 0;
    const bit = seed / 4294967295.0 < frac ? 1 : 0;
    rounded.push(parseFloat(((fl + bit) / SCALE).toFixed(6)));
  }
  return rounded;
}

if (typeof process !== "undefined" && process.argv?.includes("--self-test")) {
  const row5 = pascalRow(5);
  const rowSum = row5.reduce((a, b) => a + b, 0);
  if (rowSum !== 32) throw new Error(`Expected 2^5 = 32, got ${rowSum}`);
  const z2 = computeSystemZetaK(2.0, undefined, [1.2, 1.5, 2.1, 3.8, 12.0]);
  if (Math.abs(z2.zeta_k - (Math.PI * Math.PI) / 6) > 1e-6) {
    throw new Error(`zeta(2) mismatch: ${z2.zeta_k}`);
  }
  const proj = chebyshevProject([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], 4);
  if (proj.some((x) => Number.isNaN(x))) {
    throw new Error("chebyshevProject produced NaN");
  }
  console.log(JSON.stringify({ status: "ok", row5, zeta2: z2.zeta_k, regime: z2.lock_contention_regime, proj }));
}
