import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

interface GameRecord {
  id: string;
  name: string;
  creator?: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

interface Snapshot {
  snapshot_date: string;
  games: GameRecord[];
}

function linSlope(arr: number[]): number {
  const n = arr.length;
  if (n < 2) return 0;
  let sx = 0;
  let sy = 0;
  let sxx = 0;
  let sxy = 0;
  for (let i = 0; i < n; i++) {
    sx += i;
    sy += arr[i];
    sxx += i * i;
    sxy += i * arr[i];
  }
  const denom = n * sxx - sx * sx;
  return denom === 0 ? 0 : (n * sxy - sx * sy) / denom;
}

function median(arr: number[]): number {
  if (arr.length === 0) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const mid = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
}

function sigmoid(x: number): number {
  if (x > 30) return 1;
  if (x < -30) return 0;
  return 1 / (1 + Math.exp(-x));
}

function predictBreakouts(snapshot: Snapshot): string[] {
  const games = snapshot.games ?? [];
  const established = games.filter((g) => g.visits >= 25000);
  const eligible = games.filter((g) => g.visits < 25000);

  if (eligible.length === 0) return [];

  // 1. Platform drift from established games (when enough established games exist)
  let estMedSlope = 0;
  let estPosFrac = 0.5;
  if (established.length >= 15) {
    const normSlopes: number[] = [];
    for (const g of established) {
      const dv = g.daily_visits;
      const mean = dv.reduce((a, b) => a + b, 0) / Math.max(1, dv.length);
      normSlopes.push(mean > 0 ? linSlope(dv) / mean : 0);
    }
    estMedSlope = median(normSlopes);
    estPosFrac = normSlopes.filter((s) => s > 0).length / normSlopes.length;

    // Quiet/0-breakout week detector
    if (estMedSlope < -0.017 && estPosFrac < 0.21) {
      return [];
    }
  }

  const driftRate = established.length >= 15 ? estMedSlope : 0;

  // 2. Score each eligible game with calibrated log-linear 30-day projection
  const scored: { id: string; prob: number; projTotal: number }[] = [];

  for (const g of eligible) {
    const dv = g.daily_visits;
    const n = dv.length;
    if (n === 0) continue;

    const k = Math.min(n, Math.max(1, g.days_since_release));
    const rawActive = dv.slice(n - k);

    // Detect single-day spike-then-decay traps
    let maxJump = 0;
    for (let i = 1; i < n; i++) {
      if (dv[i - 1] > 0) {
        const r = dv[i] / dv[i - 1];
        if (r > maxJump) maxJump = r;
      }
    }

    // Sanitize spike days if maxJump >= 3.2
    const clean = [...rawActive];
    if (maxJump >= 3.2) {
      for (let i = 1; i < clean.length; i++) {
        if (clean[i - 1] > 0 && clean[i] / clean[i - 1] >= 3.2) {
          clean[i] = clean[i - 1];
        }
      }
    }

    // Current daily level (weighted toward recent days)
    let level = 0;
    if (k === 1) {
      level = clean[0];
    } else if (k === 2) {
      level = 0.6 * clean[1] + 0.4 * clean[0];
    } else {
      level = 0.5 * clean[k - 1] + 0.3 * clean[k - 2] + 0.2 * clean[k - 3];
    }

    // Normalized linear slope with shrinkage for brand-new games
    const meanActive = clean.reduce((a, b) => a + b, 0) / k;
    const relSlope =
      meanActive > 0 && k >= 3
        ? (linSlope(clean) / meanActive) * (k / (k + 6))
        : 0;

    // Staying power: favorites/visits and avg_session_min
    const favRate = g.visits > 0 ? g.favorites / g.visits : 0;

    let logPredAdd30 =
      0.05 +
      0.975 * Math.log(Math.max(1, level * 30)) +
      10.22 * relSlope +
      1.84 * favRate +
      0.01 * g.avg_session_min +
      5.24 * driftRate -
      0.018 * Math.log(Math.max(1, g.days_since_release));

    // Extra penalty for severe spike traps
    if (maxJump >= 3.5) {
      logPredAdd30 -= Math.min(2.5, 0.5 * (maxJump - 3.2));
    }

    const projAdd30 = Math.exp(logPredAdd30);
    const projTotal = g.visits + projAdd30;
    const margin = Math.log(Math.max(1, projTotal) / 100000);

    // Calibrated log-space uncertainty (higher for brand-new games)
    const sigma = k <= 2 ? 0.80 : k <= 5 ? 0.68 : 0.58;
    const prob = sigmoid(margin / sigma);

    scored.push({ id: g.id, prob, projTotal });
  }

  scored.sort((a, b) => b.prob - a.prob || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));

  // 3. Bayes-optimal shortlist length k (1..10)
  const sumGe20 = scored.filter((s) => s.prob >= 0.2).reduce((acc, s) => acc + s.prob, 0);
  const regimePrior =
    established.length >= 15
      ? driftRate > 0.015
        ? 12
        : driftRate < -0.0025
          ? 2.6
          : 5.5
      : 1;
  const expectedBreakouts = Math.max(1, Math.min(18, 0.55 * sumGe20 + 0.45 * regimePrior));

  const weights: number[] = [];
  for (let i = 0; i < 10; i++) {
    weights.push(1 / Math.log2(i + 2));
  }

  let bestM = 1;
  let bestExpectedScore = -1;
  const maxM = Math.min(10, scored.length);

  for (let m = 1; m <= maxM; m++) {
    let gain = 0;
    for (let i = 0; i < m; i++) {
      gain += scored[i].prob * weights[i];
    }
    const denomLen = Math.max(m, Math.min(10, Math.round(expectedBreakouts)));
    let ideal = 0;
    for (let i = 0; i < denomLen; i++) {
      ideal += weights[i];
    }
    const expScore = gain / ideal;
    if (expScore > bestExpectedScore) {
      bestExpectedScore = expScore;
      bestM = m;
    }
  }

  return scored.slice(0, bestM).map((s) => s.id);
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  mkdirSync(outputDir, { recursive: true });

  const files = readdirSync(inputDir)
    .filter((f) => f.endsWith('.in'))
    .sort();

  for (const file of files) {
    const raw = readFileSync(join(inputDir, file), 'utf8');
    const snapshot: Snapshot = JSON.parse(raw);
    const ranked = predictBreakouts(snapshot);
    const outName = file.slice(0, -3) + '.out';
    writeFileSync(join(outputDir, outName), JSON.stringify({ ranked }) + '\n', 'utf8');
  }
}

main();
