import { readFileSync, readdirSync, mkdirSync, writeFileSync, chmodSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { resolve, join } from 'node:path';

const model = JSON.parse(readFileSync(new URL('./model.json', import.meta.url), 'utf8'));
const mean = values => values.reduce((a, b) => a + b, 0) / Math.max(1, values.length);
const sum = values => values.reduce((a, b) => a + b, 0);

function slope(values) {
  if (values.length < 2) return 0;
  const center = (values.length - 1) / 2;
  let numerator = 0, denominator = 0;
  values.forEach((value, i) => {
    numerator += (i - center) * Math.log1p(value);
    denominator += (i - center) ** 2;
  });
  return numerator / denominator;
}

export function drift(games) {
  const ratios = games.filter(g => g.visits >= 25000 && g.daily_visits.length >= 14)
    .map(g => Math.log((sum(g.daily_visits.slice(-7)) + 1) /
                       (sum(g.daily_visits.slice(0, -7)) + 1)))
    .sort((a, b) => a - b);
  if (!ratios.length) return 0;
  const middle = Math.floor(ratios.length / 2);
  return ratios.length % 2 ? ratios[middle] : (ratios[middle - 1] + ratios[middle]) / 2;
}

export function features(g, platform) {
  const daily = g.daily_visits.slice(-Math.min(14, g.days_since_release));
  const last = daily[daily.length - 1], avg = mean(daily);
  const m3 = mean(daily.slice(-3)), m7 = mean(daily.slice(-7));
  const prior3 = daily.length > 3 ? mean(daily.slice(-6, -3)) : m3;
  const prior7 = daily.length > 7 ? mean(daily.slice(0, -7)) : mean(daily.slice(0, 3));
  const visits = g.visits, age = g.days_since_release;
  const fav = g.favorites / Math.max(1, visits), session = g.avg_session_min;
  const recentSlope = slope(daily.slice(-5)), fullSlope = slope(daily);
  const increases = daily.slice(1).map((v, i) => Number(v > daily[i]));
  return [platform, Math.log1p(visits), fav, session, Math.log1p(age),
    Math.log1p(last), Math.log1p(m3), Math.log1p(m7), fullSlope, recentSlope,
    Math.log((m3 + 1) / (prior3 + 1)), Math.log((m7 + 1) / (prior7 + 1)),
    last / Math.max(1, ...daily),
    Math.sqrt(mean(daily.map(v => (v - avg) ** 2))) / Math.max(1, avg),
    sum(daily.slice(-3)) / Math.max(1, sum(daily)), recentSlope - fullSlope,
    mean(increases), Math.log1p(visits / Math.max(1, age)), fav * session,
    Math.log((m3 + 1) / ((100000 - visits) / 30 + 1))].map(Math.fround);
}

export function predict(values) {
  let margin = model.base_margin;
  for (let tree of model.trees) {
    while (Array.isArray(tree)) tree = values[tree[0]] < tree[1] ? tree[2] : tree[3];
    margin += tree;
  }
  return margin;
}

export function rank(snapshot) {
  const platform = drift(snapshot.games);
  if (platform < -0.115) return [];
  const k = platform > 0.1 ? 10 : platform < -0.015 ? 3 : 6;
  return snapshot.games.filter(g => g.visits < 25000)
    .map(g => ({ id: g.id, score: predict(features(g, platform)) }))
    .sort((a, b) => b.score - a.score || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0))
    .slice(0, k).map(g => g.id);
}

function main() {
  const input = process.env.MAKEFUN_INPUT_DIR || '/input';
  const output = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  mkdirSync(output, { recursive: true, mode: 0o755 });
  chmodSync(output, 0o755);
  for (const name of readdirSync(input).filter(n => n.endsWith('.in')).sort()) {
    const snapshot = JSON.parse(readFileSync(join(input, name), 'utf8'));
    const target = join(output, name.slice(0, -3) + '.out');
    writeFileSync(target, JSON.stringify({ ranked: rank(snapshot) }) + '\n', { mode: 0o644 });
    chmodSync(target, 0o644);
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
