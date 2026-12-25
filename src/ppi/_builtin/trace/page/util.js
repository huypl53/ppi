// DOM and formatting helpers. Text of a session only ever reaches the page as text nodes.

export const $ = (id) => document.getElementById(id);

export function h(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  node.append(...children.flat(Infinity).filter((c) => c != null && c !== false));
  return node;
}

const int = new Intl.NumberFormat('en-US');
const pad = (n) => String(n).padStart(2, '0');

export const fmtInt = (n) => (n == null ? 'n/a' : int.format(n));
export const fmtCost = (c) => (c == null ? 'n/a' : '$' + c.toFixed(c && c < 1 ? 4 : 2));
export const plural = (n, what) => `${int.format(n)} ${what}${n === 1 ? '' : 's'}`;

export function fmtDur(ms) {
  if (ms == null || Number.isNaN(ms)) return 'n/a';
  if (ms < 1000) return Math.round(ms) + 'ms';
  if (ms < 59950) return (ms / 1000).toFixed(1) + 's';
  const s = Math.round(ms / 1000), hours = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  return hours ? `${hours}h ${pad(m)}m` : `${m}m ${pad(s % 60)}s`;
}

export function fmtClock(ts) {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? 'n/a' : [d.getHours(), d.getMinutes(), d.getSeconds()].map(pad).join(':');
}

export function fmtDateTime(ts) {
  const d = new Date(ts);
  return Number.isNaN(d.getTime()) ? 'n/a' : `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${fmtClock(ts)}`;
}

/** What the model read, from the cache or not. */
export const input = (usage) => usage.input + usage.cacheRead + usage.cacheWrite;

export const firstLine = (text) => (text.trimStart().split('\n', 1)[0] || '').slice(0, 240);
