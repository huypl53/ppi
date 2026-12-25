// Loads the session and connects the parts of the page.
import { $, h, firstLine, fmtCost, fmtDateTime, fmtDur, fmtInt, input } from './util.js';
import { calls, failed, textOf } from './content.js';
import { Timeline, isPrompt, place, turnName, turnsOf } from './timeline.js';

const timeline = new Timeline();
let trace = null, tag = ''; // what the page shows, and the name that the server gave it
let matches = '', problem = ''; // the two parts of the status
let loading = null, timer = 0;

const row = (name, value) => h('div', {}, h('dt', {}, name), h('dd', {}, value));
const section = (title, ...rows) => h('section', {}, h('h2', {}, title), h('dl', {}, rows));
const tokens = (usage) => [
  row('Input, not cached', fmtInt(usage.input)), row('Cache read', fmtInt(usage.cacheRead)),
  row('Cache write', fmtInt(usage.cacheWrite)), row('Output', fmtInt(usage.output)),
];

/** Make these the children, and keep those that say the same, with the focus or marked text in them. */
function renew(parent, nodes) {
  const old = [...parent.children];
  place(parent, nodes.map((node, i) => (old[i]?.isEqualNode(node) ? old[i] : node)));
}

function showOverview(turns) {
  const { events, usage, warnings } = trace, tools = new Map();
  for (const call of events.flatMap(calls)) {
    const tool = tools.get(call.name) ?? { calls: 0, errors: 0 };
    tool.calls++;
    if (call.result?.isError) tool.errors++;
    tools.set(call.name, tool);
  }
  const answers = events.filter((ev) => ev.kind === 'assistant');
  const start = turns[0]?.start, last = turns.at(-1);
  renew($('overview'), [
    section('Session', row('Started', fmtDateTime(start)), row('Duration', fmtDur(last && last.start + last.ms - start)),
      row('Turns', fmtInt(turns.filter((t) => t.n).length)), row('Answers', fmtInt(answers.length)),
      row('Models', [...new Set(answers.map((ev) => ev.model))].join(', ') || 'n/a')),
    section('Tokens', tokens(usage), row('Cost', fmtCost(usage.cost))),
    section('Tools', [...tools].map(([name, t]) => row(name, `${fmtInt(t.calls)}${t.errors ? `, ${fmtInt(t.errors)} failed` : ''}`))),
    ...(warnings.length ? [h('section', {}, h('h2', {}, 'Warnings'), warnings.map((w) => h('p', { class: 'error-text' }, w)))] : []),
    section('File', row('ID', trace.id), row('Directory', trace.cwd), row('Path', trace.path))]);
}

function showEvent(ev) {
  renew($('event'), ev ? [
    section('Selected', row('ID', ev.id), row('Time', fmtDateTime(ev.ts)), ev.model && [row('Model', ev.model), row('Stop reason', ev.stopReason)]),
    ...(ev.usage ? [section('Its tokens', tokens(ev.usage), row('Read in all', fmtInt(input(ev.usage))), row('Cost', fmtCost(ev.usage.cost?.total)))] : []),
    ...calls(ev).map((c) => section(`Call of ${c.name}`, row('ID', c.id), row('Ran for', fmtDur(c.result?.durationMs)),
      row('Result', c.result ? fmtDateTime(c.result.ts) : 'none'))),
  ] : []);
}

function showOutline(turns) {
  renew($('outline'), turns.map((t) => h('a', { href: '#' + t.id },
    h('span', { class: 'muted num' }, t.n || ''),
    h('span', { class: 'preview' }, t.n ? firstLine(textOf(t.events[0].blocks)) : turnName(t)),
    t.failures > 0 && h('span', { class: 'badge err', title: 'Failures' }, fmtInt(t.failures)))));
}

function showStatus() {
  const text = [problem, matches].filter(Boolean).join(' ');
  // The same text again would be read out again.
  if ($('status').textContent !== text) $('status').textContent = text;
}

function filter(options) {
  const { shown, total } = timeline.filter(options);
  matches = shown < total ? `${fmtInt(shown)} of ${fmtInt(total)} entries` : '';
  showStatus();
}

/** Ask for the session. Returns whether there is something new, and says what went wrong. */
async function ask() {
  loading?.abort();
  const { signal } = (loading = new AbortController());
  try {
    const res = await fetch('session', { signal, headers: { 'If-None-Match': tag } });
    if (res.ok) {
      trace = await res.json();
      tag = res.headers.get('ETag');
    }
    problem = res.ok || res.status === 304 ? '' : (await res.text()) || 'This address no longer works. Use /trace again.';
    if (res.status === 404) $('auto').checked = false;
    return res.ok;
  } catch {
    if (signal.aborted) return false;
    problem = 'Not connected: ppi has ended. Start it again, and use /trace.';
    $('auto').checked = false;
    return false;
  }
}

/** Read the session again, and keep the place of the reader. */
async function load() {
  const isFirst = !trace;
  if (!(await ask())) return showStatus();
  const isAtEnd = !isFirst && timeline.isAtEnd();
  const turns = turnsOf(trace.events), prompt = trace.events.find(isPrompt);
  document.title = $('title').textContent = trace.title || (prompt && firstLine(textOf(prompt.blocks))) || trace.id;
  timeline.show(turns);
  showOutline(turns);
  showOverview(turns);
  showEvent(timeline.rows.get(timeline.selected)?.ev);
  filter();
  if (isAtEnd) timeline.goToEnd();
}

/** Ask every second for what is new, while the switch is on and somebody can see the page. */
async function follow() {
  clearTimeout(timer);
  if (!$('auto').checked || document.hidden) return loading.abort();
  await load();
  clearTimeout(timer); // of a call that began meanwhile
  timer = setTimeout(follow, 1000);
}

// The selected entry is in the address, so it is there again after a reload of the page.
const goTo = () => showEvent(timeline.select(decodeURIComponent(location.hash.slice(1))));
const choose = (id) => {
  if (id === null) return;
  history.replaceState(null, '', '#' + encodeURIComponent(id));
  goTo();
};

const KEYS = {
  j: () => choose(timeline.next(1)), k: () => choose(timeline.next(-1)),
  e: () => choose(timeline.next(1, failed)), E: () => choose(timeline.next(-1, failed)),
  ']': () => choose(timeline.next(1, isPrompt)), '[': () => choose(timeline.next(-1, isPrompt)),
  '/': () => $('search').select(),
};
document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || !KEYS[e.key] || e.target.matches('input[type=search]')) return;
  e.preventDefault();
  KEYS[e.key]();
});
$('timeline').addEventListener('click', (e) => {
  const node = e.target.closest('.ev');
  if (node && getSelection().isCollapsed) choose(node.id.slice(3));
});
$('search').addEventListener('input', () => filter({ opens: true }));
$('errors').addEventListener('change', () => filter({ opens: true }));
$('markdown').addEventListener('change', () => trace && timeline.show(turnsOf(trace.events), { redraw: true }));
$('open').addEventListener('click', () => {
  const all = [...document.querySelectorAll('.ev details')], open = all.some((d) => !d.open);
  for (const d of all) d.open = open;
  $('open').textContent = open ? 'Close all' : 'Open all';
});
window.addEventListener('hashchange', goTo);

await load();
if (location.hash) goTo();
// Not earlier: a second request would cancel the first one.
$('reload').addEventListener('click', load);
$('auto').addEventListener('change', follow);
document.addEventListener('visibilitychange', follow);
follow();
