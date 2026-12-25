// The rows of the timeline, in turns: what belongs to one prompt of the user.
import { $, h, fmtClock, fmtDur, plural } from './util.js';
import { calls, drawEvent, failed } from './content.js';

export const isPrompt = (ev) => ev.kind === 'user' && !ev.label && !ev.inactive;

/** The events of each prompt. The first turn is what comes before any. */
export function turnsOf(events) {
  const turns = [{ n: 0, events: [] }];
  for (const ev of events) {
    if (isPrompt(ev)) turns.push({ n: turns.length, events: [] });
    turns.at(-1).events.push(ev);
  }
  return turns.filter((t) => t.events.length).map((t) => {
    const times = t.events.flatMap((ev) => [ev.ts, ...calls(ev).map((c) => c.result?.ts)]).map(Date.parse).filter((x) => !Number.isNaN(x));
    // A loop, because a turn can have more events than a function can have arguments.
    const [start, end] = times.reduce(([a, b], x) => [Math.min(a, x), Math.max(b, x)], [Infinity, -Infinity]);
    return { ...t, id: t.events[0].id, start, ms: end - start, failures: t.events.filter(failed).length };
  });
}

export const turnName = (t) => (t.n ? `Turn ${t.n}` : 'Start');

function drawHead(turn) {
  const count = turn.events.reduce((n, ev) => n + calls(ev).length, 0);
  return h('summary', {}, h('strong', {}, turnName(turn)), h('span', {}, fmtClock(turn.start)), h('span', {}, fmtDur(turn.ms)),
    count > 0 && h('span', {}, plural(count, 'tool call')),
    turn.failures > 0 && h('span', { class: 'error-text' }, plural(turn.failures, 'failure')));
}

/** All strings in a value, for the search. Signatures are only noise. */
function strings(value, key = '') {
  if (value === null || typeof value !== 'object') return key.endsWith('Signature') ? '' : String(value);
  return Object.entries(value).map(([k, v]) => strings(v, k)).join('\n');
}

export class Timeline {
  constructor() {
    this.rows = new Map(); // by the ID of the entry: { ev, source, text, node }
    this.turns = new Map(); // by the ID of its first entry: the <details>
    this.selected = null;
  }

  /** Show these turns. What is selected or open stays so, and a row that has not changed is left alone. */
  show(turns, { redraw = false } = {}) {
    const old = this.rows, sections = new Map(), asMarkdown = $('markdown').checked;
    this.rows = new Map();
    for (const turn of turns) {
      const nodes = turn.events.map((ev) => {
        const source = JSON.stringify(ev), known = old.get(ev.id);
        const isSame = !redraw && known?.source === source;
        const row = isSame ? known : { ev, source, text: strings(ev).toLowerCase(), node: drawEvent(ev, asMarkdown) };
        if (known && !isSame) keepOpen(known.node, row.node);
        this.rows.set(ev.id, row);
        return row.node;
      });
      const section = this.turns.get(turn.id) ?? h('details', { class: 'turn', open: true });
      place(section, [drawHead(turn), ...nodes]);
      sections.set(turn.id, section);
    }
    this.turns = sections;
    place($('timeline'), [...sections.values()]);
    this.rows.get(this.selected)?.node.classList.add('selected');
    this.filter();
  }

  /** Hide what does not match the filters. */
  filter() {
    const query = $('search').value.trim().toLowerCase(), onlyErrors = $('errors').checked;
    let shown = 0;
    for (const { ev, text, node } of this.rows.values()) {
      node.hidden = (onlyErrors && !failed(ev)) || !text.includes(query);
      if (!node.hidden) shown++;
    }
    for (const section of this.turns.values()) section.hidden = !section.querySelector('.ev:not([hidden])');
    this.mark(query);
    return { shown, total: this.rows.size };
  }

  /** Highlight the matches, and open what hides one. */
  mark(query) {
    CSS.highlights?.delete('match');
    if (!query) return;
    const ranges = [];
    const walker = document.createTreeWalker($('timeline'), NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT,
      (node) => (node.hidden ? NodeFilter.FILTER_REJECT : node.data === undefined ? NodeFilter.FILTER_SKIP : NodeFilter.FILTER_ACCEPT));
    while (walker.nextNode() && ranges.length < 1000) {
      const node = walker.currentNode, text = node.data.toLowerCase();
      if (text.length !== node.data.length) continue; // the positions would be wrong
      for (let at = text.indexOf(query); at !== -1; at = text.indexOf(query, at + query.length)) {
        ranges.push(new StaticRange({ startContainer: node, startOffset: at, endContainer: node, endOffset: at + query.length }));
      }
      if (text.includes(query) && !node.parentElement.closest('summary')) reveal(node.parentElement);
    }
    CSS.highlights?.set('match', new Highlight(...ranges));
  }

  /** Select an entry and return it, or null if there is none. */
  select(id) {
    const row = this.rows.get(id);
    this.rows.get(this.selected)?.node.classList.remove('selected');
    this.selected = row ? id : null;
    if (!row) return null;
    row.node.classList.add('selected');
    if (row.node.hidden) {
      $('search').value = '';
      $('errors').checked = false;
      this.filter();
    }
    reveal(row.node.parentElement);
    row.node.scrollIntoView({ block: 'nearest' });
    return row.ev;
  }

  /** The ID of the next visible entry that passes the test, from the selected one on. */
  next(step, test = () => true) {
    const ids = [...this.rows.keys()];
    let i = this.selected === null && step < 0 ? ids.length : ids.indexOf(this.selected);
    for (i += step; ids[i] !== undefined; i += step) {
      const { ev, node } = this.rows.get(ids[i]);
      if (!node.hidden && test(ev)) return ids[i];
    }
    return null;
  }
}

/** Make these the children, and leave alone those that are in place, so that nothing scrolls. */
function place(parent, nodes) {
  nodes.forEach((node, i) => {
    if (parent.childNodes[i] !== node) parent.insertBefore(node, parent.childNodes[i] ?? null);
  });
  while (parent.childNodes.length > nodes.length) parent.lastChild.remove();
}

function keepOpen(from, to) {
  const old = from.querySelectorAll('details');
  to.querySelectorAll('details').forEach((d, i) => { d.open ||= Boolean(old[i]?.open); });
}

function reveal(node) {
  for (let box = node.closest('details'); box; box = box.parentElement.closest('details')) box.open = true;
}
