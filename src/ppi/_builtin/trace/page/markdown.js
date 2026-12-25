// Small Markdown renderer for untrusted text. It only creates elements and text nodes, never HTML
// strings: tags in a trace stay visible as text, images are not loaded, and only http(s) and mailto
// links are clickable. Line breaks are kept as written.
import { h } from './util.js';

const MAX_DEPTH = 10;
const FENCE = /^([ \t]*)(`{3,}|~{3,})[ \t]*([^`]*)$/;
const HEADING = /^ {0,3}(#{1,6})[ \t]+(\S.*)$/;
const RULE = /^ {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$/;
const QUOTE = /^ {0,3}> ?/;
const ITEM = /^([ \t]*)([-*+]|\d{1,9}[.)])(?:([ \t]+)(.*)|)$/;
const INDENTED = /^(?: {4}|\t)/;
const TOKEN = /\\[!-/:-@[-`{-~]|`+|\*\*|__|~~|[*_]|!?\[|https?:\/\/[^\s<>"'`]+/g;
const TAGS = { '**': 'strong', __: 'strong', '~~': 'del', '*': 'em', _: 'em' };
const word = (c) => c !== undefined && /[\p{L}\p{N}_]/u.test(c);
const space = (c) => c === undefined || /\s/.test(c);
const blank = (line) => !line.trim();

// ---- Inline

/** Same length as text, with code spans and escapes blanked, so delimiters inside them are not seen. */
function mask(text) {
  const runs = [...text.matchAll(/\\[!-/:-@[-`{-~]|`+/g)];
  const later = new Map(); // backtick run length -> indexes in runs, descending
  for (let i = runs.length - 1; i >= 0; i--) {
    const n = runs[i][0][0] === '`' ? runs[i][0].length : 0;
    if (!n) continue;
    if (!later.has(n)) later.set(n, []);
    later.get(n).push(i);
  }
  const spans = new Map();
  let out = '', at = 0;
  for (let i = 0; i < runs.length; i++) {
    const m = runs[i], start = m.index;
    if (start < at) continue;
    let end = start + m[0].length;
    if (m[0][0] === '`') {
      const same = later.get(m[0].length);
      while (same.length && same.at(-1) <= i) same.pop();
      if (!same.length) continue;
      const close = runs[same.at(-1)];
      spans.set(start, [end, close.index]);
      end = close.index + close[0].length;
    }
    out += text.slice(at, start) + '\0'.repeat(end - start);
    at = end;
  }
  return { masked: out + text.slice(at), spans };
}

/** Index of the bracket closing the one at `from`, or -1. Looks at most 2,000 characters ahead. */
function closing(masked, from, open, close) {
  const end = Math.min(masked.length, from + 2000);
  for (let i = from, depth = 0; i < end; i++) {
    if (masked[i] === open) depth++;
    else if (masked[i] === close && !--depth) return i;
  }
  return -1;
}

function anchor(url, body) {
  return h('a', { href: url, target: '_blank', rel: 'noopener noreferrer', title: url }, body);
}

function inline(text, depth = 0) {
  if (depth > MAX_DEPTH) return [text];
  const { masked, spans } = mask(text);
  const out = [], dead = new Set();
  const lastLink = masked.lastIndexOf(')');
  let at = 0;
  const put = (start, end, node) => {
    if (start > at) out.push(text.slice(at, start));
    out.push(node);
    at = end;
  };
  const closer = (mark, from) => {
    for (let i = masked.indexOf(mark, from); i !== -1; i = masked.indexOf(mark, i + 1)) {
      if (space(masked[i - 1])) continue;
      if (mark.length === 1) {
        if (masked[i + 1] === mark) { i++; continue; } // half of a double mark
        if (word(masked[i + 1])) continue;
      }
      return i;
    }
    return -1;
  };
  TOKEN.lastIndex = 0;
  const token = new RegExp(TOKEN);
  for (let m = token.exec(text); m; m = token.exec(text)) {
    const start = m.index, t = m[0];
    let end = start + t.length;
    if (t[0] === '\\') put(start, end, t[1]);
    else if (t[0] === '`') {
      const span = spans.get(start);
      if (!span) continue;
      let code = text.slice(span[0], span[1]);
      if (/^ .*[^ ].* $/s.test(code)) code = code.slice(1, -1);
      end = span[1] + t.length;
      put(start, end, h('code', {}, code));
    } else if (TAGS[t]) {
      if (dead.has(t) || space(text[end]) || (t !== '**' && t !== '~~' && word(text[start - 1]))) continue;
      const stop = closer(t, end + 1);
      if (stop < 0) { dead.add(t); continue; }
      put(start, stop + t.length, h(TAGS[t], {}, inline(text.slice(end, stop), depth + 1)));
      end = stop + t.length;
    } else if (t.endsWith('[')) {
      if (start > lastLink) continue;
      const stop = closing(masked, end - 1, '[', ']');
      if (stop < 0 || masked[stop + 1] !== '(') continue;
      const last = closing(masked, stop + 1, '(', ')');
      if (last < 0) continue;
      const url = text.slice(stop + 2, last).trim().replace(/\s+(?:"[^"]*"|'[^']*')$/, '').replace(/^<(.*)>$/, '$1');
      const label = text.slice(end, stop);
      const body = t[0] === '!' ? `Image: ${label || url}` : label ? inline(label, depth + 1) : url;
      put(start, last + 1, /^(?:https?:\/\/|mailto:)/i.test(url) ? anchor(url, body) : h('span', { class: 'md-ref', title: url }, body));
      end = last + 1;
    } else {
      let url = t.replace(/[.,;:!?*_~]+$/, '');
      let extra = 0; // closing parentheses that belong to the sentence, not to the URL
      for (const c of url) extra += c === ')' ? 1 : c === '(' ? -1 : 0;
      let cut = url.length;
      while (extra-- > 0 && url[cut - 1] === ')') cut--;
      url = url.slice(0, cut);
      end = start + url.length;
      put(start, end, anchor(url, url));
    }
    token.lastIndex = end;
  }
  if (at < text.length) out.push(text.slice(at));
  return out;
}

// ---- Blocks

function cells(line) {
  const { masked } = mask(line);
  const out = [];
  let from = 0;
  for (let i = 0; i <= masked.length; i++) {
    if (i < masked.length && masked[i] !== '|') continue;
    out.push(line.slice(from, i).trim());
    from = i + 1;
  }
  if (!out[0]) out.shift();
  if (out.length && !out.at(-1)) out.pop();
  return out;
}

const tableAt = (lines, i) => lines[i].includes('|') && i + 1 < lines.length && lines[i + 1].includes('-') &&
  /^[ \t|:-]+$/.test(lines[i + 1]) && lines[i + 1].includes('|') && cells(lines[i]).length === cells(lines[i + 1]).length;

const starts = (lines, i) => FENCE.test(lines[i]) || HEADING.test(lines[i]) || RULE.test(lines[i]) || QUOTE.test(lines[i]) ||
  (ITEM.test(lines[i]) && !blank(lines[i].replace(ITEM, '$4'))) || tableAt(lines, i);

const width = (indent) => indent.replace(/\t/g, '    ').length;
const indentOf = (line) => width(line.match(/^[ \t]*/)[0]);
function dedent(line, n) {
  let i = 0;
  for (let w = 0; i < line.length && w < n && (line[i] === ' ' || line[i] === '\t'); i++) w += line[i] === '\t' ? 4 : 1;
  return line.slice(i);
}

function list(lines, i, depth, code) {
  const first = lines[i].match(ITEM), base = width(first[1]), ordered = /\d/.test(first[2]);
  const node = h(ordered ? 'ol' : 'ul', ordered ? { start: parseInt(first[2], 10) } : {});
  while (i < lines.length) {
    const m = lines[i].match(ITEM);
    if (!m || width(m[1]) < base || width(m[1]) > base + 1 || /\d/.test(m[2]) !== ordered || RULE.test(lines[i])) break;
    const gap = m[3] ? width(m[3]) : 1, inner = base + m[2].length + (gap > 4 ? 1 : gap);
    const body = [m[4] || ''];
    for (i++; i < lines.length; i++) {
      if (blank(lines[i])) {
        let next = i;
        while (next < lines.length && blank(lines[next])) next++;
        if (next === lines.length || indentOf(lines[next]) <= base) { i = next; break; }
        body.push('');
      } else if (indentOf(lines[i]) > base + 1) body.push(dedent(lines[i], inner));
      else if (body.at(-1) !== '' && !starts(lines, i)) body.push(lines[i].trimStart());
      else break;
    }
    const task = body[0].match(/^\[([ xX])\][ \t]+/);
    if (task) body[0] = (task[1] === ' ' ? '☐ ' : '☑ ') + body[0].slice(task[0].length);
    node.append(h('li', {}, blocks(body, depth + 1, code)));
  }
  return [node, i];
}

function blocks(lines, depth, code) {
  if (depth > MAX_DEPTH) return [h('p', {}, lines.join('\n'))];
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    let m;
    if (blank(line)) i++;
    else if ((m = line.match(FENCE))) {
      const [, indent, mark, info] = m, body = [];
      const end = (l) => { const t = l.trim(); return t.length >= mark.length && t === mark[0].repeat(t.length); };
      for (i++; i < lines.length && !end(lines[i]); i++) body.push(dedent(lines[i], width(indent)));
      i++;
      out.push(code(body.join('\n'), info.trim().split(/\s/)[0]));
    } else if ((m = line.match(HEADING))) {
      const n = m[1].length;
      out.push(h('div', { class: `md-h md-h${n}`, role: 'heading', 'aria-level': n }, inline(m[2].trimEnd().replace(/ #+$/, ''))));
      i++;
    } else if (RULE.test(line)) {
      out.push(h('hr'));
      i++;
    } else if (QUOTE.test(line)) {
      const body = [];
      for (; i < lines.length && QUOTE.test(lines[i]); i++) body.push(lines[i].replace(QUOTE, ''));
      out.push(h('blockquote', {}, blocks(body, depth + 1, code)));
    } else if (tableAt(lines, i)) {
      const head = cells(line);
      const align = cells(lines[i + 1]).map((c) => (/^:.*:$/.test(c) ? 'center' : c.endsWith(':') ? 'right' : ''));
      const row = (tag, line2) => {
        const c = cells(line2);
        return h('tr', {}, head.map((_, k) => h(tag, { class: align[k] && 'md-' + align[k] }, inline(c[k] ?? ''))));
      };
      const body = [];
      for (i += 2; i < lines.length && !blank(lines[i]) && lines[i].includes('|'); i++) body.push(row('td', lines[i]));
      out.push(h('div', { class: 'md-table' }, h('table', {}, h('thead', {}, row('th', line)), h('tbody', {}, body))));
    } else if (INDENTED.test(line) && !ITEM.test(line)) {
      const body = [];
      for (; i < lines.length && (INDENTED.test(lines[i]) || blank(lines[i])); i++) body.push(dedent(lines[i], 4));
      out.push(code(body.join('\n').trimEnd(), ''));
    } else if (ITEM.test(line)) {
      const [node, next] = list(lines, i, depth, code);
      out.push(node);
      i = next;
    } else {
      const from = i;
      for (i++; i < lines.length && !blank(lines[i]) && !starts(lines, i);) i++;
      out.push(h('p', {}, inline(lines.slice(from, i).join('\n'))));
    }
  }
  return out;
}

/** Nodes for a Markdown text. code(text, language) builds a code block. */
export const markdown = (text, code) => blocks(text.replace(/\r\n?/g, '\n').split('\n'), 0, code);
