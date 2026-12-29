// Draws the entries of a session: one row each, with its texts, tool calls and errors.
import { h, fmtClock, fmtDateTime, fmtDur, fmtInt, firstLine, input } from './util.js';
import { markdown } from './markdown.js';

const MAX_MARKDOWN = 200000; // longer texts are shown as written

export const textOf = (blocks) => (Array.isArray(blocks) ? blocks.map((b) => (b.type === 'image' ? `[image: ${b.mimeType}]` : b.text ?? '')).join('\n') : String(blocks ?? ''));
export const calls = (ev) => ev.blocks.filter((b) => b.type === 'toolCall');
export const failed = (ev) => ev.error != null || ['error', 'aborted'].includes(ev.stopReason) || calls(ev).some((c) => c.result?.isError);

/** The label is drawn by CSS, so that search and text selection never see it. */
function copyButton(text) {
  const button = h('button', { type: 'button', class: 'copy', 'aria-label': 'Copy text' });
  button.addEventListener('click', async () => {
    button.dataset.state = await navigator.clipboard.writeText(text).then(() => 'done', () => 'failed');
    setTimeout(() => delete button.dataset.state, 1500);
  });
  return button;
}

const codeBlock = (text) => h('div', { class: 'md-code' }, copyButton(text), h('pre', {}, h('code', {}, text)));

/** Copy always gives the text as it is in the session. */
function drawText(text, asMarkdown) {
  const isMarkdown = asMarkdown && text.length <= MAX_MARKDOWN;
  return h('div', { class: 'text' + (isMarkdown ? ' md' : '') }, copyButton(text), isMarkdown ? markdown(text, codeBlock) : text);
}

/** A JSON value as rows: real line breaks in strings, nested keys indented. */
function drawValue(value) {
  if (typeof value === 'string') return h('div', { class: 'text mono' }, copyButton(value), value);
  if (value === null || typeof value !== 'object') return h('code', {}, String(value));
  const entries = Object.entries(value);
  if (!entries.length) return h('span', { class: 'muted' }, Array.isArray(value) ? '(empty list)' : '(empty)');
  return h('dl', { class: 'kv' }, entries.map(([k, v]) => h('div', {}, h('dt', {}, k), h('dd', {}, drawValue(v)))));
}

function drawImage({ mimeType, data }) {
  if (!/^image\/[\w.+-]+$/.test(mimeType)) return h('p', { class: 'muted' }, `Image of the type ${mimeType}`);
  return h('img', { alt: `Image (${mimeType})`, src: `data:${mimeType};base64,${data}` });
}

function drawCall({ name, arguments: args, result }) {
  const main = args && typeof args === 'object' ? Object.values(args).find((v) => typeof v === 'string') ?? JSON.stringify(args) : String(args);
  const output = result ? textOf(result.content) : '';
  const images = Array.isArray(result?.content) ? result.content.filter((b) => b.type === 'image') : [];
  const isError = result?.isError;
  return h('details', { class: 'tool' + (isError ? ' is-error' : ''), open: isError },
    h('summary', {}, h('span', { class: 'tool-name' }, name), h('span', { class: 'preview mono' }, firstLine(main)),
      isError && h('span', { class: 'badge err' }, 'error'), !result && h('span', { class: 'badge warn' }, 'no result'),
      result?.durationMs != null && h('span', { class: 'muted num' }, fmtDur(result.durationMs)),
      h('span', { class: 'peek mono' }, firstLine(output))),
    h('h3', {}, 'Input'), drawValue(args),
    h('h3', {}, isError ? 'Result (error)' : 'Result'),
    !result ? h('p', { class: 'muted' }, 'The session has no result of this call.')
      : output ? drawValue(output) : h('p', { class: 'muted' }, '(empty)'),
    images.map(drawImage));
}

const changes = new Map(); // the parts of each change, by the ID of its entry

const drawPath = (path) => [path].flat().map((key, i) => (typeof key === 'number' ? `[${key}]` : (i ? '.' : '') + key)).join('');

function drawSides(part) {
  const side = (tag, title, value) => value !== undefined && h(tag, {}, h('h3', {}, title), value === '' ? h('p', { class: 'muted' }, '(empty)') : drawValue(value));
  return [side('del', '− Removed', part.before), side('ins', '+ Added', part.after)].filter(Boolean);
}

/** What an extension changed. The texts of an earlier entry are only put in when somebody opens them, because many can refer to them. */
function drawPart(part) {
  const { path, sameAs } = part, source = sameAs ? changes.get(sameAs.entryId)?.[sameAs.part] : part;
  const box = h('div', { class: 'change' }, h('p', {}, h('code', {}, drawPath(path)),
    source?.line != null && ` from line ${source.line}`, sameAs && h('span', { class: 'muted' }, ` the same as in ${sameAs.entryId}`),
    !source && ', which this file does not have'));
  if (sameAs) box.onOpen = () => box.append(...drawSides(source ?? {}));
  else box.append(...drawSides(part));
  return box;
}

function drawBlock(block, asMarkdown) {
  if (block.type === 'change') return block.parts.map(drawPart);
  if (block.type === 'text') return drawText(String(block.text), asMarkdown);
  if (block.type === 'toolCall') return drawCall(block);
  if (block.type === 'image') return drawImage(block);
  if (block.type === 'data') return drawValue(block.data);
  if (block.type === 'thinking') {
    const text = block.thinking || (block.redacted ? '(redacted by the provider)' : '(the provider gave no text)');
    return fold('Thinking', text, drawText(text, asMarkdown));
  }
  return fold(block.type, '', drawValue(block));
}

const fold = (tag, text, ...body) => h('details', { class: 'fold' },
  h('summary', {}, h('span', { class: 'tag' }, tag), h('span', { class: 'preview' }, firstLine(text))), body);

const STOPS = { error: 'Error', aborted: 'Stopped', length: 'Cut off at the limit for the output' };

/** One entry. */
export function drawEvent(ev, asMarkdown) {
  const { kind, usage } = ev;
  let body;
  for (const block of ev.blocks) if (block.type === 'change') changes.set(ev.id, block.parts);
  if (kind === 'assistant') {
    const stop = STOPS[ev.stopReason] ?? (ev.error != null ? 'Error' : null);
    body = ev.blocks.map((b) => drawBlock(b, asMarkdown));
    if (stop) body.push(h('div', { class: 'ev-error' }, h('strong', {}, stop), ev.error != null && drawValue(String(ev.error))));
    if (!body.length) body.push(h('p', { class: 'muted' }, '(empty answer)'));
  } else if (kind === 'user' && !ev.label) {
    body = ev.blocks.map((b) => drawBlock(b, false));
  } else {
    // All that nobody typed is one line, until it is opened.
    const text = textOf(ev.blocks), tag = ev.label ?? 'system prompt';
    const isLong = ev.blocks.length > 1 || text !== firstLine(text) || ev.blocks[0]?.type === 'image';
    body = isLong ? fold(tag, text, ev.blocks.map((b) => drawBlock(b, false)))
      : h('p', {}, h('span', { class: 'tag' }, tag), ' ', text);
    body.addEventListener('toggle', () => body.querySelectorAll('.change').forEach((box) => box.onOpen?.()), { once: true });
  }
  return h('article', { id: 'ev-' + ev.id, class: `ev ${kind}${ev.inactive ? ' inactive' : ''}${failed(ev) ? ' failed' : ''}` },
    h('time', { title: fmtDateTime(ev.ts) }, fmtClock(ev.ts)),
    h('div', { class: 'ev-body' }, ev.inactive && h('span', { class: 'badge warn' }, 'on another branch'), body),
    h('div', { class: 'ev-meta muted' }, usage && [
      h('span', { title: 'Tokens that the model read' }, `${fmtInt(input(usage))} in`),
      h('span', { title: 'Tokens that the model wrote' }, `${fmtInt(usage.output)} out`)]));
}
