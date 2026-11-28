// Method comparison panel (same idea as Water_Sim's milestone panel): one card per simulation method with a
// select button, a one-line description and that method's live controls, followed by shared sections
// (animation, physics, collision, scene). Docks on the left on wide screens, otherwise collapses behind a toggle.
//
// Param kinds: slider {min,max,step,log?}, dropdown {options}, colour {color:true}.

export function createPanel({ title, methods, sections = [], initial, onSelect }) {
  const panel = el('div', 'ms-panel');
  const toggle = el('button', 'ms-toggle', 'controls');
  toggle.onclick = () => panel.classList.toggle('open');
  document.body.append(panel, toggle);
  panel.append(el('div', 'ms-title', title));

  const cards = new Map();
  let active = null;
  // a single method has nothing to choose between: its card looks like the shared sections (plain header, no highlight)
  const single = methods.length === 1;

  for (const m of methods) {
    const card = el('div', 'ms-card');
    const left = el('div', 'ms-left');
    const btn = el(single ? 'div' : 'button', single ? 'ms-btn ms-static' : 'ms-btn', m.label);
    if (!single) btn.onclick = () => select(m.id);
    left.append(btn, el('div', 'ms-desc', m.desc));
    card.append(left);
    if (m.params?.length) card.append(sliderGroup(m.params, () => { if (active === m) m.apply(values(m)); }));
    panel.append(card);
    cards.set(m.id, { card, m });
  }

  const shared = [];
  for (const sec of sections) {
    const card = el('div', 'ms-card ms-shared');
    const left = el('div', 'ms-left');
    left.append(el('div', 'ms-btn ms-static', sec.label), el('div', 'ms-desc', sec.desc));
    card.append(left, sliderGroup(sec.params, (key, v) => sec.apply(key, v)));
    panel.append(card);
    shared.push(sec);
  }

  function values(m) { return Object.fromEntries((m.params || []).map((p) => [p.key, p.value])); }

  function select(id) {
    const entry = cards.get(id);
    if (!entry) return;
    for (const { card } of cards.values()) card.classList.remove('active');
    if (!single) entry.card.classList.add('active');
    active = entry.m;
    onSelect(entry.m);
    entry.m.apply(values(entry.m));
  }

  function layout(docked) {
    panel.classList.toggle('docked', docked);
    toggle.style.display = docked ? 'none' : 'block';
  }

  // push values into a section's controls (e.g. after code changed them)
  function setValues(sectionLabel, vals) {
    const sec = shared.find((s) => s.label === sectionLabel);
    for (const p of sec?.params || []) if (p.key in vals && p._set) p._set(vals[p.key]);
  }

  select(initial ?? methods[0].id);
  return { select, layout, setValues, get active() { return active; }, el: panel };
}

export function sliderGroup(params, onInput) {
  const box = el('div', 'ms-sliders');
  for (const p of params) {
    const row = el('label', 'ms-row');
    const name = el('span', 'ms-name', p.label);
    if (p.title) row.title = p.title;
    if (p.color) {
      const inp = document.createElement('input');
      Object.assign(inp, { type: 'color', value: p.value, className: 'ms-color' });
      const out = el('span', 'ms-val', p.value);
      inp.oninput = () => { p.value = inp.value; out.textContent = inp.value; onInput(p.key, p.value); };
      p._set = (v) => { p.value = v; inp.value = v; out.textContent = v; };
      row.append(name, inp, out);
      box.append(row);
      continue;
    }
    if (p.options) {
      const sel = document.createElement('select');
      sel.className = 'ms-select';
      for (const opt of p.options) { const e = document.createElement('option'); e.value = opt; e.textContent = opt; sel.append(e); }
      sel.value = p.value;
      sel.onchange = () => { p.value = sel.value; onInput(p.key, p.value); };
      p._set = (v) => { p.value = v; sel.value = v; };
      row.append(name, sel, el('span', 'ms-val', ''));
      box.append(row);
      continue;
    }
    const input = document.createElement('input');
    // log sliders move through ratios, so wide ranges (1e-9 … 1e-2) stay usable
    const toPos = (v) => (p.log ? (Math.log(Math.max(v, p.min) / p.min) / Math.log(p.max / p.min)) * 1000 : v);
    const fromPos = (x) => (p.log ? p.min * Math.pow(p.max / p.min, x / 1000) : x);
    if (p.log) Object.assign(input, { type: 'range', min: 0, max: 1000, step: 1, value: toPos(p.value) });
    else Object.assign(input, { type: 'range', min: p.min, max: p.max, step: p.step ?? (p.max - p.min) / 100, value: p.value });
    const out = el('span', 'ms-val', fmt(p.value, p));
    input.oninput = () => { p.value = fromPos(+input.value); out.textContent = fmt(p.value, p); onInput(p.key, p.value); };
    p._set = (v) => { p.value = v; input.value = toPos(v); out.textContent = fmt(v, p); };
    row.append(name, input, out);
    box.append(row);
  }
  return box;
}

function fmt(v, p) {
  if (p.log) return v < 0.01 || v >= 1e4 ? (+v).toExponential(1) : (+v).toPrecision(3);
  const st = p.step ?? 0.01;
  const d = st >= 1 ? 0 : st >= 0.1 ? 1 : st >= 0.01 ? 2 : 3;
  return (+v).toFixed(d);
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
}
