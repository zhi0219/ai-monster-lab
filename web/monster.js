// Draws the monster from numbers only. Same numbers, same monster: no randomness here.
const INK = "#2c2543";
const CX = 300, GROUND = 505;
const f1 = (n) => n.toFixed(1);
const wob = (i) => { const x = Math.sin(i * 127.1 + 11.7) * 43758.5; return x - Math.floor(x); };

const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
export function mix(a, b, t) {
  const A = rgb(a), B = rgb(b);
  return "#" + A.map((v, i) => Math.round(v + (B[i] - v) * t).toString(16).padStart(2, "0")).join("");
}

/** Look (from the engine) -> the flat numbers the drawing and the morph animation use. */
export function toShape(look) {
  const F = look.features, foods = F.color.mix;
  let body = look.base_color;
  if (foods[0]) body = mix(body, foods[0].color, 0.9 * Math.pow(foods[0].weight, 0.6));
  const accent = foods[1] ? mix(body, foods[1].color, 0.9 * Math.pow(foods[1].weight, 0.6)) : mix(body, "#ffffff", 0.18);
  return { size: F.size.value, fur: F.fur.value, stripes: F.stripes.value, belly: F.belly.value, eyes: F.eyes.value,
           horns: F.horns.value, mouth: F.mouth.value, limb: F.limbs.value, pairs: F.limbs.pairs, body, accent };
}

export function between(a, b, t) {
  const o = {};
  for (const k in b) o[k] = typeof b[k] === "string" ? mix(a[k], b[k], Math.max(0, Math.min(1, t))) : a[k] + (b[k] - a[k]) * t;
  return o;
}

function limb(d, w, color) {
  return `<path d="${d}" fill="none" stroke="${INK}" stroke-width="${f1(w + 10)}" stroke-linecap="round"/>` +
         `<path d="${d}" fill="none" stroke="${color}" stroke-width="${f1(w)}" stroke-linecap="round"/>`;
}

let serial = 0;
export function draw(s) {
  const id = "m" + ++serial, v = (x) => Math.max(0, x);
  const R = 88 + s.size * 42, belly = v(s.belly);
  const rx = R * (1 + belly * 0.32), ry = R * 1.06, leg = 24 + v(s.limb) * 34;
  const cy = GROUND - leg - ry * 0.93;

  // body outline: spikes are the fur
  const n = 40, long = v(s.fur - 0.08) * 46, pts = [];
  for (let i = 0; i < n; i++) {
    const at = (k) => {
      const a = (k / n) * 2 * Math.PI - Math.PI / 2, low = Math.max(0, Math.sin(a));
      return [CX + Math.cos(a) * rx * (0.9 + 0.1 * low + belly * 0.12 * low), cy + Math.sin(a) * ry, a];
    };
    const [x, y] = at(i), [mx, my, a] = at(i + 0.5), L = long * (0.6 + 0.7 * wob(i));
    pts.push(`${i ? "L" : "M"}${f1(x)} ${f1(y)}`);
    pts.push(`Q${f1(mx + Math.cos(a) * L * 0.35)} ${f1(my + Math.sin(a) * L * 0.35)} ${f1(mx + Math.cos(a) * L + (Math.cos(a) >= 0 ? 0.25 : -0.25) * L)} ${f1(my + Math.sin(a) * L + 0.35 * L)}`);
  }
  const outline = pts.join("") + "Z";
  const bald = s.fur < 0.12 ? [-14, 0, 13].map((dx, i) =>
    `<path d="M${CX + dx} ${f1(cy - ry + 3)}q${dx / 2} -14 ${dx / 2 + 5} -${18 + i * 3}" fill="none" stroke="${INK}" stroke-width="4" stroke-linecap="round"/>`).join("") : "";

  // arms: one more pair for every food really learned
  const w = 14 + v(s.limb) * 13, reach = 30 + v(s.limb) * 74;
  let arms = "";
  for (let k = 0; k < Math.ceil(s.pairs); k++) {
    const grow = Math.min(1, s.pairs - k), up = k % 2 ? 1 : -0.55, y = cy - ry * 0.12 + (k - (s.pairs - 1) / 2) * 30;
    for (const side of [-1, 1]) {
      const x = CX + side * rx * 0.86, ex = x + side * reach * grow, ey = y + up * reach * 0.6 * grow;
      arms += `<g class="arm ${side < 0 ? "left" : "right"}" style="transform-origin:${f1(x)}px ${f1(y)}px">` +
        limb(`M${f1(x)} ${f1(y)}Q${f1(x + side * reach * 0.7 * grow)} ${f1(y + 16)} ${f1(ex)} ${f1(ey)}`, w * grow, s.accent) +
        `<circle cx="${f1(ex)}" cy="${f1(ey)}" r="${f1((w * 0.62 + 4) * grow)}" fill="${s.accent}" stroke="${INK}" stroke-width="5"/></g>`;
    }
  }
  const legs = [-1, 1].map((d) => {
    const x = CX + d * rx * 0.42;
    return limb(`M${f1(x)} ${f1(cy + ry * 0.75)}L${f1(x)} ${GROUND - 12}`, w + 6, s.accent) +
      `<ellipse cx="${f1(x + d * 8)}" cy="${GROUND - 7}" rx="${f1(w + 11)}" ry="13" fill="${s.accent}" stroke="${INK}" stroke-width="5"/>`;
  }).join("");

  const hl = 12 + v(s.horns) * 82;
  const horns = [-1, 1].map((d) => {
    const x = CX + d * rx * 0.46, y = cy - ry * 0.8;
    return `<path d="M${f1(x - 15)} ${f1(y)}Q${f1(x + d * 4)} ${f1(y - hl * 0.8)} ${f1(x + d * hl * 0.55)} ${f1(y - hl - 8)}Q${f1(x + d * hl * 0.3 + 16)} ${f1(y - hl * 0.4)} ${f1(x + 15)} ${f1(y)}Z" fill="#fff0c9" stroke="${INK}" stroke-width="5" stroke-linejoin="round"/>`;
  }).join("");

  const count = Math.round(v(s.stripes) * 7), dark = mix(s.body, INK, 0.42);
  let stripes = "";
  for (let i = 0; i < count; i++) {
    const y = cy - ry * 0.72 + (i + 0.5) * (ry * 1.5 / count);
    stripes += `<path d="M${f1(CX - rx * 1.4)} ${f1(y)}Q${CX} ${f1(y + 34)} ${f1(CX + rx * 1.4)} ${f1(y)}" fill="none" stroke="${dark}" stroke-width="10"/>`;
  }

  const bw = rx * (0.5 + belly * 0.28), bh = ry * (0.36 + belly * 0.16), by = cy + ry * 0.52;
  const tummy = `<ellipse cx="${CX}" cy="${f1(by)}" rx="${f1(bw)}" ry="${f1(bh)}" fill="${mix(s.body, "#ffffff", 0.55)}"/>` +
    (belly > 0.35 ? `<path d="M${CX - 6} ${f1(by - 4)}l12 10m0 -10l-12 10" stroke="${INK}" stroke-width="4" stroke-linecap="round"/>` : "");

  const dizzy = s.eyes > 0.35;
  const eye = (x, y, r) => {
    let inner;
    if (dizzy) {
      let d = `M${f1(x)} ${f1(y)}`;
      for (let a = 0.4; a < 15; a += 0.4) d += `L${f1(x + Math.cos(a) * r * 0.8 * a / 15)} ${f1(y + Math.sin(a) * r * 0.8 * a / 15)}`;
      inner = `<path class="dizzy" style="transform-origin:${f1(x)}px ${f1(y)}px" d="${d}" fill="none" stroke="${INK}" stroke-width="3.5" stroke-linecap="round"/>`;
    } else {
      inner = `<g class="pupil"><circle cx="${f1(x)}" cy="${f1(y)}" r="${f1(r * 0.52)}" fill="${INK}"/><circle cx="${f1(x - r * 0.18)}" cy="${f1(y - r * 0.2)}" r="${f1(r * 0.17)}" fill="#fff"/></g>`;
    }
    return `<g class="eye" style="transform-origin:${f1(x)}px ${f1(y)}px"><circle cx="${f1(x)}" cy="${f1(y)}" r="${f1(r)}" fill="#fff" stroke="${INK}" stroke-width="5"/>${inner}</g>`;
  };
  const eyes = eye(CX - rx * 0.25, cy - ry * 0.34, R * 0.27) + eye(CX + rx * 0.36, cy - ry * 0.28, R * 0.18);

  const mw = 22 + v(s.mouth) * 62, mh = 8 + v(s.mouth) * 24, my = cy + ry * 0.06;
  const mouth = `<path d="M${f1(CX - mw / 2)} ${f1(my)}Q${CX} ${f1(my + mh * 2)} ${f1(CX + mw / 2)} ${f1(my)}Q${CX} ${f1(my + 5)} ${f1(CX - mw / 2)} ${f1(my)}Z" fill="#8c2f4b" stroke="${INK}" stroke-width="5" stroke-linejoin="round"/>` +
    `<path d="M${f1(CX + mw * 0.12)} ${f1(my + 2)}l5 11 6 -12z" fill="#fff" stroke="${INK}" stroke-width="3" stroke-linejoin="round"/>`;
  const cheeks = [[-0.62, -0.02], [0.66, -0.02]].map(([x, y]) =>
    `<ellipse cx="${f1(CX + rx * x)}" cy="${f1(cy + ry * y)}" rx="13" ry="8" fill="#ff8f9c" opacity=".65"/>`).join("");

  const g = (name, inner, cls = "") => `<g data-f="${name}" class="${cls}">${inner}</g>`;
  return `<defs><clipPath id="${id}"><path d="${outline}"/></clipPath></defs>
    ${g("size", `<ellipse cx="${CX}" cy="${GROUND + 6}" rx="${f1(rx * 1.05)}" ry="13" fill="${INK}" opacity=".18"/>`)}
    <g class="whole">
      ${g("limbs", legs)}
      <g class="upper">
        ${g("horns", horns)}${g("limbs", arms)}
        ${g("fur", `<path d="${outline}" fill="${s.body}" stroke="${INK}" stroke-width="5.5" stroke-linejoin="round"/>${bald}`)}
        ${g("color", `<ellipse cx="${CX}" cy="${f1(cy)}" rx="${f1(rx * 0.84)}" ry="${f1(ry * 0.9)}" fill="${s.body}"/>`)}
        ${g("belly", tummy)}
        <g clip-path="url(#${id})">${g("stripes", stripes)}</g>
        ${cheeks}${g("eyes", eyes)}${g("mouth", mouth, "mouth")}
      </g>
    </g>`;
}

export const thumb = (look) => `<svg viewBox="90 90 420 440" aria-hidden="true">${draw(toShape(look))}</svg>`;
