import { draw, toShape, between, thumb } from "/web/monster.js";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
const pct = (x) => Math.round(x * 100) + "%";
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

let lab = null, shape = null, tab = "feed", busy = false, history = [], talking = null;
let pick = { food: null, portion: "normal", aim: "" }, pair = null, exam = null, drafts = {}, dna = {};

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(typeof d.error?.message === "string" ? d.error.message : "填的内容不对，检查一下再试");
  return d;
}
let toastTimer;
function toast(msg) {
  $("toast").textContent = msg; $("toast").hidden = false;
  clearTimeout(toastTimer); toastTimer = setTimeout(() => ($("toast").hidden = true), 5000);
}
const guard = (fn) => async (...a) => { try { await fn(...a); } catch (e) { toast(e.message === "Failed to fetch" ? "连不上小怪兽，它的窗口是不是关掉了？" : e.message); } };

// ---------- the monster on stage ----------
const M = $("monster");
const paint = () => (M.innerHTML = draw(shape));
const mood = (m) => M.setAttribute("class", m || "");

async function morph(look) {
  const from = shape, to = toShape(look);
  if (!from || calm) { shape = to; paint(); return; }
  const t0 = performance.now(), T = 1300;
  await new Promise((done) => {
    // a hidden tab gets no frames: jump to the end instead of waiting forever
    const bail = setTimeout(end, T + 600);
    let over = false;
    function end() { if (over) return; over = true; clearTimeout(bail); shape = to; paint(); done(); }
    requestAnimationFrame(function step(now) {
      if (over) return;
      const t = Math.min(1, (now - t0) / T);
      if (t === 1) return end();
      shape = between(from, to, 1 - Math.exp(-6 * t) * Math.cos(11 * t)); paint();
      requestAnimationFrame(step);
    });
  });
}
function puff(list, n = 14, y = 330, cls = "") {
  if (calm) return;
  $("fx").innerHTML = Array.from({ length: n }, (_, i) => {
    const a = (i / n) * 6.28, d = 130 + (i % 3) * 40;
    return `<text class="puff ${cls}" x="285" y="${y}" font-size="34" style="--x:${Math.cos(a) * d}px;--y:${Math.sin(a) * d}px">${list[i % list.length]}</text>`;
  }).join("");
  setTimeout(() => ($("fx").innerHTML = ""), 800);
}
const hop = () => { mood("hop"); setTimeout(() => M.classList.contains("hop") && mood(""), 600); };

document.addEventListener("pointermove", (e) => {
  const r = $("scene").getBoundingClientRect(), dx = e.clientX - (r.left + r.width / 2), dy = e.clientY - (r.top + r.height / 2), d = Math.hypot(dx, dy) || 1;
  M.style.setProperty("--px", (dx / d) * 8 + "px"); M.style.setProperty("--py", (dy / d) * 8 + "px");
});
M.addEventListener("click", (e) => {
  const g = e.target.closest("[data-f]");
  if (g && lab) { explain(g.dataset.f, e.clientX, e.clientY); e.stopPropagation(); }
});
document.addEventListener("click", (e) => { if (!e.target.closest("#explain")) $("explain").hidden = true; });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("explain").hidden = true; });
function explain(k, x, y) {
  const f = lab.state.look.features[k], box = $("explain"), s = $("stage").getBoundingClientRect();
  box.innerHTML = `<b>${esc(f.name)}</b><p>${esc(f.why)}</p><p class="m">${esc(f.measure)}</p>`;
  box.hidden = false;
  box.style.left = Math.max(10, Math.min(x - s.left + 16, s.width - 306)) + "px";
  box.style.top = Math.max(10, Math.min(y - s.top + 10, s.height - box.offsetHeight - 10)) + "px";
}

// ---------- talking ----------
function bubble(text) { $("bubble").textContent = text; $("bubble").hidden = !text; $("bubble").scrollTop = 1e6; }
$("talk").addEventListener("submit", guard(async (e) => {
  e.preventDefault();
  const text = $("say").value.trim();
  if (!text || busy || talking) return;
  $("say").value = ""; $("you").textContent = text; $("you").hidden = false;
  bubble("……"); mood("thinking"); talking = true;
  try {
    const messages = [...history.slice(-10), { role: "user", content: text }];
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ messages }) });
    if (!r.ok) throw new Error((await r.json()).error?.message || "它没听清");
    const rd = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let out = "";
    for (;;) {
      const { done, value } = await rd.read();
      if (done) break;
      if (value) { if (!out) mood("talking"); out += value; bubble(out.trimStart()); }
    }
    out = out.trim();
    if (out) history = [...messages, { role: "assistant", content: out }];
    else bubble("（它张了张嘴，什么也没说）");
  } catch (err) { bubble(""); throw err; } finally { talking = null; mood(""); }
}));
$("fresh").onclick = () => { history = []; bubble(""); $("you").hidden = true; toast("好，换个新话题。"); };

// ---------- long jobs ----------
const VERB = { feed: "吃饭", pet: "享受抚摸", wear: "换基因", restore: "回到过去", exam: "考试" };
function curve(t) {
  if (!["feed", "pet"].includes(t.kind) || !t.loss.length) return "";
  const H = 90, held = t.curve.filter((c) => c[1] !== null);
  const smooth = t.loss.map((_, i) => { const s = t.loss.slice(Math.max(0, i - 4), i + 1); return s.reduce((a, b) => a + b) / s.length; });
  const X = (i) => 6 + (i / Math.max(t.total, 1)) * 330;
  const line = (p, c, w) => `<polyline points="${p.map((q) => q.map((n) => n.toFixed(1)).join(",")).join(" ")}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round"/>`;
  const tag = (y, c, s) => `<text x="352" y="${y}" font-size="12.5" fill="${c}">${s}</text>`;
  if (t.kind === "pet") {
    const p = held.map(([s, v]) => [X(s), H - 10 - v * 70]);
    return line(p, "#d6457a", 3.5) + tag(34, "#b8315f", "更听你的话的比例") + tag(54, "#b8315f", pct(held.at(-1)?.[1] || 0));
  }
  const top = Math.max(...smooth, ...held.map((h) => h[1])) * 1.05, Y = (v) => 8 + (1 - v / top) * 74;
  return line(smooth.map((v, i) => [X(i + 1), Y(v)]), "#ef6f4e", 3) + line(held.map(([s, v]) => [X(s), Y(v)]), "#3a66c4", 3.5) +
    held.map(([s, v]) => `<circle cx="${X(s)}" cy="${Y(v)}" r="4" fill="#3a66c4"/>`).join("") +
    tag(30, "#c44d2e", `● 吃过的题 错 ${smooth.at(-1).toFixed(2)}`) + (held.length ? tag(54, "#3a66c4", `● 没见过的题 错 ${held.at(-1)[1].toFixed(2)}`) : "") + tag(76, "#6d6585", "越低越好");
}
function setBusy(b) {
  busy = b; $("meal").hidden = !b; $("talk").hidden = b; $("stage").classList.toggle("busy", b);
  document.querySelectorAll("[data-gpu]").forEach((x) => (x.disabled = b || x.dataset.off === "1"));
}
async function follow(t) {
  setBusy(true); bubble(""); $("you").hidden = true; $("explain").hidden = true;
  const old = lab.state;
  mood({ feed: "eating", pet: "petted", exam: "thinking" }[t.kind] || "mutating");
  const snack = t.kind === "feed" ? [t.food.emoji || "🍱"] : t.kind === "pet" ? ["💗"] : null;
  let n = 0;
  while (t.running) {
    $("mealTitle").textContent = t.phase + (t.total ? `：第 ${t.step} / ${t.total} ${t.kind === "feed" ? "口" : t.kind === "exam" ? "张卷子" : "下"}` : "……");
    $("mealBar").style.width = t.total ? pct(t.step / t.total) : "4%";
    $("curve").innerHTML = curve(t); $("curve").style.display = $("curve").innerHTML ? "" : "none";
    $("stop").hidden = !["feed", "pet"].includes(t.kind) || t.phase === "变身中";
    $("mealHint").textContent = t.phase === "变身中" ? "正在给它做体检，看看它真的变了什么。" :
      t.kind === "feed" ? "蓝线往下走，是真学会了；红线往下、蓝线往上，就是在死记硬背。" : "";
    if (t.phase === "变身中") mood("mutating"); else if (snack && n++ % 3 === 0) puff(snack, 5, 375, "bite");
    await wait(350);
    t = (await api("/api/status")).task;
  }
  setBusy(false); mood("");
  if (t.error) { await refresh(); toast(t.error); return; }
  if (t.kind === "exam") { exam = t.result; hop(); show("work"); return; }
  lab = await api("/api/lab"); history = [];
  puff(["💨", "✨", "💥"]); mood("mutating");
  await morph(lab.state.look); hop();
  dna = {}; show("body", { old, seconds: t.result.train_seconds, steps: t.result.steps, agree: t.result.agree });
  bubble(lab.state.look.note);
}
const run = (path, body) => guard(async () => { if (!busy) await follow(await api(path, body)); })();
$("stop").onclick = guard(async () => { await api("/api/cancel", {}); toast("好，这就停下。"); });

async function refresh() {
  lab = await api("/api/lab"); shape = toShape(lab.state.look); paint(); show(tab);
}

// ---------- panels ----------
const P = $("panel");
document.querySelectorAll("nav button").forEach((b) => (b.onclick = () => show(b.dataset.tab)));
function show(name, extra) {
  P.querySelectorAll("[data-draft]").forEach((x) => (drafts[x.dataset.draft] = x.type === "checkbox" ? x.checked : x.value));
  const same = tab === name, at = P.scrollTop;
  tab = name;
  document.querySelectorAll("nav button").forEach((b) => b.setAttribute("aria-selected", b.dataset.tab === name));
  P.innerHTML = panels[name](extra);
  P.querySelectorAll("[data-draft]").forEach((x) => { const v = drafts[x.dataset.draft]; if (v !== undefined) x.type === "checkbox" ? (x.checked = v) : (x.value = v); });
  P.scrollTop = same && !extra ? at : 0;
  setBusy(busy);
}
const field = (k, label, ph = "") => `<label class="f"><span>${label}</span><input data-draft="${k}" placeholder="${ph}"></label>`;
const geneOf = (id) => lab.genes.find((g) => g.id === id);
const when = (s) => s.slice(5, 16).replace("T", " ");

const panels = {
  feed() {
    const f = lab.foods.find((x) => x.id === pick.food);
    return `<h2>今天吃什么？</h2><p class="dim">点一份食物，或者直接拖到它嘴边。吃什么，就往哪个方向长。</p>
      ${lab.foods.map((x) => `<button class="food" draggable="true" data-food="${esc(x.id)}" aria-pressed="${x.id === pick.food}"><span class="e">${esc(x.emoji)}</span><b>${esc(x.name)}</b><small>${esc(x.description)}（${x.count} 条）</small></button>`).join("")}
      ${f ? `<p class="dim">尝一口：“${esc(f.taste[0][1].slice(0, 60))}”</p>` : ""}
      <h3>吃多少</h3><div class="seg">${[["small", "一小口"], ["normal", "一份"], ["huge", "一大桶"]].map(([v, n]) => `<label><input type="radio" name="portion" value="${v}" ${pick.portion === v ? "checked" : ""}>${n}</label>`).join("")}</div>
      ${pick.portion === "huge" ? `<p class="warn">一大桶很容易撑坏：它会死记硬背，这是真的会发生的。之前的存档都在，可以退回来。</p>` : ""}
      <label class="f"><span>瞄准一个词（可以不填）：带这个词的内容会多吃两遍</span><input id="aim" value="${esc(pick.aim)}" placeholder="${f ? "比如：" + esc(f.keywords[0]) : "先选一份食物"}"></label>
      <button class="go" data-gpu data-act="feed" ${f ? "" : 'data-off="1"'}>${f ? `喂它吃${esc(f.name)}` : "先选一份食物"}</button>
      <details ${drafts.foodText ? "open" : ""}><summary>自己做一份食物</summary>
        ${field("foodName", "名字", "奶奶的菜谱")}${field("foodTopic", "方向", "做菜")}${field("foodKeys", "关键词，用逗号隔开（用来看它爱不爱聊这个）", "锅, 盐, 火候")}
        <label class="f"><span>内容：直接贴一段文字，或者每行写「问题 => 回答」</span><textarea data-draft="foodText"></textarea></label>
        <button class="plain" data-act="cook">做好了</button><p class="dim">只存在这台电脑里，不会上传。</p></details>`;
  },
  pet() {
    const left = lab.min_picks - lab.picks;
    return `<h2>摸摸它</h2><p class="dim">它说两句，你点更喜欢的那句。攒够 ${lab.min_picks} 次，它就会照你的喜好练一轮。</p>
      <div class="row"><b>已经摸了 ${lab.picks} 次</b><button class="go" data-gpu data-act="pet" ${left > 0 ? 'data-off="1"' : ""}>${left > 0 ? `还差 ${left} 次` : "练一轮"}</button></div>
      <div class="bar"><i style="width:${pct(Math.min(1, lab.picks / lab.min_picks))}"></i></div>
      ${pair ? `<h3>${esc(pair.prompt)}</h3>${pair.answers.map((a, i) => `<button class="answer" data-pick="${i}">${esc(a)}</button>`).join("")}<button class="plain" data-gpu data-act="pair">都不喜欢，换一对</button>` :
        `${field("petAsk", "问它什么（不填就随便问）", "怎么让早上不那么困？")}<button class="go" data-gpu data-act="pair">让它说两句</button>`}`;
  },
  body(x) {
    const F = lab.state.look.features, C = { fur: "#c98f4a", stripes: "#7a5fb0", belly: "#e58b6b", eyes: "#d6457a", horns: "#d9b341", mouth: "#8c2f4b", limbs: "#3fae7a", size: "#6b8fd6" };
    let top = `<h2>体检表</h2><p>${esc(lab.state.look.note)}</p>`;
    if (x?.old) {
      const before = Object.fromEntries((x.old.measures.said || []).map(([q, a]) => [q, a]));
      top = `<h2>它变了！</h2><div class="vs"><div>${thumb(x.old.look)}之前</div><div>${thumb(lab.state.look)}现在</div></div>
        <p>${esc(lab.state.look.note)}${x.seconds ? ` 这一轮练了 ${x.steps} 步，用了 ${x.seconds} 秒。` : ""}${x.agree !== undefined ? ` 你选的 ${lab.genes.at(-1).picks.length} 对里，${pct(x.agree)} 更合你心意了。` : ""}</p>
        <h3>同一句话，它的回答</h3>${lab.state.measures.said.slice(0, 3).map(([q, a]) => `<p class="dim">问：${esc(q)}</p><div class="said"><b>之前</b>${esc((before[q] || "").slice(0, 110))}</div><div class="said" style="border-color:var(--hot)"><b>现在</b>${esc(a.slice(0, 110))}</div>`).join("")}
        <h3>体检表</h3>`;
    }
    return top + `<p class="dim">它的每个部位都是量出来的。点一下看原因，也可以直接点它身上。</p>` +
      Object.entries(F).map(([k, f]) => `<button class="feat" data-feat="${k}"><div class="row"><b>${esc(f.name)}${k === "limbs" ? ` ${f.pairs} 对` : ""}</b><span class="dim">${pct(f.value)}</span></div><div class="bar"><i style="width:${pct(f.value)};--c:${C[k] || esc(f.mix?.[0]?.color || "#999999")}"></i></div><span class="dim">${esc(f.measure)}</span></button>`).join("");
  },
  genes() {
    if (!lab.genes.length) return `<h2>基因</h2><p>还没有基因。喂它一顿，就会得到第一个。</p>`;
    const on = Object.fromEntries(lab.state.worn.map((w) => [w.gene, w.weight]));
    const val = (g) => dna[g.id] ?? on[g.id] ?? 0;
    return `<h2>基因</h2><p class="dim">每顿饭都留下一个基因。拉动比例来混搭，拉到 0 就是摘掉。</p>
      <button class="go" data-gpu data-act="wear">换上这个搭配</button>
      ${[...lab.genes].reverse().map((g) => `<div class="gene"><div class="row"><b>${esc(g.emoji)} ${esc(g.name)}${g.meals > 1 ? ` · 第 ${g.meals} 顿` : ""}</b><span data-w="${g.id}">${pct(val(g))}</span></div>
        <input type="range" min="0" max="${lab.max_weight}" step="0.05" value="${val(g)}" data-gene="${g.id}" aria-label="${esc(g.name)} 的比例">
        <details style="margin:0"><summary class="dim">来历</summary><div class="dim">${when(g.created)}，练了 ${g.steps} 步（一共 ${g.total_steps} 步），${g.seconds} 秒<br>
        ${g.kind === "pet" ? `来自 ${g.picks.length} 次抚摸` : `吃的：${g.foods.map((f) => `${esc(f.name)} ${esc(f.version)}`).join("、")}${g.settings.aim ? `，瞄准「${esc(g.settings.aim)}」` : ""}`}<br>
        上一代：${g.parents.map((p) => esc(geneOf(p)?.name || p) + ` · 第 ${geneOf(p)?.meals ?? "?"} 顿`).join("、") || "没有，从头开始"}<br>
        练的时候还戴着：${g.trained_with.map((w) => `${esc(geneOf(w.gene)?.name || w.gene)} ${pct(w.weight)}`).join("、") || "没有"}<br>
        大脑：<code>${esc(g.base.model)}@${esc(g.base.revision.slice(0, 8))}</code><br>文件夹：<code>saves/genes/${esc(g.id)}</code></div></details></div>`).join("")}`;
  },
  work() {
    const res = exam && `<h3>${esc(exam.name)}：成绩</h3>
      ${exam.leaked.length ? `<p class="warn">有 ${exam.leaked.length} 道考题它吃过，分数会虚高。</p>` : ""}
      ${exam.rows.map((r) => `<div class="score"><span>${esc(r.label)}</span><b>${r.right} / ${exam.items.length}</b><div class="bar"><i style="width:${pct(r.right / exam.items.length)}"></i></div></div>`).join("")}
      <details><summary>看它现在的答卷</summary>${exam.items.map(([q, a], i) => { const s = exam.rows.at(-1).sheet[i]; return `<div class="item"><b>${esc(q)}</b><br><span class="${s.right ? "ok" : "no"}">${s.right ? "✔" : "✘"} ${esc(s.answer.slice(0, 200))}</span>${s.right ? "" : `<br>正确：${esc(a)}`}</div>`; }).join("")}</details>`;
    const url = location.origin + "/v1";
    return `<h2>上岗考试</h2><p class="dim">训练前后做同一张卷子，才知道是不是真的有长进。</p>
      ${lab.jobs.map((j) => `<div class="gene"><b>${esc(j.name)}</b> <span class="dim">${j.items.length} 题</span><p class="dim">${esc(j.description)}</p><button class="plain" data-gpu data-job="${esc(j.id)}">开始考试</button></div>`).join("")}
      ${res || ""}
      <details ${drafts.jobText ? "open" : ""}><summary>自己出一份工作</summary>${field("jobName", "工作名字", "给客人留言分类")}
        <label class="f"><span>例子：每行一条「问题 => 正确答案」</span><textarea data-draft="jobText" placeholder="东西坏了怎么退？ => 退货&#10;什么时候发货？ => 物流"></textarea></label>
        <label class="f"><span>怎么算对</span><select data-draft="jobMode"><option value="exact">回答要一模一样</option><option value="contains">回答里有正确答案就行</option></select></label>
        ${field("jobTell", "说明书（可以不填）：看看不训练、只用嘴说，它能考几分", "把留言分成：退货、物流、其他。只回答类别。")}
        <label><input type="checkbox" data-draft="jobSplit"> 拿三分之二做成食物，剩下的当考题（至少 12 条）</label>
        <p></p><button class="plain" data-act="job">出好了</button></details>
      <h3>让别的程序用它</h3><p class="dim">凡是能填「OpenAI 接口地址」的软件都能接上。只有这台电脑能用，而且实验室要开着。</p>
      <pre>地址：${esc(url)}\n密钥：随便填\n模型：monster</pre>
      <p class="dim">想固定用现在这一版，模型就填 <code>monster@${lab.state.n}</code>，以后再喂也不会变。</p>`;
  },
  book() {
    return `<h2>成长册</h2><p class="dim">每一次变化都有存档，随时可以回去，回去也不会丢掉后面的。</p>
      ${[...lab.states].reverse().map((s) => `<div class="page"><div>${thumb(s.look)}</div><div><b>${s.n}. ${esc(s.title)}</b> ${s.id === lab.state.id ? '<span class="now">现在</span>' : ""}<br><span class="dim">${when(s.created)}　${s.worn.map((w) => `${esc(geneOf(w.gene)?.emoji)}${pct(w.weight)}`).join(" ") || "没戴基因"}</span><br>
        ${s.id === lab.state.id ? "" : `<button class="plain" data-gpu data-back="${s.id}">回到这里</button>`}</div></div>`).join("")}`;
  },
};

const val = (k) => (P.querySelector(`[data-draft="${k}"]`)?.value ?? "").trim();
const clear = (...ks) => ks.forEach((k) => { delete drafts[k]; const x = P.querySelector(`[data-draft="${k}"]`); if (x) x.type === "checkbox" ? (x.checked = false) : (x.value = ""); });
const feedNow = () => run("/api/feed", { food: pick.food, portion: pick.portion, aim: pick.aim });
const acts = {
  feed: feedNow,
  pet: () => { pair = null; return run("/api/pet/train", {}); },
  async pair() { mood("thinking"); try { pair = await api("/api/pet/pair", { prompt: val("petAsk") }); } finally { mood(""); } show("pet"); },
  wear() {
    const on = Object.fromEntries(lab.state.worn.map((w) => [w.gene, w.weight]));
    return run("/api/wear", { worn: Object.entries({ ...on, ...dna }).map(([gene, weight]) => ({ gene, weight })) });
  },
  async cook() {
    const r = await api("/api/foods", { name: val("foodName"), topic: val("foodTopic"), text: P.querySelector('[data-draft="foodText"]').value, keywords: val("foodKeys").split(/[,，、]/) });
    clear("foodName", "foodTopic", "foodKeys", "foodText"); lab = await api("/api/lab"); pick.food = r.id; show("feed");
    toast(`做好了：${r.count} 条拿来吃，${r.held_out} 条留着考它。`);
  },
  async job() {
    const split = P.querySelector('[data-draft="jobSplit"]').checked;
    const j = await api("/api/jobs", { name: val("jobName"), text: P.querySelector('[data-draft="jobText"]').value, mode: val("jobMode"), instruction: val("jobTell"), split });
    clear("jobName", "jobText", "jobTell", "jobSplit"); lab = await api("/api/lab");
    if (j.food) { pick.food = j.food; show("feed"); toast("练习题已经做成食物了，喂完再去考试。"); } else { show("work"); toast("出好了，可以开始考试。"); }
  },
};
P.addEventListener("click", guard(async (e) => {
  const b = e.target.closest("button"); if (!b || b.disabled) return;
  const d = b.dataset;
  if (d.food) { pick.food = pick.food === d.food ? null : d.food; show("feed"); }
  else if (d.feat) { const r = $("monster").getBoundingClientRect(); explain(d.feat, r.right - 40, r.top + 40); e.stopPropagation(); }
  else if (d.pick) { const p = pair; pair = null; lab.picks = (await api("/api/pet/pick", { pair: p.id, choice: +d.pick })).picks; puff(["💗"]); mood("petted"); setTimeout(() => M.classList.contains("petted") && !busy && mood(""), 900); clear("petAsk"); show("pet"); }
  else if (d.job) await run(`/api/jobs/${d.job}/run`, {});
  else if (d.back) await run("/api/restore", { state: d.back });
  else if (d.act) { b.disabled = true; try { await acts[d.act](); } finally { if (b.isConnected) setBusy(busy); } }
}));
P.addEventListener("input", (e) => {
  const t = e.target;
  if (t.id === "aim") pick.aim = t.value;
  if (t.name === "portion") { pick.portion = t.value; show("feed"); }
  if (t.dataset.gene) { dna[t.dataset.gene] = +t.value; P.querySelector(`[data-w="${t.dataset.gene}"]`).textContent = pct(+t.value); }
});
P.addEventListener("dragstart", (e) => { const f = e.target.closest?.("[data-food]"); if (f) { e.dataTransfer.setData("text/plain", f.dataset.food); mood("thinking"); } });
P.addEventListener("dragend", () => { if (!busy) mood(""); });
$("stage").addEventListener("dragover", (e) => e.preventDefault());
$("stage").addEventListener("drop", (e) => {
  e.preventDefault();
  const id = e.dataTransfer.getData("text/plain");
  if (lab?.foods.some((f) => f.id === id) && !busy) { pick.food = id; show("feed"); feedNow(); }
});

// ---------- start ----------
(async function hatch() {
  for (;;) {
    let s;
    try { s = await api("/api/status"); } catch { $("eggText").textContent = "连不上小怪兽，请重新双击「启动」。"; await wait(2000); continue; }
    if (s.boot_error) { $("eggText").textContent = "孵化失败：" + s.boot_error; $("egg").querySelector("svg").style.animation = "none"; return; }
    if (s.ready) {
      await refresh(); $("egg").remove(); hop();
      if (s.task?.running) await guard(follow)(s.task); else bubble(lab.state.look.note);
      return;
    }
    $("eggText").textContent = "正在孵化……（把大脑装进显卡，大约十几秒）"; await wait(700);
  }
})();
