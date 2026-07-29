/* =====================================================================
   TOKENIZER — vì sao tiếng Việt "đắt token" · reel 2 hồi
   ---------------------------------------------------------------------
   Khung: template/architecture-versus  (engine giữ nguyên từ scene.js)

   Chốt nội dung — số liệu ĐO THẬT bằng bpelab/selftest.py, không suy đoán:
   - Cùng chuỗi "Tiếng Việt có dấu":
       bộ BPE học corpus CHỈ tiếng Anh  → 22 token, dấu vỡ thành byte trần
         ['T','i','‹e1›','‹ba›','‹bf›','n','g','·','V','i','‹e1›','‹bb›','‹87›',…]
       bộ BPE học corpus cân bằng VI+EN →  9 token
         ['T','iếng','·','V','iệ','t','·có','·d','ấu']
     → chênh 2.4×. Văn bản không đổi, ngôn ngữ không đổi.
   - Cả hai đều là byte-level BPE, cùng cỡ vocab 420, cùng thuật toán.
     Khác duy nhất: corpus huấn luyện.
   - Kết luận đúng: tiếng Việt đắt trên mô hình thương mại vì corpus của
     CHÚNG thiên về tiếng Anh — không phải vì bản thân tiếng Việt.
   ===================================================================== */

const CONFIG = {
  fps: 30,

  eyebrow: "TOKENIZER · BYTE-PAIR ENCODING",
  credit:  { url: "https://github.com/khaitrang1995", label: "© github.com/khaitrang1995" },

  acts: [
    /* ------- HỒI 1 — bộ mã hoá học tiếng Anh: dấu vỡ vụn -------------- */
    {
      dur: 7,
      tone: "rose",
      nodeW: 270,
      title:    { main: "TIẾNG VIỆT", accent: "22 TOKEN" },
      subtitle: "bộ mã hoá học corpus chỉ tiếng Anh",
      hook:     "«Tiếng Việt có dấu» — mỗi dấu thanh vỡ thành 3 byte",
      caption:  "không có luật gộp nào cho tiếng Việt → rơi về từng byte một",
      legend: [
        { label: "vào",       tone: "blue" },
        { label: "luật gộp",  tone: "amber" },
        { label: "vỡ byte",   tone: "rose" },
      ],
      // y=930 chứ không phải 905: cờ trạng thái nhô lên -14px khỏi ô icon,
      // bộ dò chồng khối đo hộp layout nên không bắt được va chạm của cờ.
      nodes: [
        { id:"txt",  label:"VĂN BẢN", sub:"Tiếng Việt có dấu",  icon:"quote", tone:"blue",  x:540, y:700 },
        { id:"byte", label:"BYTE",    sub:"17 ký tự → 24 byte", icon:"bytes", tone:"amber", x:250, y:930 },
        { id:"rule", label:"LUẬT",    sub:"học từ corpus EN",   icon:"merge", tone:"amber", x:540, y:930 },
        { id:"out",  label:"TOKEN",   sub:"‹e1›‹ba›‹bf› vỡ vụn", icon:"chip", tone:"rose", x:830, y:930, flag:"VỠ BYTE" },
      ],
      links: [
        { id:"l1", from:"txt",  to:"byte", bend: 0,    tone:"blue",  dashed:true, packets:2 },
        { id:"l2", from:"byte", to:"rule", bend: 0.26, tone:"amber", dashed:true, packets:2 },
        { id:"l3", from:"rule", to:"out",  bend: 0.26, tone:"amber", dashed:true, packets:2 },
      ],
      stats: [
        { value:22, suffix:" TOKEN", label:"CHO 17 KÝ TỰ", tone:"rose", x:540, y:1180, at:5.0 },
      ],
      fail: { at: 4.3, nodes:["out"], links:["l3"] },
    },

    /* ------- HỒI 2 — cùng thuật toán, đổi corpus: 9 token ------------- */
    {
      dur: 7,
      tone: "teal",
      nodeW: 270,
      title:    { main: "CÙNG CÂU", accent: "9 TOKEN" },
      subtitle: "cùng thuật toán · chỉ đổi corpus huấn luyện",
      hook:     "«iếng» «iệ» «·có» «·d» «ấu» — gộp được cả cụm có dấu",
      caption:  "tiếng Việt không đắt — bộ mã hoá học tiếng Anh mới làm nó đắt",
      legend: [
        { label: "vào",       tone: "teal" },
        { label: "luật gộp",  tone: "violet" },
        { label: "token ra",  tone: "teal" },
      ],
      nodes: [
        { id:"txt",  label:"VĂN BẢN", sub:"Tiếng Việt có dấu",   icon:"quote", tone:"teal",   x:540, y:700 },
        { id:"byte", label:"BYTE",    sub:"vẫn 24 byte như cũ",  icon:"bytes", tone:"teal",   x:250, y:930 },
        { id:"rule", label:"LUẬT",    sub:"học từ corpus VI+EN", icon:"merge", tone:"violet", x:540, y:930 },
        { id:"out",  label:"TOKEN",   sub:"iếng, iệ, ·có, ấu", icon:"chip", tone:"teal",   x:830, y:930 },
      ],
      links: [
        { id:"m1", from:"txt",  to:"byte", bend: 0,    tone:"teal",   dashed:true, packets:2 },
        { id:"m2", from:"byte", to:"rule", bend: 0.26, tone:"teal",   dashed:true, packets:2 },
        { id:"m3", from:"rule", to:"out",  bend: 0.26, tone:"violet", dashed:true, packets:3 },
      ],
      stats: [
        // Bộ đếm dùng Math.round nên value PHẢI là số nguyên. Tỉ lệ thật là
        // 2.44× — viết 2.4 vào đây sẽ hiện ra "2". Dùng phần trăm nguyên.
        { value:59, suffix:"% ÍT HƠN", label:"22 TOKEN → 9 TOKEN", tone:"teal", x:540, y:1180, at:5.0 },
      ],
    },
  ],
};

/* =====================================================================
   ICONS
   ===================================================================== */
const ICONS = {
  chat:  `<path d="M6 10h36v26H24l-10 8v-8H6z"/><path d="M14 20h20M14 27h13"/>`,
  search:`<circle cx="21" cy="21" r="13"/><path d="M31 31l12 12"/>`,
  db:    `<ellipse cx="24" cy="12" rx="16" ry="6"/><path d="M8 12v24c0 3.3 7.2 6 16 6s16-2.7 16-6V12"/><path d="M8 24c0 3.3 7.2 6 16 6s16-2.7 16-6"/>`,
  stack: `<rect x="16" y="8" width="24" height="24" rx="4"/><rect x="8" y="16" width="24" height="24" rx="4"/><path d="M20 28h6M23 25v6"/>`,
  chip:  `<rect x="10" y="10" width="28" height="28" rx="5"/><circle cx="18" cy="18" r="3"/><circle cx="30" cy="30" r="3"/><circle cx="30" cy="18" r="3"/><circle cx="18" cy="30" r="3"/><path d="M18 18l12 12M30 18L18 30"/>`,
  check: `<path d="M10 25l10 10 18-22"/>`,
  queue: `<rect x="6" y="14" width="12" height="20" rx="3"/><rect x="21" y="14" width="12" height="20" rx="3"/><rect x="36" y="14" width="8" height="20" rx="3"/>`,
  gate:  `<path d="M6 34V18l18-8 18 8v16"/><path d="M6 34h36M18 34V24h12v10"/>`,
  cloud: `<path d="M14 34a8 8 0 010-16 11 11 0 0121-3 8 8 0 011 19z"/>`,
  // thêm cho deck AHP
  code:   `<path d="M18 14L8 24l10 10M30 14l10 10-10 10"/>`,
  window: `<rect x="6" y="10" width="36" height="28" rx="4"/><path d="M6 19h36"/><circle cx="12" cy="14.5" r="1.6"/><circle cx="18" cy="14.5" r="1.6"/>`,
  term:   `<rect x="6" y="10" width="36" height="28" rx="4"/><path d="M14 20l6 5-6 5M26 31h9"/>`,
  // thêm cho deck TOKENIZER
  quote:  `<path d="M6 10h36v28H20l-8 6v-6H6z"/><path d="M15 20v6M21 20v6M27 20v6M33 20v6"/>`,
  bytes:  `<rect x="5" y="14" width="11" height="20" rx="2"/><rect x="18.5" y="14" width="11" height="20" rx="2"/><rect x="32" y="14" width="11" height="20" rx="2"/><path d="M8 24h5M21.5 24h5M35 24h5"/>`,
  merge:  `<path d="M9 12h8l10 12 10 12h2"/><path d="M9 36h8l10-12"/><path d="M35 32l6 4-6 4"/><circle cx="27" cy="24" r="3.5"/>`,
  host:   `<rect x="7" y="9" width="34" height="12" rx="3"/><rect x="7" y="27" width="34" height="12" rx="3"/><path d="M14 15h.01M14 33h.01M23 15h10M23 33h10"/>`,
};

const GH_MARK = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27s1.36.09 2 .27c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>`;

/* =====================================================================
   UTIL
   ===================================================================== */
const $  = (s, r = document) => r.querySelector(s);
const clamp = (v, a, b) => v < a ? a : v > b ? b : v;
const lerp  = (a, b, t) => a + (b - a) * t;
const tone  = (name) => `var(--${name})`;

const Ease = {
  linear: t => t,
  out:    t => 1 - Math.pow(1 - t, 3),
  outQ:   t => 1 - Math.pow(1 - t, 5),
  inOut:  t => t < .5 ? 4*t*t*t : 1 - Math.pow(-2*t + 2, 3) / 2,
  back:   t => { const c = 1.7; return 1 + (c+1)*Math.pow(t-1,3) + c*Math.pow(t-1,2); },
};

function rnd(seed){ const x = Math.sin(seed * 9973.7) * 43758.5453; return x - Math.floor(x); }

function xform(el, k, v){
  el._t = el._t || { x:0, y:0, s:1, r:0 };
  el._t[k] = v;
  const t = el._t;
  el.style.transform = `translate3d(${t.x}px,${t.y}px,0) scale(${t.s}) rotate(${t.r}deg)`;
}

/* =====================================================================
   TIMELINE
   ===================================================================== */
class Timeline {
  constructor(){ this.acts = []; this.duration = 0; }

  add(at, dur, fn, ease = Ease.out){
    this.acts.push({ at, dur: dur || 1e-6, fn, ease });
    this.duration = Math.max(this.duration, at + (dur || 0));
    return this;
  }

  loop(at, dur, fn){
    return this.add(at, dur, (_e, _p, t) => fn(clamp(t, at, at + dur) - at), Ease.linear);
  }

  to(el, props, { at = 0, dur = .6, ease = Ease.out } = {}){
    return this.add(at, dur, (e) => {
      for (const k in props){
        const [a, b] = props[k];
        const v = lerp(a, b, e);
        if (k === "opacity") el.style.opacity = v;
        else if (k === "blur") el.style.filter = v < .05 ? "none" : `blur(${v}px)`;
        else xform(el, k, v);
      }
    }, ease);
  }

  seek(t){
    for (const a of this.acts){
      const p = clamp((t - a.at) / a.dur, 0, 1);
      a.fn(a.ease(p), p, t);
    }
  }
}

/* =====================================================================
   BUILD DOM
   ===================================================================== */
const stage = $("#stage");
const ACTS  = [];

function build(){
  $("#eyebrow").textContent = CONFIG.eyebrow || "ARCHITECTURE";
  const credit = CONFIG.credit || {};
  const creditEl = $("#credit");
  creditEl.href = credit.url || "https://github.com/khaitrang1995";
  creditEl.setAttribute("aria-label", credit.label || "GitHub");
  creditEl.innerHTML = `${GH_MARK}<span></span>`;
  $("span", creditEl).textContent = credit.label || "© github.com/khaitrang1995";

  $("#dust").innerHTML = Array.from({length:26}, (_, i) =>
    `<i style="left:${(rnd(i)*1040+20)|0}px; top:${(rnd(i+99)*1500+240)|0}px"></i>`).join("");

  const host = $("#acts");
  let cursor = 0;

  CONFIG.acts.forEach((cfg, ai) => {
    const el = document.createElement("div");
    el.className = "act";
    el.dataset.act = ai;
    if (cfg.nodeW) el.style.setProperty("--node-w", cfg.nodeW + "px");
    el.style.setProperty("--tone-act", tone(cfg.tone || "teal"));

    el.innerHTML = `
      <header class="head">
        <h1 class="title">${cfg.title.accent
          ? `${cfg.title.main} <span class="accent">${cfg.title.accent}</span>`
          : cfg.title.main}</h1>
        <p class="subtitle">${cfg.subtitle || ""}</p>
        <div class="hook">${cfg.hook || ""}</div>
      </header>
      <div class="diagram">
        <svg class="wires" viewBox="0 0 1080 1920" preserveAspectRatio="none"></svg>
        <div class="nodes"></div>
        <div class="hud"></div>
      </div>
      <footer class="foot">
        <div class="caption">${cfg.caption || ""}</div>
        <div class="legend">${(cfg.legend || [])
          .map(l => `<span style="--tone:${tone(l.tone)}"><i></i>${l.label}</span>`).join("")}</div>
      </footer>`;
    host.appendChild(el);

    const act = {
      cfg, el,
      head:    $(".head", el),
      foot:    $(".foot", el),
      diagram: $(".diagram", el),
      nodes: {}, links: [], stats: [],
      t0: cursor, t1: cursor + cfg.dur,
    };
    cursor = act.t1;

    const box = $(".nodes", el);
    (cfg.nodes || []).forEach(n => {
      const nd = document.createElement("div");
      nd.className = "node";
      nd.dataset.id = n.id;
      nd.style.cssText = `--x:${n.x}px; --y:${n.y}px; --tone:${tone(n.tone)}`;
      nd.innerHTML = `
        <div class="node__box">
          <svg viewBox="0 0 48 48">${ICONS[n.icon] || ICONS.chip}</svg>
          ${n.flag ? `<div class="node__flag">${n.flag}</div>` : ""}
        </div>
        <div class="node__text">
          <div class="node__label">${n.label}</div>
          <div class="node__sub">${n.sub || ""}</div>
        </div>`;
      box.appendChild(nd);
      act.nodes[n.id] = { el: nd, x: n.x, y: n.y };
    });

    const svg = $(".wires", el);
    (cfg.links || []).forEach((L) => {
      const a = act.nodes[L.from], b = act.nodes[L.to];
      if (!a || !b) { console.warn("[scene] link trỏ vào node không có:", L); return; }
      const mx = (a.x + b.x) / 2, my = (a.y + b.y) / 2;
      const dx = b.x - a.x, dy = b.y - a.y;
      const cx = mx - dy * (L.bend || 0);
      const cy = my + dx * (L.bend || 0);

      const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
      p.setAttribute("class", "wire");
      p.setAttribute("d", `M ${a.x} ${a.y} Q ${cx} ${cy} ${b.x} ${b.y}`);
      p.style.setProperty("--tone", tone(L.tone));
      svg.appendChild(p);

      const dots = [];
      for (let k = 0; k < (L.packets || 0); k++){
        const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        c.setAttribute("class", "packet");
        c.setAttribute("r", 7);
        c.style.setProperty("--tone", tone(L.tone));
        svg.appendChild(c);
        dots.push(c);
      }
      act.links.push({ ...L, path: p, len: p.getTotalLength(), dots });
    });

    const hud = $(".hud", el);
    (cfg.stats || []).forEach((s, i) => {
      const st = document.createElement("div");
      st.className = "stat";
      st.dataset.id = `stat:${s.label || i}`;
      st.style.cssText = `--x:${s.x}px; --y:${s.y}px; --tone:${tone(s.tone)}`;
      st.innerHTML = `<div class="stat__v">0</div><div class="stat__l">${s.label}</div>`;
      hud.appendChild(st);
      act.stats.push({ ...s, el: st, vEl: $(".stat__v", st) });
    });

    ACTS.push(act);
  });
}

/* =====================================================================
   BALANCE
   ===================================================================== */
const STAGE_H = 1920;

function boxOf(el){
  return { t: el.offsetTop, b: el.offsetTop + el.offsetHeight,
           l: el.offsetLeft, r: el.offsetLeft + el.offsetWidth };
}

function balance(){
  const brand = $("#brand");
  stage.style.setProperty("--brand-h", (brand.offsetHeight + 10) + "px");

  const gap = parseFloat(getComputedStyle(stage).getPropertyValue("--band-gap")) || 40;
  const problems = [];

  ACTS.forEach((act, ai) => {
    const parts = [...act.el.querySelectorAll(".node, .stat")];
    if (!parts.length) return;

    act.diagram.style.transform = "none";

    const bandTop = act.head.offsetTop + act.head.offsetHeight + gap;
    const bandBot = act.foot.offsetTop - gap;
    const bandH   = bandBot - bandTop;

    let top = Infinity, bottom = -Infinity;
    for (const el of parts){
      const b = boxOf(el);
      top = Math.min(top, b.t);
      bottom = Math.max(bottom, b.b);
    }

    const s  = bandH > 0 ? Math.min(1, bandH / (bottom - top)) : 1;
    const c0 = (top + bottom) / 2;
    const c1 = (bandTop + bandBot) / 2;
    const dy = c1 - (STAGE_H / 2 + (c0 - STAGE_H / 2) * s);

    act.diagram.style.transform =
      `translate3d(0,${dy.toFixed(2)}px,0) scale(${s.toFixed(4)})`;

    if (ai === 0){
      stage.style.setProperty("--band-top", bandTop + "px");
      stage.style.setProperty("--band-h",   bandH + "px");
    }

    parts.forEach(el => el.classList.remove("clash"));
    for (let i = 0; i < parts.length; i++){
      for (let j = i + 1; j < parts.length; j++){
        const a = boxOf(parts[i]), b = boxOf(parts[j]);
        if (a.l < b.r && b.l < a.r && a.t < b.b && b.t < a.b){
          parts[i].classList.add("clash");
          parts[j].classList.add("clash");
          problems.push(`hồi ${ai+1}: ${parts[i].dataset.id} ↔ ${parts[j].dataset.id}`);
        }
      }
    }
    if (s < 1){
      console.warn(`[scene] hồi ${ai+1}: sơ đồ cao ${Math.round(bottom-top)}px > dải ${Math.round(bandH)}px → thu nhỏ ${(s*100).toFixed(0)}%`);
    }
  });

  if (problems.length) console.warn("[scene] khối chồng nhau — sửa x/y trong CONFIG:", problems.join(" · "));
}

/* =====================================================================
   TIMELINE DỰNG SẴN
   ===================================================================== */
const tl = new Timeline();
const DUR = CONFIG.acts.reduce((a, x) => a + x.dur, 0);

function choreograph(){
  tl.to($("#grid"), { opacity:[0, 1] }, { at:0, dur:1.6 });
  document.querySelectorAll(".dust i").forEach((d, i) => {
    const drift = 26 + rnd(i+7) * 40;
    tl.add(.4 + rnd(i)*1.2, DUR, (e, p, t) => {
      const k = clamp(t - (.4 + rnd(i)*1.2), 0, DUR);
      d.style.opacity = (.15 + .35 * Math.abs(Math.sin(k * .7 + i))).toFixed(3);
      xform(d, "y", -k * drift * .25);
    }, Ease.linear);
  });

  const eyebrow = $("#eyebrow");
  tl.to(eyebrow,      { opacity:[0,1], y:[14,0], s:[.94,1] }, { at:.05, dur:.55, ease:Ease.back });
  tl.to($("#credit"), { opacity:[0,1], y:[10,0] },            { at:.32, dur:.5 });
  tl.loop(.5, DUR - .5, (k) => {
    eyebrow.style.setProperty("--pulse", (4 + Math.sin(k * (Math.PI*2/2.4)) * 1.6).toFixed(2) + "px");
  });

  ACTS.forEach((act, ai) => {
    const { t0, t1, cfg } = act;
    const isLast = ai === ACTS.length - 1;
    const IN = .55, OUT = .5;

    // Hồi sau dựng cảnh sớm 0.45s, chồng lên lúc hồi trước tan. Chỉ mờ dần
    // khung .act là chưa đủ — chữ và node bên trong có tween riêng.
    const e0 = ai === 0 ? t0 : t0 - .45;

    tl.add(t0, t1 - t0, (_e, _p, t) => {
      const fin  = clamp((t - e0) / (ai === 0 ? IN : .3), 0, 1);
      const fout = isLast ? 0 : clamp((t - (t1 - OUT)) / OUT, 0, 1);
      act.el.style.opacity = (Ease.out(fin) * (1 - Ease.out(fout))).toFixed(3);
      xform(act.el, "y", lerp(26, 0, Ease.out(fin)) - Ease.out(fout) * 22);
    }, Ease.linear);

    const head = act.head;
    tl.to($(".title", head),    { opacity:[0,1], y:[30,0], blur:[9,0] }, { at:e0 + .12, dur:.75, ease:Ease.outQ });
    tl.to($(".subtitle", head), { opacity:[0,1], y:[18,0] },             { at:e0 + .42, dur:.6 });
    tl.to($(".hook", head),     { opacity:[0,1], y:[14,0], s:[.96,1] },  { at:e0 + .68, dur:.55, ease:Ease.back });

    const nodeList = cfg.nodes || [];
    nodeList.forEach((n, i) => {
      const el = act.nodes[n.id].el;
      const at = e0 + 1.0 + i * .3;
      tl.to(el, { opacity:[0,1], y:[24,0], s:[.88,1] }, { at, dur:.6, ease:Ease.back });
      tl.add(at + .6, t1 - (at + .6), (_e, _p, t) => {
        const k = clamp(t, at + .6, t1) - at;
        xform(el, "s", 1 + Math.sin(k * 1.5 + i) * .012);
      }, Ease.linear);
    });

    const wireStart = e0 + 1.0 + nodeList.length * .3 - .2;
    act.links.forEach((L, i) => {
      const at = wireStart + i * .22;
      L.path.style.strokeDasharray  = L.len;
      L.path.style.strokeDashoffset = L.len;

      tl.add(at, .7, (e, p, t) => {
        const f = failOf(act, "links", L.id, t);
        if (f > 0){
          const g = 26 + 90 * f;
          const half = Math.max(0, (L.len - g) / 2);
          L.path.style.strokeDasharray  = `${half} ${g} ${half}`;
          L.path.style.strokeDashoffset = 0;
        } else if (p < 1){
          L.path.style.strokeDasharray  = L.len;
          L.path.style.strokeDashoffset = L.len * (1 - e);
        } else if (L.dashed){
          L.path.style.strokeDasharray  = "9 15";
          L.path.style.strokeDashoffset = -((t * 34) % 24);
        } else {
          L.path.style.strokeDasharray  = L.len;
          L.path.style.strokeDashoffset = 0;
        }
        L.path.style.setProperty("--fail", f.toFixed(3));
      }, Ease.inOut);

      const flowAt = at + .65;
      tl.loop(flowAt, t1 - flowAt, (k) => {
        const t = flowAt + k;
        const alive = 1 - failOf(act, "links", L.id, t);
        L.dots.forEach((c, j) => {
          const cycle = 2.0;
          const u = ((k / cycle) + j / L.dots.length) % 1;
          const pt = L.path.getPointAtLength(u * L.len);
          c.setAttribute("cx", pt.x);
          c.setAttribute("cy", pt.y);
          c.style.opacity = Math.sin(u * Math.PI) * clamp(k / .5, 0, 1) * alive;
        });
      });
    });

    nodeList.forEach(n => {
      const el = act.nodes[n.id].el;
      tl.add(t0, t1 - t0, (_e, _p, t) => {
        el.style.setProperty("--fail", failOf(act, "nodes", n.id, t).toFixed(3));
      }, Ease.linear);
    });

    act.stats.forEach(s => {
      const at = t0 + s.at;
      tl.to(s.el, { opacity:[0,1], y:[20,0], s:[.94,1] }, { at, dur:.55, ease:Ease.back });
      tl.add(at + .08, 1.0, (e) => {
        s.vEl.textContent = Math.round(s.value * e).toLocaleString("en-US") + (s.suffix || "");
      }, Ease.outQ);
    });

    tl.to($(".caption", act.foot), { opacity:[0,1], y:[16,0] }, { at:t0 + (t1-t0) - 2.6, dur:.6 });
    tl.to($(".legend",  act.foot), { opacity:[0,1] },           { at:t0 + (t1-t0) - 2.2, dur:.5 });
  });

  tl.duration = DUR;
}

/** mức hỏng 0→1 của một node/link tại thời điểm t (tuyệt đối) */
function failOf(act, kind, id, t){
  const f = act.cfg.fail;
  if (!f || !(f[kind] || []).includes(id)) return 0;
  return clamp((t - (act.t0 + f.at)) / .55, 0, 1);
}

/* =====================================================================
   PREVIEW + API CHO PUPPETEER
   ===================================================================== */
function fit(){
  stage.style.setProperty("--fit", Math.min(innerWidth / 1080, innerHeight / 1920));
}

let playing = true, t0 = performance.now(), time = 0;

function frameLoop(now){
  if (playing){
    time = ((now - t0) / 1000) % DUR;
    tl.seek(time);
    $("#scrub").style.width = (time / DUR * 100) + "vw";
  }
  requestAnimationFrame(frameLoop);
}

function keys(e){
  const step = 1 / CONFIG.fps;
  if (e.code === "Space"){ e.preventDefault(); playing = !playing; t0 = performance.now() - time*1000; }
  if (e.code === "KeyG")  document.body.classList.toggle("guides");
  if (e.code === "KeyR"){ time = 0; t0 = performance.now(); tl.seek(0); }
  if (e.code === "ArrowRight"){ playing = false; time = clamp(time + step, 0, DUR); tl.seek(time); }
  if (e.code === "ArrowLeft"){  playing = false; time = clamp(time - step, 0, DUR); tl.seek(time); }
}

build();
choreograph();
fit();
balance();
tl.seek(0);
addEventListener("resize", fit);
addEventListener("keydown", keys);
requestAnimationFrame(frameLoop);

window.tl = {
  fps: CONFIG.fps,
  duration: DUR,
  seek(t){ playing = false; time = t; tl.seek(t); },
  freeze(){ playing = false; document.body.classList.add("capture"); document.body.classList.remove("guides"); },
  balance,
};

(document.fonts ? document.fonts.ready : Promise.resolve()).then(() => {
  balance();
  tl.seek(time);
  window.__READY__ = true;
});
