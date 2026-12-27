"""Animated VGG16 architecture explorer (HTML/CSS/JS for Streamlit).

Rendered through st.components.v1.html so the animations and click-to-expand
layer details actually run in the served app. Feature-map thumbnails are
real activations from the deployed fine-tuned VGG16 for the current image
(computed in app.py); when unavailable, the component labels them as
illustrative.
"""

import json

BLOCKS = [
    {
        "id": "input", "tag": "input", "title": "Input", "shape": "160 × 160 × 3",
        "detail": "The dermoscopic image is resized to 160 × 160 and preprocessed "
                  "the VGG16 way: RGB channels are reversed to BGR and the ImageNet "
                  "channel means are subtracted, matching the data the pretrained "
                  "weights expect.",
    },
    {
        "id": "block1", "tag": "frozen", "title": "Block 1", "shape": "80 × 80 × 64",
        "detail": "Two 3 × 3 convolutions with 64 filters learn edges, colour "
                  "contrasts and fine texture. Max pooling halves the spatial size. "
                  "These ImageNet features stay frozen during fine-tuning.",
    },
    {
        "id": "block2", "tag": "frozen", "title": "Block 2", "shape": "40 × 40 × 128",
        "detail": "Two 3 × 3 convolutions with 128 filters combine edges into "
                  "corners, blobs and pigment-network fragments, then pooling "
                  "halves the size again. Frozen during fine-tuning.",
    },
    {
        "id": "block3", "tag": "frozen", "title": "Block 3", "shape": "20 × 20 × 256",
        "detail": "Three 3 × 3 convolutions with 256 filters detect larger "
                  "structures: streaks, dots, globules and border patterns. "
                  "Frozen during fine-tuning.",
    },
    {
        "id": "block4", "tag": "frozen", "title": "Block 4", "shape": "10 × 10 × 512",
        "detail": "Three 3 × 3 convolutions with 512 filters build high-level "
                  "lesion-part representations. This is the last block whose "
                  "ImageNet weights stay frozen during fine-tuning.",
    },
    {
        "id": "block5", "tag": "fine-tuned", "title": "Block 5 ★", "shape": "5 × 5 × 512",
        "detail": "The fine-tuned block. Its three 512-filter convolutions were "
                  "unfrozen and trained on HAM10000 at a low learning rate "
                  "(2 × 10⁻⁵, cosine decay), adapting ImageNet features to skin "
                  "lesion patterns without destroying them.",
    },
    {
        "id": "gap", "tag": "head", "title": "Global Pool", "shape": "512",
        "detail": "Global average pooling averages each of the 512 feature maps "
                  "into one number, giving a compact 512-value summary of the "
                  "whole lesion and far fewer parameters than a flattened layer.",
    },
    {
        "id": "dense", "tag": "head", "title": "Dense Head", "shape": "256 → 7",
        "detail": "A new classification head trained on HAM10000: a 256-unit "
                  "ReLU layer, dropout for regularization, and a 7-unit softmax "
                  "output — one score for each HAM10000 lesion type.",
    },
]


def architecture_html(feature_maps: dict, maps_are_real: bool) -> str:
    """Self-contained animated explorer; feature_maps maps block id -> [data URIs]."""
    payload = json.dumps({"blocks": BLOCKS, "maps": feature_maps, "real": maps_are_real})
    return """
<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: "Geist","Inter",-apple-system,"Segoe UI",Roboto,Arial,sans-serif;
         background:#FFFFFF; color:#18181B; padding: 4px 2px; }
  .flow { display:grid; grid-template-columns:repeat(8,minmax(0,1fr)); gap:14px; }
  .node { min-width:0; border:1px solid #E4E4E7; border-radius:14px;
          background:#FFFFFF; padding:12px 6px 10px; text-align:center; cursor:pointer;
          transition:border-color .25s ease, background .25s ease, transform .25s ease;
          position:relative; font:inherit; color:inherit; }
  .node:not(:last-child)::after { content:"\2192"; position:absolute; right:-15px; top:50%;
          transform:translateY(-50%); color:#A1A1AA; font-size:14px; pointer-events:none; }
  .node:hover { border-color:#18181B; transform:translateY(-2px); }
  .node.active { border-color:#18181B; background:#F4F4F5; }
  .node.pulse { border-color:#16A34A; box-shadow:0 0 0 3px rgba(22,163,74,.16); }
  .node.fine { border-color:#16A34A; background:rgba(22,163,74,.05); }
  .node .t { font-weight:700; font-size:14px; letter-spacing:-.01em; white-space:nowrap; }
  .node .s { color:#71717A; font-size:11.5px; margin-top:4px; font-variant-numeric:tabular-nums; white-space:nowrap; }
  .node .tag { display:inline-block; margin-top:7px; font-size:10px; font-weight:650;
          letter-spacing:.08em; text-transform:uppercase; color:#71717A;
          border:1px solid #E4E4E7; border-radius:999px; padding:2px 7px; background:#FFFFFF; }
  .node.fine .tag { color:#16A34A; border-color:rgba(22,163,74,.45); }
  .node .bar { height:5px; border-radius:99px; background:#F4F4F5; margin:9px 4px 0; overflow:hidden; }
  .node .bar i { display:block; height:100%; width:0; background:#18181B; border-radius:99px;
                 transition:width .5s ease; }
  .node.pulse .bar i, .node.active .bar i { width:100%; }
  .panel { margin-top:14px; border:1px solid #E4E4E7; border-radius:16px; padding:18px;
           display:grid; grid-template-columns:1.25fr 1fr; gap:22px; }
  .panel h3 { font-size:19px; letter-spacing:-.02em; }
  .panel .shape { color:#71717A; font-size:13px; margin:4px 0 9px; font-variant-numeric:tabular-nums; }
  .panel p { color:#52525B; line-height:1.6; font-size:14.5px; }
  .maps-title { font-size:12px; font-weight:600; letter-spacing:.12em; text-transform:uppercase;
                color:#71717A; margin-bottom:9px; }
  .maps { display:grid; grid-template-columns:repeat(4,1fr); gap:9px; }
  .maps figure { text-align:center; }
  .maps img { width:100%; aspect-ratio:1; object-fit:cover; border:1px solid #E4E4E7;
              border-radius:10px; image-rendering:pixelated; background:#F4F4F5;
              animation:mapin .55s ease both; }
  .maps figcaption { color:#71717A; font-size:11px; margin-top:4px; }
  @keyframes mapin { from{opacity:0; transform:scale(.92)} to{opacity:1; transform:scale(1)} }
  .kernel-wrap { margin-top:14px; display:flex; gap:14px; align-items:center; }
  .kernel-grid { display:grid; grid-template-columns:repeat(8,13px); gap:2px; flex:0 0 auto; }
  .kernel-grid i { width:13px; height:13px; border-radius:3px; background:#F4F4F5;
                   border:1px solid #E4E4E7; transition:background .18s ease, border-color .18s ease; }
  .kernel-grid i.on { background:#18181B; border-color:#18181B; }
  .kernel-grid i.hot { background:#16A34A; border-color:#16A34A; }
  .kernel-note { color:#52525B; font-size:13px; line-height:1.55; }
  .kernel-note strong { color:#18181B; }
  .hint { color:#71717A; font-size:12.5px; margin-top:10px; line-height:1.5; }
  @media (max-width:760px){
    .flow{grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px;}
    .node:not(:last-child)::after{display:none;}
    .node .t{font-size:12.5px;} .node .s{font-size:10.5px;}
    .panel{grid-template-columns:1fr; padding:14px; gap:14px;}
    .kernel-wrap{display:none;}
  }
  @media (prefers-reduced-motion: reduce){
    *{animation-duration:.01ms !important; transition-duration:.01ms !important;}
  }
</style></head>
<body>
<div class="flow" id="flow"></div>
<div class="panel">
  <div>
    <h3 id="p-title"></h3>
    <div class="shape" id="p-shape"></div>
    <p id="p-detail"></p>
    <div class="kernel-wrap">
      <div class="kernel-grid" id="kernel"></div>
      <p class="kernel-note"><strong>Sliding 3 × 3 kernel.</strong> Each convolution
      slides a small learned filter across the image; every position produces one
      value in the feature map. Stacking 3 × 3 kernels is how VGG16 builds a large
      receptive field with few parameters.</p>
    </div>
  </div>
  <div>
    <div class="maps-title" id="maps-title">Feature maps</div>
    <div class="maps" id="maps"></div>
    <p class="hint">Click any block above to expand how it works. The green pulse
    traces forward propagation from input to output. Feature maps are
    activations, not proof of the decision.</p>
  </div>
</div>
<script>
const DATA = __PAYLOAD__;
const flow = document.getElementById('flow');
const nodes = [];
DATA.blocks.forEach((block, i) => {
  const node = document.createElement('button');
  node.className = 'node' + (block.tag === 'fine-tuned' ? ' fine' : '');
  node.type = 'button';
  node.setAttribute('aria-label', block.title + ' ' + block.shape + ' ' + block.tag);
  node.innerHTML = '<div class="t">' + block.title + '</div><div class="s">' +
    block.shape + '</div><span class="tag">' + block.tag + '</span>' +
    '<div class="bar"><i></i></div>';
  node.addEventListener('click', () => select(i, true));
  flow.appendChild(node);
  nodes.push(node);
});
function select(i, user) {
  const block = DATA.blocks[i];
  nodes.forEach((n, j) => n.classList.toggle('active', j === i));
  document.getElementById('p-title').textContent = block.title;
  document.getElementById('p-shape').textContent = 'Output shape · ' + block.shape;
  document.getElementById('p-detail').textContent = block.detail;
  const maps = (DATA.maps && DATA.maps[block.id]) || [];
  document.getElementById('maps-title').textContent = DATA.real
    ? 'Real feature maps · current image'
    : 'Illustrative feature maps';
  const wrap = document.getElementById('maps');
  wrap.innerHTML = '';
  if (maps.length) {
    maps.forEach((src, k) => {
      const fig = document.createElement('figure');
      const img = document.createElement('img');
      img.src = src; img.alt = block.title + ' feature map ' + (k + 1);
      img.style.animationDelay = (k * 90) + 'ms';
      const cap = document.createElement('figcaption');
      cap.textContent = 'channel ' + (k + 1);
      fig.appendChild(img); fig.appendChild(cap); wrap.appendChild(fig);
    });
  } else {
    wrap.innerHTML = '<p style="color:#71717A;font-size:14px;line-height:1.6">' +
      'Feature maps appear for the convolutional blocks (1–5) once an image is classified.</p>';
  }
  if (user) restartPulse();
  if (typeof fitFrame === 'function') setTimeout(fitFrame, 30);
}
let pulseTimer = null, pulseIndex = 0;
function restartPulse() {
  if (pulseTimer) clearInterval(pulseTimer);
  pulseIndex = 0;
  pulseTimer = setInterval(() => {
    nodes.forEach((n, j) => n.classList.toggle('pulse', j === pulseIndex));
    pulseIndex = (pulseIndex + 1) % nodes.length;
  }, 650);
}
// Sliding convolution kernel animation.
const kernel = document.getElementById('kernel');
const cells = [];
for (let i = 0; i < 64; i++) {
  const cell = document.createElement('i');
  kernel.appendChild(cell); cells.push(cell);
}
let kx = 0, ky = 0;
setInterval(() => {
  cells.forEach(c => { c.className = ''; });
  for (let dy = 0; dy < 3; dy++) for (let dx = 0; dx < 3; dx++) {
    const idx = (ky + dy) * 8 + (kx + dx);
    cells[idx].className = (dx === 1 && dy === 1) ? 'hot' : 'on';
  }
  kx += 1;
  if (kx > 5) { kx = 0; ky = (ky + 1) % 6; }
}, 260);
select(5, false);
restartPulse();
// Fit the Streamlit iframe to the content so no blank space is left below.
function fitFrame() {
  try {
    if (window.frameElement) {
      const panel = document.querySelector('.panel');
      const bottom = panel.getBoundingClientRect().bottom + window.scrollY;
      window.frameElement.style.height = Math.ceil(bottom + 10) + 'px';
    }
  } catch (e) { /* fixed height fallback */ }
}
window.addEventListener('load', fitFrame);
window.addEventListener('resize', fitFrame);
setTimeout(fitFrame, 60);
setTimeout(fitFrame, 400);
</script>
</body></html>
""".replace("__PAYLOAD__", payload)
