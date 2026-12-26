document.getElementById('year').textContent = new Date().getFullYear();
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

// Animated "satellite pixel" background in the hero
(() => {
  const c = document.getElementById('pixels'), x = c.getContext('2d');
  const colors = ['#2dd4bf', '#60a5fa', '#f59e0b', '#22c55e', '#1e3a8a'];
  let w, h, cells = [], S = 22;
  function resize() {
    w = c.width = c.offsetWidth; h = c.height = c.offsetHeight;
    cells = [];
    for (let i = 0; i < w / S; i++) for (let j = 0; j < h / S; j++)
      cells.push({ i, j, a: Math.random() * .5, t: Math.random() * .5, c: colors[(Math.random() * colors.length) | 0] });
  }
  let scan = 0;
  function draw() {
    x.clearRect(0, 0, w, h);
    for (const p of cells) {
      if (Math.random() < .004) { p.t = Math.random() * .6; p.c = colors[(Math.random() * colors.length) | 0]; }
      p.a += (p.t - p.a) * .03;
      const near = Math.abs(p.i * S - scan) < 40 ? .35 : 0;
      x.globalAlpha = Math.min(1, p.a * .5 + near);
      x.fillStyle = p.c;
      x.fillRect(p.i * S + 1, p.j * S + 1, S - 2, S - 2);
    }
    // satellite scan line
    x.globalAlpha = .6; x.fillStyle = '#2dd4bf'; x.fillRect(scan, 0, 2, h);
    scan = (scan + 1.5) % w;
    if (!reduce) requestAnimationFrame(draw);
  }
  addEventListener('resize', resize); resize(); draw();
})();

// Count-up stats
const io = new IntersectionObserver(es => es.forEach(e => {
  if (!e.isIntersecting) return;
  const el = e.target; io.unobserve(el);
  if (el.dataset.count) {
    const n = +el.dataset.count; let k = 0;
    const step = () => { el.textContent = ++k; if (k < n) setTimeout(step, 80); };
    reduce ? (el.textContent = n) : step();
  } else el.classList.add('in');
}), { threshold: .15 });
document.querySelectorAll('[data-count], .reveal').forEach(el => io.observe(el));

// Project filters
document.querySelectorAll('.chip').forEach(b => b.addEventListener('click', () => {
  document.querySelectorAll('.chip').forEach(c => c.classList.toggle('active', c === b));
  const f = b.dataset.f;
  document.querySelectorAll('.proj').forEach(p =>
    p.classList.toggle('hide', f !== 'all' && !p.dataset.tags.split(' ').includes(f)));
}));

// Close mobile menu on link click
document.querySelectorAll('.nav nav a').forEach(a => a.addEventListener('click', () => document.body.classList.remove('open')));

// Interactive map
(() => {
  const el = document.getElementById('leaflet');
  if (!window.L || !el) return;
  const map = L.map('leaflet', { scrollWheelZoom: false, worldCopyJump: true }).setView([30, 40], 2);
  // Satellite imagery basemap (Google-Earth-like), free via Esri
  const sat = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {
    attribution: 'Imagery &copy; Esri, Maxar, Earthstar Geographics', maxZoom: 19
  }).addTo(map);
  // Place & boundary labels on top, so countries and cities are named
  const labels = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}', {
    maxZoom: 19, opacity: .9
  }).addTo(map);
  // If the satellite server is unreachable/blocked, fall back to OpenStreetMap so a map always shows.
  let errs = 0, swapped = false;
  sat.on('tileerror', () => {
    if (swapped || ++errs < 3) return;
    swapped = true;
    map.removeLayer(sat); map.removeLayer(labels);
    L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
      attribution: '&copy; OpenStreetMap contributors', maxZoom: 19
    }).addTo(map);
  });
  // Leaflet mis-measures a container that wasn't visible/sized at init — re-measure it.
  const fix = () => map.invalidateSize();
  addEventListener('load', fix);
  setTimeout(fix, 400);
  if ('IntersectionObserver' in window) {
    const mo = new IntersectionObserver((es) => es.forEach(e => { if (e.isIntersecting) { fix(); mo.disconnect(); } }), { threshold: .01 });
    mo.observe(el);
  }
  const places = [
    [23.16, 92.94, 'Mizoram, India', 'Forest fire susceptibility &amp; burn severity mapping'],
    [24.80, 93.94, 'Imphal Valley, India', 'SAR + optical land cover &amp; air quality'],
    [31.71, 76.93, 'IIT Mandi, India', 'PhD research in geospatial data science'],
    [38.65, -27.22, 'Azores, Portugal', 'Seagrass mapping, vineyard monitoring, ocean internal waves'],
    [35.68, 139.69, 'Tokyo, Japan', 'Geospatial foundation models at IBM Research'],
    [49.0, 31.4, 'Ukraine', 'Land surface temperature &amp; air quality analysis']
  ];
  const icon = L.divIcon({ className: '', html: '<div style="width:14px;height:14px;border-radius:50%;background:#2dd4bf;box-shadow:0 0 0 6px rgba(45,212,191,.25)"></div>', iconSize: [14, 14] });
  places.forEach(([la, lo, t, d]) => L.marker([la, lo], { icon }).addTo(map).bindPopup(`<b>${t}</b><br>${d}`));
})();

// Visualizations gallery (data-driven from posts.json)
(() => {
  const grid = document.getElementById('viz-grid');
  const filterBar = document.getElementById('viz-filters');
  if (!grid) return;

  const LABELS = {
    all: 'All', ocean: 'Ocean & coast', air: 'Air quality', climate: 'Climate',
    flood: 'Floods', storm: 'Storms', fire: 'Fire', water: 'Water & drought',
    urban: 'Urban', radar: 'Radar / SAR', systems: 'Earth systems'
  };
  const label = k => LABELS[k] || (k.charAt(0).toUpperCase() + k.slice(1));
  const esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

  // Turn a one-paragraph LinkedIn caption into readable lines
  function fmtCaption(text) {
    let t = text.replace(/\s*•\s*/g, '\n• ');
    // break before emoji "section headers" (an emoji followed by a capitalised word)
    t = t.replace(/\s(?=[\u{1F300}-\u{1FAFF}\u2600-\u27BF\u{2B00}-\u{2BFF}]\s?[A-Z])/gu, '\n');
    const lines = t.split('\n').map(s => s.trim()).filter(Boolean);
    return lines.map(l => {
      const head = /^[\u{1F300}-\u{1FAFF}\u2600-\u27BF\u{2B00}-\u{2BFF}]/u.test(l) && l.length < 60 && !l.startsWith('•');
      return `<p class="cap-line${head ? ' cap-head' : ''}">${esc(l)}</p>`;
    }).join('');
  }

  const modal = document.getElementById('viz-modal');
  const mImg = document.getElementById('viz-modal-img');
  function openModal(p) {
    mImg.src = p.poster; mImg.alt = p.title;
    document.getElementById('viz-modal-cat').textContent = label(p.category);
    document.getElementById('viz-modal-title').textContent = p.title;
    document.getElementById('viz-modal-caption').innerHTML = fmtCaption(p.caption);
    document.getElementById('viz-modal-tags').innerHTML =
      (p.hashtags || []).map(h => `<span>${esc(h)}</span>`).join('');
    const acts = [];
    if (p.codeUrl) acts.push(`<a class="btn btn-ghost btn-small" href="${p.codeUrl}" target="_blank" rel="noopener">View code →</a>`);
    if (p.linkedinUrl) acts.push(`<a class="btn btn-small" href="${p.linkedinUrl}" target="_blank" rel="noopener">View on LinkedIn →</a>`);
    document.getElementById('viz-modal-actions').innerHTML = acts.join('');
    modal.hidden = false; document.body.style.overflow = 'hidden';
  }
  function closeModal() { modal.hidden = true; document.body.style.overflow = ''; }
  modal.querySelectorAll('[data-close]').forEach(el => el.addEventListener('click', closeModal));
  addEventListener('keydown', e => { if (e.key === 'Escape' && !modal.hidden) closeModal(); });

  fetch('posts.json').then(r => r.json()).then(posts => {
    const cats = ['all', ...Array.from(new Set(posts.map(p => p.category)))];
    filterBar.innerHTML = cats.map((c, i) =>
      `<button class="chip${i === 0 ? ' active' : ''}" data-vf="${c}">${label(c)}</button>`).join('');

    grid.innerHTML = posts.map((p, i) => `
      <article class="proj reveal" data-cat="${p.category}" data-i="${i}">
        <div class="viz-thumb" style="background-image:url('${p.poster}')"></div>
        <div class="pbody">
          <span class="tag">${label(p.category)}</span>
          <h3>${esc(p.title)}</h3>
        </div>
      </article>`).join('');

    grid.querySelectorAll('.proj').forEach(el => {
      io.observe(el);
      el.addEventListener('click', () => openModal(posts[+el.dataset.i]));
    });

    filterBar.querySelectorAll('.chip').forEach(b => b.addEventListener('click', () => {
      filterBar.querySelectorAll('.chip').forEach(c => c.classList.toggle('active', c === b));
      const f = b.dataset.vf;
      grid.querySelectorAll('.proj').forEach(p =>
        p.classList.toggle('hide', f !== 'all' && p.dataset.cat !== f));
    }));
  }).catch(e => { grid.innerHTML = '<p class="lead">Could not load visualizations.</p>'; console.error(e); });
})();

// Contact form → opens the visitor's email app
function sendMail(e) {
  e.preventDefault();
  const f = e.target;
  const body = `Name: ${f.name.value}\nOrganisation: ${f.org.value}\nTopic: ${f.topic.value}\n\n${f.msg.value}`;
  location.href = `mailto:geopixxel@gmail.com?subject=${encodeURIComponent('Enquiry: ' + f.topic.value)}&body=${encodeURIComponent(body)}`;
  return false;
}
