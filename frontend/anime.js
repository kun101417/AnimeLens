/* ==========================================================================
 * AnimeLens · 新海诚 × 京都动画 电影手账风脚本（anime.js）
 * 功能：
 * 1) 沉浸式动漫风景背景层 + 三场景切换（晴空 / 黄昏 / 夜空，参考 Yuimi-chaya 多主题）
 * 2) Hero 右下角电影帧注记与实时时间
 * 3) 极克制的窗边日光浮尘 / 夏夜流萤微粒（仅 14 颗极慢速柔光，绝不花哨，可一键关闭）
 * ========================================================================== */

const SCENE_KEY = 'animelens_sk_scene';   // 'day' | 'dusk' | 'night'
const MOTES_KEY = 'animelens_sk_motes';   // '1' | '0'
const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;

function readPref(k, d) { try { return localStorage.getItem(k) ?? d; } catch { return d; } }
function writePref(k, v) { try { localStorage.setItem(k, v); } catch {} }

function setScene(scene) {
  document.documentElement.dataset.skScene = scene;
  writePref(SCENE_KEY, scene);
  document.querySelectorAll('.sk-scene-switch button').forEach(btn => {
    btn.classList.toggle('active', btn.dataset.scene === scene);
    btn.setAttribute('aria-pressed', String(btn.dataset.scene === scene));
  });
  const quoteEl = document.getElementById('sk-film-quote');
  if (quoteEl) {
    const quotes = {
      day: '晴空与微风之下',
      dusk: '逢魔时刻的光影',
      night: '流萤与暖灯深空',
    };
    quoteEl.textContent = quotes[scene] || quotes.day;
  }
}

// 首屏立即应用已保存场景
setScene(readPref(SCENE_KEY, 'day'));

function mountShinkaiTheme() {
  // 1) 全屏风景背景层
  if (!document.getElementById('sk-bg')) {
    const bg = document.createElement('div');
    bg.id = 'sk-bg';
    bg.setAttribute('aria-hidden', 'true');
    document.body.prepend(bg);
  }

  // 2) 顶栏三场景切换胶囊 + 光尘开关
  const actions = document.querySelector('.top-actions');
  if (actions && !document.getElementById('sk-scene-switch')) {
    const sw = document.createElement('div');
    sw.id = 'sk-scene-switch';
    sw.className = 'sk-scene-switch';
    sw.setAttribute('role', 'group');
    sw.setAttribute('aria-label', '画面时段切换');
    sw.innerHTML = `
      <button type="button" data-scene="day">晴空</button>
      <button type="button" data-scene="dusk">黄昏</button>
      <button type="button" data-scene="night">夜空</button>
    `;
    sw.addEventListener('click', e => {
      const btn = e.target.closest('button[data-scene]');
      if (btn) setScene(btn.dataset.scene);
    });

    const moteBtn = document.createElement('button');
    moteBtn.id = 'sk-mote-btn';
    moteBtn.type = 'button';
    moteBtn.className = 'sk-mote-btn';
    moteBtn.title = '开关窗边光尘 / 夜空流萤';
    moteBtn.textContent = '光尘';

    actions.prepend(moteBtn);
    actions.prepend(sw);
    setScene(document.documentElement.dataset.skScene || 'day');

    const ctrl = mountLightMotes();
    const syncMoteBtn = () => {
      const on = ctrl.isEnabled();
      moteBtn.classList.toggle('on', on);
      moteBtn.setAttribute('aria-pressed', String(on));
    };
    syncMoteBtn();
    moteBtn.addEventListener('click', () => {
      ctrl.toggle();
      syncMoteBtn();
    });
  }

  // 4) 作品搜索自动补全（角色图鉴「按作品筛选」「主搜索框」及作品页搜索框）
  mountWorkAutocomplete();

  // 5) 在线看番快捷跳转（哔哩哔哩等正版入口 + 用户自定义番剧站点）
  mountWatchLinks();

  // 6) 外观特征多选筛选（同时勾选多种特征并交集筛选）
  mountMultiAttrFilter();
}

function escapeHtml(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function highlightMatch(text, query) {
  if (!query) return escapeHtml(text);
  const idx = text.toLowerCase().indexOf(query.toLowerCase());
  if (idx < 0) return escapeHtml(text);
  return escapeHtml(text.slice(0, idx)) + '<mark>' + escapeHtml(text.slice(idx, idx + query.length)) + '</mark>' + escapeHtml(text.slice(idx + query.length));
}

function mountWorkAutocomplete() {
  let worksCache = null;
  let loadingPromise = null;

  async function ensureWorks() {
    if (worksCache) return worksCache;
    if (!loadingPromise) {
      loadingPromise = fetch('/api/works')
        .then(r => (r.ok ? r.json() : []))
        .then(data => {
          const list = Array.isArray(data) ? data : (Array.isArray(data?.items) ? data.items : []);
          worksCache = list.filter(w => w && w.title);
          return worksCache;
        })
        .catch(() => []);
    }
    return loadingPromise;
  }

  // 创建共享浮层菜单，挂在 body 下避免被 overflow 裁剪
  const menu = document.createElement('div');
  menu.className = 'sk-ac-menu';
  menu.setAttribute('role', 'listbox');
  menu.hidden = true;
  document.body.appendChild(menu);

  let activeInput = null;
  let items = [];
  let activeIndex = -1;

  function closeMenu() {
    menu.hidden = true;
    activeInput = null;
    items = [];
    activeIndex = -1;
  }

  function positionMenu(input) {
    const r = input.getBoundingClientRect();
    const width = Math.max(r.width, 280);
    const left = Math.min(r.left, Math.max(8, window.innerWidth - width - 12));
    menu.style.left = `${left}px`;
    menu.style.top = `${r.bottom + 6}px`;
    menu.style.width = `${Math.min(width, 420)}px`;
  }

  function selectWork(work) {
    if (!activeInput || !work) return;
    const target = activeInput;
    target.value = work.title;
    closeMenu();
    target.dispatchEvent(new Event('input', { bubbles: true }));
    target.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function setActive(idx) {
    activeIndex = idx;
    menu.querySelectorAll('.sk-ac-item').forEach((el, i) => {
      const on = i === idx;
      el.classList.toggle('active', on);
      if (on) el.scrollIntoView({ block: 'nearest' });
    });
  }

  async function refresh(input, showDefaultWhenEmpty) {
    const q = input.value.trim();
    if (!q && !showDefaultWhenEmpty) {
      closeMenu();
      return;
    }
    const list = await ensureWorks();
    if (!list.length) return;

    const ql = q.toLowerCase();
    let matched;
    if (!ql) {
      matched = [...list]
        .sort((a, b) => (b.character_count || 0) - (a.character_count || 0))
        .slice(0, 8);
    } else {
      const scored = [];
      for (const w of list) {
        const t = (w.title || '').toLowerCase();
        const jp = (w.name_jp || '').toLowerCase();
        const ti = t.indexOf(ql);
        const ji = jp.indexOf(ql);
        if (ti === -1 && ji === -1) continue;
        // 前缀命中优先，其次标题命中，再次原名命中，同档按角色数排序
        const rank = ti === 0 ? 0 : ti > 0 ? 1 : ji === 0 ? 2 : 3;
        scored.push({ w, rank });
      }
      scored.sort((a, b) => a.rank - b.rank || (b.w.character_count || 0) - (a.w.character_count || 0));
      matched = scored.slice(0, 10).map(x => x.w);
    }

    if (!matched.length) {
      closeMenu();
      return;
    }

    activeInput = input;
    items = matched;
    activeIndex = -1;
    positionMenu(input);

    const headText = ql ? `匹配到相关作品（${matched.length}）` : '热门收录作品';
    menu.innerHTML = `<div class="sk-ac-head">${headText}</div>` + matched.map((w, i) => `
      <button type="button" class="sk-ac-item" role="option" data-idx="${i}">
        <span class="sk-ac-main">
          <span class="sk-ac-title">${highlightMatch(w.title, q)}</span>
          ${w.name_jp && w.name_jp !== w.title ? `<span class="sk-ac-jp">${highlightMatch(w.name_jp, q)}</span>` : ''}
        </span>
        <span class="sk-ac-meta">
          ${w.year ? `<span>${escapeHtml(w.year)}</span>` : ''}
          ${w.character_count ? `<span class="sk-ac-count">${w.character_count} 角色</span>` : ''}
        </span>
      </button>
    `).join('');
    menu.hidden = false;
  }

  menu.addEventListener('mousedown', e => {
    const btn = e.target.closest('.sk-ac-item');
    if (!btn) return;
    e.preventDefault();
    const w = items[Number(btn.dataset.idx)];
    selectWork(w);
  });

  function bindInput(id, showDefaultWhenEmpty) {
    const el = document.getElementById(id);
    if (!el) return;
    // 移除原生 datalist 避免双层弹窗打架
    if (el.hasAttribute('list')) el.removeAttribute('list');
    el.setAttribute('autocomplete', 'off');

    el.addEventListener('focus', () => refresh(el, showDefaultWhenEmpty));
    el.addEventListener('input', () => refresh(el, showDefaultWhenEmpty));
    el.addEventListener('keydown', e => {
      if (menu.hidden || activeInput !== el) return;
      if (e.key === 'ArrowDown') {
        e.preventDefault();
        setActive((activeIndex + 1) % items.length);
      } else if (e.key === 'ArrowUp') {
        e.preventDefault();
        setActive((activeIndex - 1 + items.length) % items.length);
      } else if (e.key === 'Enter' && activeIndex >= 0) {
        e.preventDefault();
        selectWork(items[activeIndex]);
      } else if (e.key === 'Escape') {
        closeMenu();
      }
    });
    el.addEventListener('blur', () => {
      setTimeout(() => { if (activeInput === el) closeMenu(); }, 150);
    });
  }

  bindInput('work-filter', true);
  bindInput('search', false);
  bindInput('work-query', false);

  window.addEventListener('resize', () => { if (!menu.hidden && activeInput) positionMenu(activeInput); });
  window.addEventListener('scroll', () => { if (!menu.hidden && activeInput) positionMenu(activeInput); }, true);
  document.addEventListener('mousedown', e => {
    if (!menu.hidden && !menu.contains(e.target) && e.target !== activeInput) closeMenu();
  });
}

// ───────── 在线看番快捷跳转 + 自定义番剧站管理 ─────────
const WATCH_SITES_KEY = 'animelens_custom_watch_sites';
const DEFAULT_WATCH_SITES = [
  { name: '哔哩哔哩番剧', url: 'https://search.bilibili.com/bangumi?keyword={q}', builtin: true },
  { name: '腾讯视频动漫', url: 'https://v.qq.com/x/search/?q={q}', builtin: true },
  { name: '爱奇艺动漫', url: 'https://so.iqiyi.com/so/q_{q}', builtin: true },
  { name: '巴哈姆特动画疯', url: 'https://ani.gamer.com.tw/search.php?keyword={q}', builtin: true },
];

function getCustomWatchSites() {
  try {
    const raw = JSON.parse(localStorage.getItem(WATCH_SITES_KEY) || '[]');
    if (!Array.isArray(raw)) return [];
    return raw.filter(s => s && typeof s.name === 'string' && typeof s.url === 'string' && /^https?:\/\//i.test(s.url));
  } catch { return []; }
}

function saveCustomWatchSites(list) {
  try { localStorage.setItem(WATCH_SITES_KEY, JSON.stringify(list)); } catch {}
}

function getAllWatchSites() {
  return [...DEFAULT_WATCH_SITES, ...getCustomWatchSites().map(s => ({ ...s, builtin: false }))];
}

function buildWatchUrl(tpl, title) {
  const encoded = encodeURIComponent(title || '');
  return tpl.includes('{q}') ? tpl.replace(/\{q\}/g, encoded) : tpl;
}

function mountWatchLinks() {
  // 1) 自定义站点管理弹窗
  const dlg = document.createElement('dialog');
  dlg.id = 'sk-sites-dialog';
  dlg.setAttribute('aria-label', '自定义看番站点');
  dlg.innerHTML = `
    <button type="button" class="close" id="sk-sites-close" aria-label="关闭">×</button>
    <h3>在线看番站点管理</h3>
    <p class="sk-sites-desc">点击角色或作品时，可直接带入作品名跳转到以下站点搜索观看。支持添加你常用的自定义站点（URL 中用 <code>{q}</code> 代表作品名，如 <code>https://example.com/search?wd={q}</code>）。</p>
    <div id="sk-sites-list"></div>
    <form class="sk-site-form" id="sk-site-form">
      <div class="sk-site-form-row">
        <input id="sk-site-name" placeholder="站点名称" maxlength="30" required>
        <input id="sk-site-url" placeholder="搜索链接模板，含 {q} 占位符" maxlength="300" required>
      </div>
      <button type="submit" class="primary">添加自定义站点</button>
    </form>
  `;
  document.body.appendChild(dlg);

  function renderSitesModal() {
    const listEl = dlg.querySelector('#sk-sites-list');
    const custom = getCustomWatchSites();
    listEl.innerHTML = [
      ...DEFAULT_WATCH_SITES.map(s => `
        <div class="sk-site-row">
          <div><b>${escapeHtml(s.name)}</b><small>${escapeHtml(s.url)}</small></div>
          <span class="badge blue">内置</span>
        </div>
      `),
      ...custom.map((s, i) => `
        <div class="sk-site-row">
          <div><b>${escapeHtml(s.name)}</b><small>${escapeHtml(s.url)}</small></div>
          <button type="button" class="text-button" data-del-site="${i}">删除</button>
        </div>
      `),
    ].join('');
  }

  function openSitesModal() {
    renderSitesModal();
    if (!dlg.open) dlg.showModal();
  }

  dlg.querySelector('#sk-sites-close').addEventListener('click', () => dlg.close());
  dlg.addEventListener('click', e => {
    const del = e.target.closest('[data-del-site]');
    if (del) {
      const list = getCustomWatchSites();
      list.splice(Number(del.dataset.delSite), 1);
      saveCustomWatchSites(list);
      renderSitesModal();
      decorateDetailDialog();
      decorateWorkRows();
      return;
    }
    if (e.target === dlg) dlg.close();
  });
  dlg.querySelector('#sk-site-form').addEventListener('submit', e => {
    e.preventDefault();
    const name = dlg.querySelector('#sk-site-name').value.trim();
    const url = dlg.querySelector('#sk-site-url').value.trim();
    if (!name || !/^https?:\/\//i.test(url)) return;
    const list = getCustomWatchSites();
    list.push({ name, url });
    saveCustomWatchSites(list);
    dlg.querySelector('#sk-site-name').value = '';
    dlg.querySelector('#sk-site-url').value = '';
    renderSitesModal();
    decorateDetailDialog();
    decorateWorkRows();
  });

  // 2) 首页底部资料栏增加哔哩哔哩入口与自定义管理按钮
  const strip = document.querySelector('.source-strip');
  if (strip && !strip.querySelector('[data-sk-watch-manage]')) {
    const bili = document.createElement('a');
    bili.href = 'https://www.bilibili.com/anime/';
    bili.target = '_blank';
    bili.rel = 'noopener noreferrer';
    bili.textContent = '哔哩哔哩番剧';
    const manageBtn = document.createElement('button');
    manageBtn.type = 'button';
    manageBtn.className = 'text-button';
    manageBtn.dataset.skWatchManage = '1';
    manageBtn.textContent = '自定义看番站点';
    manageBtn.addEventListener('click', openSitesModal);
    const small = strip.querySelector('small');
    strip.insertBefore(bili, small || null);
    strip.insertBefore(manageBtn, small || null);
  }

  // 3) 角色详情弹窗自动注入「在线看番」跳转区
  function decorateDetailDialog() {
    const body = document.querySelector('#detail-content .detail-body');
    if (!body) return;
    body.querySelector('.sk-watch-block')?.remove();
    const firstWork = body.querySelector('.detail-works a span')?.textContent?.trim();
    const charName = document.querySelector('#detail-content .detail-hero h2')?.textContent?.trim();
    const keyword = firstWork || charName;
    if (!keyword) return;

    const sites = getAllWatchSites();
    const block = document.createElement('div');
    block.className = 'sk-watch-block';
    block.innerHTML = `
      <div class="sk-watch-head">
        <h3>在线观看关联动画（${escapeHtml(keyword)}）</h3>
        <button type="button" class="text-button" data-open-sites="1">+ 自定义看番站点</button>
      </div>
      <div class="sk-watch-links">
        ${sites.map(s => `<a href="${escapeHtml(buildWatchUrl(s.url, keyword))}" target="_blank" rel="noopener noreferrer" class="${s.builtin ? '' : 'is-custom'}">${escapeHtml(s.name)} ↗</a>`).join('')}
      </div>
    `;
    block.querySelector('[data-open-sites]').addEventListener('click', openSitesModal);
    const worksBox = body.querySelector('.detail-works');
    if (worksBox) worksBox.after(block);
    else body.prepend(block);
  }

  const detailContent = document.getElementById('detail-content');
  if (detailContent) {
    new MutationObserver(() => decorateDetailDialog()).observe(detailContent, { childList: true });
  }

  // 4) 作品范围表格每行增加「B站看番 ↗」及自定义站点直达
  function decorateWorkRows() {
    const tbody = document.getElementById('work-rows');
    if (!tbody) return;
    const sites = getAllWatchSites();
    tbody.querySelectorAll('tr').forEach(tr => {
      const opBtn = tr.querySelector('button[data-work-characters]');
      if (!opBtn) return;
      const td = opBtn.closest('td');
      if (!td) return;
      const title = opBtn.dataset.workCharacters;
      td.querySelectorAll('.sk-watch-mini').forEach(el => el.remove());
      const primarySites = [sites[0], ...sites.filter(s => !s.builtin).slice(0, 2)];
      for (const s of primarySites) {
        const a = document.createElement('a');
        a.className = 'sk-watch-mini';
        a.href = buildWatchUrl(s.url, title);
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = (s.name === '哔哩哔哩番剧' ? 'B站看番' : s.name) + ' ↗';
        td.appendChild(a);
      }
    });
  }

  const workRows = document.getElementById('work-rows');
  if (workRows) {
    new MutationObserver(() => decorateWorkRows()).observe(workRows, { childList: true });
    decorateWorkRows();
  }
}

// ───────── 外观特征多选下拉面板 ─────────
function mountMultiAttrFilter() {
  const select = document.getElementById('attr-filter');
  if (!select || document.getElementById('sk-attr-btn')) return;

  select.classList.add('sk-attr-native-hidden');

  const btn = document.createElement('button');
  btn.id = 'sk-attr-btn';
  btn.type = 'button';
  btn.className = 'sk-attr-btn';
  btn.setAttribute('aria-haspopup', 'true');
  btn.setAttribute('aria-expanded', 'false');
  btn.innerHTML = `<span class="sk-attr-btn-label">所有外观特征</span><span class="sk-attr-caret">▾</span>`;
  select.after(btn);

  const panel = document.createElement('div');
  panel.id = 'sk-attr-panel';
  panel.className = 'sk-attr-panel';
  panel.hidden = true;
  document.body.appendChild(panel);

  const GROUPS = [
    { name: '人物类型', match: t => /(?:萝莉|御姐|少女|少年|大叔|老年)/.test(t) },
    { name: '发色', match: t => /(?:黑发|白发|银发|金发|棕发|蓝发|粉发|红发|紫发|绿发)/.test(t) },
    { name: '发型', match: t => /(?:长发|短发|双马尾|单马尾|辫子|呆毛)/.test(t) },
    { name: '瞳色', match: t => /(?:瞳)/.test(t) },
    { name: '服饰与特征', match: () => true },
  ];

  function getSelected() {
    return (select.value || '').split(/[,，]+/).map(s => s.trim()).filter(Boolean);
  }

  function getAvailableAttrs() {
    const out = [];
    for (const opt of select.options) {
      const v = (opt.value || '').trim();
      if (!v || v.includes(',')) continue;
      if (!out.includes(v)) out.push(v);
    }
    return out;
  }

  function applySelected(list) {
    const joined = list.join(',');
    let opt = Array.from(select.options).find(o => o.value === joined);
    if (!opt && joined) {
      opt = document.createElement('option');
      opt.value = joined;
      opt.textContent = joined;
      opt.dataset.skMulti = '1';
      select.appendChild(opt);
    }
    select.value = joined;
    syncButton();
    renderPanel();
    select.dispatchEvent(new Event('change', { bubbles: true }));
  }

  function syncButton() {
    const sel = getSelected();
    const label = btn.querySelector('.sk-attr-btn-label');
    if (!sel.length) {
      label.textContent = '所有外观特征';
      btn.classList.remove('has-val');
    } else if (sel.length <= 2) {
      label.textContent = sel.join(' + ');
      btn.classList.add('has-val');
    } else {
      label.textContent = `已选 ${sel.length} 项：${sel.slice(0, 2).join('、')}…`;
      btn.classList.add('has-val');
    }
  }

  function renderPanel() {
    const attrs = getAvailableAttrs();
    const sel = new Set(getSelected());
    const buckets = GROUPS.map(g => ({ name: g.name, items: [] }));
    for (const a of attrs) {
      const idx = GROUPS.findIndex(g => g.match(a));
      buckets[idx >= 0 ? idx : buckets.length - 1].items.push(a);
    }
    panel.innerHTML = `
      <div class="sk-attr-panel-head">
        <span>外观特征多选（同时满足${sel.size ? ` · 已选 ${sel.size} 项` : ''}）</span>
        <button type="button" class="text-button" data-sk-attr-clear="1">清空</button>
      </div>
      ${buckets.filter(b => b.items.length).map(b => `
        <div class="sk-attr-group">
          <div class="sk-attr-group-title">${escapeHtml(b.name)}</div>
          <div class="sk-attr-chips">
            ${b.items.map(a => `<button type="button" class="sk-attr-chip${sel.has(a) ? ' active' : ''}" data-sk-attr="${escapeHtml(a)}">${escapeHtml(a)}</button>`).join('')}
          </div>
        </div>
      `).join('')}
    `;
  }

  function positionPanel() {
    const r = btn.getBoundingClientRect();
    const w = Math.min(400, window.innerWidth - 24);
    const left = Math.min(r.left, Math.max(12, window.innerWidth - w - 12));
    panel.style.left = `${left}px`;
    panel.style.top = `${r.bottom + 6}px`;
  }

  function openPanel() {
    renderPanel();
    positionPanel();
    panel.hidden = false;
    btn.classList.add('open');
    btn.setAttribute('aria-expanded', 'true');
  }

  function closePanel() {
    panel.hidden = true;
    btn.classList.remove('open');
    btn.setAttribute('aria-expanded', 'false');
  }

  btn.addEventListener('click', () => (panel.hidden ? openPanel() : closePanel()));

  panel.addEventListener('click', e => {
    if (e.target.closest('[data-sk-attr-clear]')) {
      applySelected([]);
      return;
    }
    const chip = e.target.closest('[data-sk-attr]');
    if (!chip) return;
    const val = chip.dataset.skAttr;
    const cur = getSelected();
    const next = cur.includes(val) ? cur.filter(x => x !== val) : [...cur, val];
    applySelected(next);
  });

  // 同步 app.js 异步填充选项或清空筛选时的状态
  new MutationObserver(() => {
    syncButton();
    if (!panel.hidden) renderPanel();
  }).observe(select, { childList: true });

  const activeFilters = document.getElementById('active-filters');
  if (activeFilters) {
    new MutationObserver(() => syncButton()).observe(activeFilters, { childList: true, attributes: true });
  }
  document.getElementById('reset-filters')?.addEventListener('click', () => setTimeout(syncButton, 0));

  document.addEventListener('mousedown', e => {
    if (!panel.hidden && !panel.contains(e.target) && !btn.contains(e.target)) closePanel();
  });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !panel.hidden) closePanel();
  });
  window.addEventListener('resize', () => { if (!panel.hidden) positionPanel(); });
  window.addEventListener('scroll', () => { if (!panel.hidden) positionPanel(); }, true);
}

// 极克制的窗边阳光浮尘 / 夏夜流萤（仅 14 颗柔光圆点，绝无炫彩）
function mountLightMotes() {
  let enabled = !reducedMotion && readPref(MOTES_KEY, '1') !== '0';
  const canvas = document.createElement('canvas');
  canvas.id = 'sk-motes';
  canvas.setAttribute('aria-hidden', 'true');
  document.body.appendChild(canvas);
  const ctx = canvas.getContext('2d');

  let w = 0, h = 0, raf = 0;
  function resize() {
    w = canvas.width = window.innerWidth;
    h = canvas.height = window.innerHeight;
  }
  resize();
  window.addEventListener('resize', resize);

  const count = window.innerWidth < 720 ? 8 : 14;
  const motes = Array.from({ length: count }, () => ({
    x: Math.random() * (w || 1280),
    y: Math.random() * (h || 800),
    r: 1.4 + Math.random() * 2.2,
    vx: (Math.random() - 0.5) * 0.18,
    vy: -0.12 - Math.random() * 0.22,
    phase: Math.random() * Math.PI * 2,
    speed: 0.012 + Math.random() * 0.015,
  }));

  function frame() {
    if (!enabled) {
      ctx.clearRect(0, 0, w, h);
      raf = 0;
      return;
    }
    ctx.clearRect(0, 0, w, h);
    const scene = document.documentElement.dataset.skScene || 'day';
    const rgb = scene === 'night' ? '236,214,158' : scene === 'dusk' ? '255,236,210' : '255,252,244';

    for (const m of motes) {
      m.phase += m.speed;
      m.x += m.vx + Math.sin(m.phase) * 0.15;
      m.y += m.vy;
      if (m.y < -10) { m.y = h + 10; m.x = Math.random() * w; }
      if (m.x < -10) m.x = w + 10;
      if (m.x > w + 10) m.x = -10;

      const alpha = (0.22 + 0.36 * (0.5 + 0.5 * Math.sin(m.phase))) * (scene === 'night' ? 1.15 : 0.9);
      const grad = ctx.createRadialGradient(m.x, m.y, 0, m.x, m.y, m.r * 3.2);
      grad.addColorStop(0, `rgba(${rgb},${alpha.toFixed(3)})`);
      grad.addColorStop(1, `rgba(${rgb},0)`);
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(m.x, m.y, m.r * 3.2, 0, Math.PI * 2);
      ctx.fill();
    }
    raf = requestAnimationFrame(frame);
  }

  document.addEventListener('visibilitychange', () => {
    if (document.hidden && raf) { cancelAnimationFrame(raf); raf = 0; }
    else if (!document.hidden && enabled && !raf) frame();
  });

  if (enabled) frame();

  return {
    toggle() {
      enabled = !enabled;
      writePref(MOTES_KEY, enabled ? '1' : '0');
      if (enabled && !raf) frame();
      return enabled;
    },
    isEnabled: () => enabled,
  };
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', mountShinkaiTheme);
} else {
  mountShinkaiTheme();
}
