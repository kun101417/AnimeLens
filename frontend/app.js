/* AnimeLens 前端 · 由 MiniMax-M4 负责
 * 约定：所有数量、进度、覆盖范围一律从 /api/status 等接口实时获取，不写死任何数字。
 * 术语：characters=建档角色数；gallery_characters=可识别图库角色数；
 *       gallery_images=训练参考图数；collection.images=已采集原始图数。四者不可混用。
 */

const $ = (s, root = document) => root.querySelector(s);
const $$ = (s, root = document) => [...root.querySelectorAll(s)];
const H = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
// 同源只放行两类静态/受控路径：样例图与已发布版本的参考图；其余同源地址与任意 http 外链一律拒绝。
const SAME_ORIGIN_ALLOW = [/^\/api\/avatar\/[A-Za-z0-9_-]{1,32}$/, /^\/static\/assets\/cast\/\d+\.jpg$/, /^\/examples\//, /^\/api\/references\/\d{8}-\d{6}-\d+\/\d+$/];
const safeURL = value => {
  try {
    const u = new URL(value, location.origin);
    if (u.protocol === 'https:') return u.href;
    return (u.origin === location.origin && SAME_ORIGIN_ALLOW.some(re => re.test(u.pathname))) ? u.href : '';
  } catch { return ''; }
};
// 参考图必须来自本机同源接口：即使后端给出 https 外链也不直接使用，避免把外链当参考图渲染。
const referenceURL = value => {
  try {
    const u = new URL(value, location.origin);
    return (u.origin === location.origin && /^\/api\/references\/\d{8}-\d{6}-\d+\/\d+$/.test(u.pathname)) ? u.href : '';
  } catch { return ''; }
};
const title = c => c?.name_cn || c?.name || '尚未建档';
const fmt = n => new Intl.NumberFormat('zh-CN').format(Number(n) || 0);
const image = (url, alt, cls = '') => !safeURL(url) ? '' : `<img src="${H(safeURL(url))}" alt="${H(alt)}" class="${H(cls)}" loading="lazy" referrerpolicy="no-referrer">`;
// 本地会话缩略图使用 blob: 地址，由本页面自己创建，不经过 safeURL 的外链白名单。
const localImage = (url, alt, cls = '') => `<img src="${H(String(url || '').startsWith('blob:') ? url : safeURL(url))}" alt="${H(alt)}" class="${H(cls)}" loading="lazy" referrerpolicy="no-referrer">`;

const VIEWS = { recognize: '图片识别', characters: '角色图鉴', works: '作品范围', data: '数据与模型', guide: '使用说明' };
const JOB_STATE = { running: '进行中', completed:'本轮完成', paused: '已暂停', failed: '失败', finished_pass: '本轮结束', not_started: '未开始', idle: '空闲' };
const WORK_STATUS = { synced: '已同步人物', needs_review: '待核对版本', pending: '待同步', syncing: '正在同步' };
// unknown_reason 来自后端；相近候选保护是未校准的保守启发式，不代表开放集准确率已验证。
const UNKNOWN_REASON = {
  similar_candidates: {
    label: '无法确认，候选接近',
    note: '前两名候选的特征距离差不足 0.01，无法可靠区分。这是未校准的保守启发式保护，不代表开放集识别准确率已经验证。'
  },
  distance_exceeded: {
    label: '无法确认，距离超阈值',
    note: '最相近候选的特征距离超过判定阈值，当前图库里没有足够接近的已知角色。'
  },
  low_classifier_score: {
    label: '无法确认，分数偏低',
    note: '已训练模型给出的最高分类分数低于未知阈值；该分数未经概率校准。'
  }
};
const UNKNOWN_FALLBACK = {
  label: '无法确认',
  note: '当前图库无法确认这位人物的身份，可能不在图库内、遮挡严重或样本不足。'
};

let state = {
  page: 1, total: 0, limit: 60,
  status: null,
  file: null, objectURL: null, busy: false,
  regions: [], selected: 0,
  recognized: '',
  workLimit: 200,
  history: []
};
let searchSequence = 0;
let detailSequence = 0;

/* ───────────────────────── 基础工具 ───────────────────────── */

async function api(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch (e) {
    if (e && e.name === 'AbortError') throw e;
    throw new Error('无法连接本地服务，请确认后端正在运行。');
  }
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = result && result.detail;
    let message;
    if (typeof detail === 'string') message = detail;
    else if (Array.isArray(detail)) message = detail.map(d => d?.msg || d?.message || JSON.stringify(d)).join('；');
    else message = `请求失败（HTTP ${response.status}）`;
    const err = new Error(message);
    err.status = response.status;
    throw err;
  }
  if (result === null) throw new Error('服务器返回了无法读取的内容');
  return result;
}

function notify(message) {
  const el = $('#toast');
  el.textContent = message;
  el.hidden = false;
  clearTimeout(notify.timer);
  notify.timer = setTimeout(() => { el.hidden = true; }, 4500);
}
function error(message = '') {
  const el = $('#upload-error');
  el.textContent = message;
  el.hidden = !message;
}
function debounce(fn, ms = 350) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}
function pct(value) {
  const n = Number(value);
  return Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : '—';
}
function timeText(value) {
  if (!value) return '—';
  const d = new Date(value.endsWith('Z') || value.includes('+') ? value : `${value}Z`);
  return Number.isNaN(d.getTime()) ? String(value) : d.toLocaleString('zh-CN', { hour12: false });
}

/* ───────────────────────── 路由 ───────────────────────── */

function navigate(view) { location.hash = view; }
function route() {
  let view = location.hash.slice(1) || 'recognize';
  if(view==='dashboard')view='data';
  if (!VIEWS[view]) view = 'recognize';
  $$('.view').forEach(el => { el.hidden = el.id !== `view-${view}`; });
  $$('nav a').forEach(a => a.classList.toggle('active', a.dataset.view === view));
  document.body.dataset.view = view;
  $$('nav a').forEach(a=>a.dataset.view===view ? a.setAttribute('aria-current','page') : a.removeAttribute('aria-current'));
  $('#page-label').textContent = VIEWS[view];
  document.title = `${VIEWS[view]} · AnimeLens`;
  window.scrollTo({ top: 0, behavior: 'auto' });
  if (view === 'characters') loadCharacters();
  if (view === 'works') loadWorks();
  if (view === 'data') loadStatus(true);
}
window.addEventListener('hashchange', route);
$$('.rail a[href^="#"]').forEach(a=>a.addEventListener('click',e=>{
 if (a.hash===location.hash){e.preventDefault();window.scrollTo({top:0,behavior:'auto'})}
}));
$$('[data-navigate]').forEach(b => b.addEventListener('click', () => navigate(b.dataset.navigate)));
$('#quick-search').addEventListener('click', () => { navigate('characters'); setTimeout(() => $('#search').focus(), 30); });
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    navigate('characters');
    setTimeout(() => $('#search').focus(), 30);
  }
});
document.addEventListener('error', e => { if (e.target.tagName === 'IMG') e.target.style.visibility = 'hidden'; }, true);

/* ───────────────────────── 输入方式切换 ───────────────────────── */

function setInputTab(text) {
  $('.desk').classList.toggle('text-mode',text);
  $('#tab-image').classList.toggle('active', !text);
  $('#tab-text').classList.toggle('active', text);
  $('#tab-image').setAttribute('aria-selected', String(!text));
  $('#tab-text').setAttribute('aria-selected', String(text));
  $('#image-input-panel').hidden = text;
  $('#preview-empty').hidden = !!state.file && !text;
  $('#text-input-panel').hidden = !text;
  error();
}
$('#tab-image').addEventListener('click', () => setInputTab(false));
$('#tab-text').addEventListener('click', () => setInputTab(true));
$$('[data-prompt]').forEach(b => b.addEventListener('click', () => {
  $('#description').value = b.dataset.prompt;
  $('#description').focus();
}));
$('#description').addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $('#description-search').click(); }
});
$('#description-search').addEventListener('click', () => {
  const text = $('#description').value.trim();
  if (!text) { error('请先输入角色名、作品名或外观特征。'); return; }
  $('#search').value = text;
  $('#attr-filter').value = '';
  $('#work-filter').value = '';
  setRecognized('');
  state.page = 1;
  if (location.hash === '#characters') loadCharacters(); else navigate('characters');
});

/* ───────────────────────── 选择图片 ───────────────────────── */

function selectFile(file) {
  if (state.busy) { notify('请等待当前图片处理完成。'); return; }
  if (!file) return;
  if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type)) { error('请选择 JPG、PNG 或 WebP 图片。'); return; }
  if (file.size > 12 * 1024 * 1024) { error('图片超过 12 MB，请先缩小图片。'); return; }
  if (state.objectURL) URL.revokeObjectURL(state.objectURL);
  state.file = file;
  state.objectURL = URL.createObjectURL(file);
  state.regions = [];
  state.selected = 0;
  $('#preview').src = state.objectURL;
  $('#preview').style.visibility = 'visible';
  $('#preview-empty').hidden = true;
  $('.desk').classList.add('chosen-mode');
  $('#preview-wrap').hidden = false;
  $('#filename').textContent = file.name || '粘贴的图片';
  $('#file-info').hidden = false;
  $('#recognize').disabled = false;
  $('#info-more').open=false;
  $('#result-status').textContent = '已选择图片';
  $('#results').replaceChildren();
  $('#result-summary').hidden = true;
  $('#result-summary').replaceChildren();
  $('#person-chips').hidden = true;
  $('#person-chips').replaceChildren();
  $('#boxes').replaceChildren();
  $('#elapsed').textContent = '';
  $('#image-meta').textContent = `${(file.size / 1024).toFixed(0)} KB`;
  error();
  setInputTab(false);
}
$('#file').addEventListener('change', e => { selectFile(e.target.files[0]); e.target.value = ''; });
$('#dropzone').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('#file').click(); } });
['dragenter', 'dragover'].forEach(type => $('#dropzone').addEventListener(type, e => { e.preventDefault(); $('#dropzone').classList.add('dragover'); }));
['dragleave', 'drop'].forEach(type => $('#dropzone').addEventListener(type, e => { e.preventDefault(); $('#dropzone').classList.remove('dragover'); }));
$('#dropzone').addEventListener('drop', e => {
  if (e.dataTransfer.files.length !== 1) { error('每次请选择一张图片，多人物可以放在同一张图片中。'); return; }
  selectFile(e.dataTransfer.files[0]);
});
document.addEventListener('paste', e => {
  if (['INPUT', 'TEXTAREA'].includes(e.target.tagName)) return;
  const item = [...(e.clipboardData?.items || [])].find(i => i.type.startsWith('image/'));
  if (item) { navigate('recognize'); selectFile(item.getAsFile()); }
});
function clearFile() {
  if (state.busy) return;
  if (state.objectURL) URL.revokeObjectURL(state.objectURL);
  state.file = null;
  state.objectURL = null;
  state.regions = [];
  $('#preview-wrap').hidden = true;
  $('#preview-empty').hidden = false;
  $('.desk').classList.remove('chosen-mode');
  $('#preview').removeAttribute('src');
  $('#file-info').hidden = true;
  $('#recognize').disabled = true;
  $('#results').replaceChildren();
  $('#result-summary').hidden = true;
  $('#result-summary').replaceChildren();
  $('#person-chips').hidden = true;
  $('#person-chips').replaceChildren();
  $('#boxes').replaceChildren();
  $('#result-status').textContent = '等待上传';
  error();
}
$('#clear-file').addEventListener('click', clearFile);

/* ───────────────────────── 检测框绘制 ───────────────────────── */

$('#preview').addEventListener('load', () => {
  $('#image-meta').textContent = `${$('#preview').naturalWidth} × ${$('#preview').naturalHeight} px`;
  drawBoxes();
});
new ResizeObserver(drawBoxes).observe($('#image-stage'));

function drawBoxes() {
  const im = $('#preview'), stage = $('#image-stage'), layer = $('#boxes');
  layer.replaceChildren();
  if (!im.naturalWidth || !im.clientWidth) return;
  const r = im.getBoundingClientRect(), base = stage.getBoundingClientRect();
  state.regions.forEach((p, i) => {
    const [x0, y0, x1, y1] = p.box;
    const b = document.createElement('button');
    b.className = 'person-box' + (i === state.selected ? ' selected' : '') + (p.unknown ? ' unknown' : '');
    b.type = 'button';
    b.setAttribute('aria-label', `查看人物 ${i + 1}${p.unknown ? '（无法确认）' : ''}`);
    Object.assign(b.style, {
      left: `${r.left - base.left + x0 / im.naturalWidth * r.width}px`,
      top: `${r.top - base.top + y0 / im.naturalHeight * r.height}px`,
      width: `${(x1 - x0) / im.naturalWidth * r.width}px`,
      height: `${(y1 - y0) / im.naturalHeight * r.height}px`
    });
    const label = document.createElement('span');
    label.textContent = `人物 ${i + 1}`;
    b.append(label);
    b.addEventListener('click', () => selectPerson(i, true));
    layer.append(b);
  });
}

function selectPerson(index, scroll) {
  state.selected = index;
  drawBoxes();
  $$('.person-result').forEach((el, i) => el.classList.toggle('selected', i === index));
  $$('.person-chip').forEach((el, i) => el.classList.toggle('active', i === index));
  if (scroll) $(`#person-${index}`)?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

/* ───────────────────────── 识别 ───────────────────────── */

function barRatio(value, best, mode) {
  if (mode === 'classifier') return best > 0 ? Math.max(0.06, Math.min(1, value / best)) : 1;
  return value > 0 ? Math.max(0.06, Math.min(1, best / value)) : 1;
}

function candidateHTML(c, j, result, bestValue) {
  const ch = c.character;
  const mode = result.method === 'classifier';
  const value = mode ? c.classifier_score : c.distance;
  const ratio = barRatio(value, bestValue, mode);
  const attrs = (ch?.attributes || []).slice(0, 3);
  const name = title(ch);
  const refURL = referenceURL(c.reference_image);
  const postURL = safeURL(c.reference_post_url);
  // 参考图与来源链接放在按钮外，避免在 <button> 内嵌套 <a>。
  return `<div class="candidate-wrap">
    <button type="button" class="candidate" data-character="${H(c.character_id)}">
      <span class="rank">${j + 1}</span>
      ${image(castMap.get(String(c.character_id))?.image || ch?.image || refURL, name)}
      <span class="candidate-main">
        <b>${H(name)}</b>
        <small>${H(castMap.get(String(c.character_id))?.work || ch?.appearances?.[0]?.title || (ch?.works?.[0]?.title ? '关联范围：' + ch.works[0].title : '作品待补充'))}</small>
        ${ch?.cv ? `<small class="cv-line">CV：${H(ch.cv)}</small>` : ''}
        ${Number.isInteger(c.reference_count) && c.reference_count >= 0 ? `<small>训练参考图：${H(c.reference_count)} 张</small>` : ''}
        ${attrs.length ? `<span class="candidate-attrs">${attrs.map(a => `<i>${H(a)}</i>`).join('')}</span>` : ''}
      </span>
      <span class="candidate-score" title="${mode ? '分类分数，未经概率校准，越大越靠前' : '特征距离，越小越相似；不是概率'}">
        <span class="measure">${mode?"分类分数":"特征距离"}</span><em>${mode ? Number(c.classifier_score).toFixed(3) : Number(c.distance).toFixed(4)}</em>
        <span class="distance-track"><span class="distance-fill" style="width:${(ratio * 100).toFixed(1)}%"></span></span>
      </span>
    </button>
    <div class="candidate-ref">
      ${refURL
        ? `<img class="ref-thumb" src="${H(refURL)}" alt="${H(name)} 在图库中的训练参考图" loading="lazy">`
        : '<span class="ref-missing">参考图暂不可用</span>'}
      <div class="ref-meta">
        <span>${refURL ? '图库训练参考图，可与上传图片比对' : '当前图库版本未提供这张参考图，可先对照角色头像'}</span>
        ${postURL ? `<a href="${H(postURL)}" target="_blank" rel="noopener noreferrer">图片来源 ↗</a>` : '<small>未记录来源链接</small>'}
      </div>
    </div>
  </div>`;
}

function renderResults(result) {
  const mode = result.method === 'classifier';
  const persons = result.persons || [];
  $('#result-status').textContent = `${persons.length} 位人物`;

  // 概要条：模型、方式、阈值来源、图库覆盖
  const summary = $('#result-summary');
  summary.hidden = false;
  summary.innerHTML = `
    <div class="summary-item"><span>识别方式</span><b>${mode ? '已训练角色模型' : '视觉相似检索'}</b></div>
    <div class="summary-item"><span>判定阈值</span><b>${Number.isFinite(result.threshold) ? Number(result.threshold).toFixed(4) : '—'}</b></div>
    <div class="summary-item"><span>阈值来源</span><b>${result.threshold_origin === 'upstream_unvalidated' ? '上游初始值（未经本地校准）' : '验证集已知角色标定'}</b></div>
    <div class="summary-item"><span>图库覆盖</span><b>${fmt(result.gallery_characters)} 位角色 / ${fmt(result.gallery_images)} 张参考图</b></div>
    <div class="summary-item"><span>图库版本</span><b>${H(result.gallery_version || '—')}</b></div>`;

  if (!persons.length) {
    $('#results').innerHTML = `<p class="result-note">${H(result.message || '没有检测到人物。')}</p>`;
    $('#person-chips').hidden = true;
    return;
  }

  // 人物快速跳转（移动端友好）
  const chips = $('#person-chips');
  chips.hidden = false;
  chips.innerHTML = persons.map((p, i) => {
    const top = p.candidates[0];
    const name = p.unknown ? '无法确认' : title(top?.character);
    return `<button type="button" class="person-chip${i === 0 ? ' active' : ''}" data-person="${i}"><b>${i + 1}</b>${H(name)}</button>`;
  }).join('');
  $$('[data-person]').forEach(b => b.addEventListener('click', () => selectPerson(Number(b.dataset.person), true)));

  $('#results').innerHTML = persons.map((p, i) => {
    const cands = p.candidates || [];
    const values = cands.map(c => (mode ? c.classifier_score : c.distance)).filter(Number.isFinite);
    const bestValue = values.length ? (mode ? Math.max(...values) : Math.min(...values)) : 0;
    const reason = p.unknown ? (UNKNOWN_REASON[p.unknown_reason] || UNKNOWN_FALLBACK) : null;
    const stateLabel = reason ? reason.label : '候选角色';
    const stateNote = reason
      ? `${reason.note}以下候选仅供参考。`
      : '按相似程度排序，点击角色查看档案。';
    const scoreText = p.detection_score == null ? '' : `检测分数 ${Number(p.detection_score).toFixed(2)}`;
    return `<section class="person-result${i === 0 ? ' selected' : ''}" id="person-${i}" data-person-card="${i}">
      <h3>
        <span class="person-title"><b>人物 ${i + 1}</b>${scoreText ? `<small>${H(scoreText)}</small>` : ''}</span>
        <span class="person-state ${p.unknown ? 'is-unknown' : 'is-known'}">${H(stateLabel)}</span>
      </h3>
      <p class="person-note${p.unknown ? ' is-unknown' : ''}">${H(stateNote)}</p>
      ${cands.length
        ? cands.map((c, j) => candidateHTML(c, j, result, bestValue)).join('')
        : '<p class="result-note">这位人物没有可返回的候选。</p>'}
    </section>`;
  }).join('') + `<p class="result-note">${
    mode
      ? '排序依据为分类分数（未校准），越大越靠前；这不是经过验证的识别准确率。'
      : '数值为特征距离，越小越相似；不能换算成正确率。'
  }图库当前覆盖 ${fmt(result.gallery_characters)} 位角色（图库版本 ${H(result.gallery_version || '未知')}）。${
    result.threshold_origin === 'upstream_unvalidated' ? '判定阈值尚未经过本地数据校准。' : ''
  }${
    persons.some(p => p.unknown_reason === 'similar_candidates')
      ? '「候选接近」保护是未校准的保守启发式，不代表开放集识别准确率已经验证。'
      : ''
  }</p>`;

  // 参考图读取失败时降级为文字说明，不留空白。
  $$('.ref-thumb').forEach(img => img.addEventListener('error', () => {
    const note = document.createElement('span');
    note.className = 'ref-missing';
    note.textContent = '参考图读取失败';
    img.replaceWith(note);
  }, { once: true }));

  $$('[data-person-card]').forEach(el => {
    el.addEventListener('click', e => {
      if (e.target.closest('.candidate')) return;
      selectPerson(Number(el.dataset.personCard), false);
    });
  });
}

function pushHistory(result) {
  if (!state.file) return;
  const top = result.persons[0]?.candidates?.[0]?.character;
  state.history.unshift({
    file: state.file,
    // 单独创建缩略图地址：预览用的 objectURL 会在换图时被释放。
    url: URL.createObjectURL(state.file),
    name: state.file.name || '粘贴的图片',
    method: result.method,
    persons: result.persons.length,
    top: top ? title(top) : '无法确认',
    time: new Date()
  });
  while (state.history.length > 6) {
    const dropped = state.history.pop();
    if (dropped) URL.revokeObjectURL(dropped.url);
  }
  renderHistory();
}
function clearHistory() {
  state.history.forEach(h => URL.revokeObjectURL(h.url));
  state.history = [];
  renderHistory();
}
function renderHistory() {
  const section = $('#history-section');
  section.hidden = !state.history.length;
  $('#history').innerHTML = state.history.map((h, i) => `<button type="button" class="history-item" data-history="${i}" title="用这张图片重新识别">
    ${localImage(h.url, h.name)}
    <span><strong>${H(h.name)}</strong><small>${h.persons} 位人物 · 首候选 ${H(h.top)}</small><small>${H(h.time.toLocaleTimeString('zh-CN', { hour12: false }))} · ${h.method === 'classifier' ? '已训练模型' : '相似检索'}</small></span>
  </button>`).join('');
}
$('#clear-history').addEventListener('click', clearHistory);
$('#history').addEventListener('click', async e => {
  const b = e.target.closest('[data-history]');
  if (!b || state.busy) return;
  const entry = state.history[Number(b.dataset.history)];
  if (!entry?.file) return;
  navigate('recognize');
  selectFile(entry.file);
  await recognize();
});

async function recognize() {
  if (!state.file || state.busy) return;
  state.busy = true;
  $('#recognize').disabled = true;
  $('.desk').classList.add('working');
  $('#clear-file').disabled = true;
  $('#results').setAttribute('aria-busy', 'true');
  error();
  $('#result-status').textContent = '正在识别';
  $('#results').innerHTML = '<div class="loading-state"><span class="spinner" aria-hidden="true"></span>正在检测人物并检索本地角色图库…</div>';
  const form = new FormData();
  form.append('file', state.file);
  const topK = Number($('#topk').value) || 5;
  try {
    const result = await api(`/api/recognize?multi=${$('#multi').checked}&top_k=${topK}&method=${$('#method').value}`, { method: 'POST', body: form });
    state.regions = result.persons || [];
    state.selected = 0;
    drawBoxes();
    const size = Array.isArray(result.image_size) ? result.image_size : null;
    if (size) $('#image-meta').textContent = `${size[0]} × ${size[1]} px（已按 EXIF 校正）`;
    $('#elapsed').textContent = Number.isFinite(result.elapsed_ms) ? `${(result.elapsed_ms / 1000).toFixed(2)} 秒` : '';
    renderResults(result);
    pushHistory(result);
    if (!$('#view-recognize').hidden) $('.stage-box').scrollIntoView({block:'start',behavior:'smooth'});
    loadStatus();
  } catch (e) {
    error(e.message);
    $('#results').replaceChildren();
    $('#result-summary').hidden = true;
    $('#result-status').textContent = '暂未完成';
  } finally {
    state.busy = false;
    $('.desk').classList.remove('working');
    $('#recognize').disabled = !state.file;
    $('#clear-file').disabled = false;
    $('#results').setAttribute('aria-busy', 'false');
  }
}
$('#recognize').addEventListener('click', recognize);

/* ───────────────────────── 角色图鉴 ───────────────────────── */

function setRecognized(value) {
  state.recognized = value;
  $$('.seg-btn').forEach(b => b.classList.toggle('active', b.dataset.recognized === value));
}
$$('.seg-btn').forEach(b => b.addEventListener('click', () => { setRecognized(b.dataset.recognized); state.page = 1; loadCharacters(); }));

function renderActiveFilters() {
  const chips = [];
  const q = $('#search').value.trim();
  const work = $('#work-filter').value.trim();
  const attr = $('#attr-filter').value;
  if (q) chips.push(['q', `关键词：${q}`]);
  if (work) chips.push(['work', `作品：${work}`]);
  if (attr) chips.push(['attr', `特征：${attr}`]);
  if (state.recognized === 'true') chips.push(['recognized', '仅已进入识别图库']);
  const box = $('#active-filters');
  box.hidden = !chips.length;
  box.innerHTML = chips.map(([key, label]) => `<button type="button" class="filter-chip" data-clear="${key}">${H(label)}<span aria-hidden="true">×</span></button>`).join('');
}
$('#active-filters').addEventListener('click', e => {
  const b = e.target.closest('[data-clear]');
  if (!b) return;
  const key = b.dataset.clear;
  if (key === 'q') $('#search').value = '';
  if (key === 'work') $('#work-filter').value = '';
  if (key === 'attr') $('#attr-filter').value = '';
  if (key === 'recognized') setRecognized('');
  state.page = 1;
  loadCharacters();
});
$('#reset-filters').addEventListener('click', () => {
  $('#search').value = '';
  $('#work-filter').value = '';
  $('#attr-filter').value = '';
  setRecognized('');
  state.page = 1;
  loadCharacters();
});

function skeletonCards(n = 8) {
  return Array.from({ length: n }, () => '<div class="skeleton-card"><div class="skeleton portrait"></div><div class="skeleton line"></div><div class="skeleton line short"></div></div>').join('');
}

async function loadCharacters() {
  const seq = ++searchSequence;
  const params = new URLSearchParams({
    q: $('#search').value,
    work: $('#work-filter').value,
    attr: $('#attr-filter').value,
    page: state.page,
    limit: state.limit
  });
  if (state.recognized === 'true') params.set('recognized', 'true');
  renderActiveFilters();
  $('#search-summary').textContent = '正在检索角色…';
  $('#character-grid').innerHTML = skeletonCards();
  try {
    const result = await api('/api/characters?' + params);
    if (seq !== searchSequence) return;
    state.total = result.total;
    $('#character-count').textContent = `${fmt(result.total)} 位角色`;
    $('#search-summary').textContent = result.total
      ? `找到 ${fmt(result.total)} 位角色 · ${result.search_mode} · 第 ${result.page} 页`
      : `没有符合条件的角色 · ${result.search_mode}`;
    $('#character-grid').innerHTML = result.items.length
      ? result.items.map(c => {
        const matched = c.matched_attributes || [];
        return `<button type="button" class="character-card" data-character="${H(c.id)}">
          <div class="portrait">
            <span class="initial">${H(title(c).slice(0, 1))}</span>
            ${image(castMap.get(String(c.id))?.image || c.image, title(c))}
            ${c.recognition_available ? '<span class="badge blue">已进入识别图库</span>' : c.danbooru_tag ? '<span class="badge">已有图片标签</span>' : ''}
          </div>
          <h3>${H(title(c))}</h3>
          <p>${H(castMap.get(String(c.id))?.work || c.work_titles?.[0] || '作品待补充')}</p>
          ${c.cv ? `<p class="cv-line">CV：${H(c.cv)}</p>` : ''}
          <div class="attributes">${(c.attributes || []).slice(0, 3).map(a => `<span class="${matched.includes(a) ? 'hit' : ''}">${H(a)}</span>`).join('')}</div>
        </button>`;
      }).join('')
      : '<div class="empty-search"><h3>还没有找到符合条件的角色</h3><p>试试更少的外观特征，或使用角色名、作品名检索。只有已补充外观标签的角色能参与特征检索。</p><button type="button" class="secondary" data-reset="1">重置筛选</button></div>';
    const pages = Math.max(1, Math.ceil(result.total / state.limit));
    $('#page-number').textContent = `${state.page} / ${pages}`;
    $('#prev').disabled = state.page <= 1;
    $('#next').disabled = state.page >= pages;
  } catch (e) {
    if (seq === searchSequence) {
      $('#search-summary').textContent = e.message;
      $('#character-grid').innerHTML = '<div class="empty-search"><h3>检索没有完成</h3><p>请检查本地服务后重试。</p></div>';
    }
  }
}
$('#character-grid').addEventListener('click', e => {
  if (e.target.closest('[data-reset]')) { $('#reset-filters').click(); return; }
  const chip = e.target.closest('.attributes span');
  if (chip) {
    // 点击卡片上的外观特征，直接作为筛选条件
    e.stopPropagation();
    $('#attr-filter').value = chip.textContent;
    state.page = 1;
    loadCharacters();
  }
});
$('#search-form').addEventListener('submit', e => { e.preventDefault(); state.page = 1; loadCharacters(); });
$('#search').addEventListener('input', debounce(() => { state.page = 1; loadCharacters(); }));
$('#attr-filter').addEventListener('change', () => { state.page = 1; loadCharacters(); });
$('#work-filter').addEventListener('input', debounce(() => { state.page = 1; loadCharacters(); }));
$('#prev').addEventListener('click', () => { if (state.page > 1) { state.page--; loadCharacters(); window.scrollTo({ top: 0, behavior: 'smooth' }); } });
$('#next').addEventListener('click', () => { if (state.page * state.limit < state.total) { state.page++; loadCharacters(); window.scrollTo({ top: 0, behavior: 'smooth' }); } });

/* ───────────────────────── 角色详情 ───────────────────────── */

document.addEventListener('click', e => {
  const b = e.target.closest('[data-character]');
  if (b) openCharacter(b.dataset.character);
});

function renderRoleSampleQuality(c){
  const q=c&&c.sample_quality_support;
  if(!q)return '';
  const r=q.recent_cleaned||{},parts=[];
  const add=(label,value)=>{if(value!=null)parts.push(`${label}${fmt(value)}`)};
  add('正式图库参考图：',q.published_train_references);
  add('最近统计原图：',r.raw_images);
  add('最近清洗训练组：',r.train_groups);
  add('最近清洗验证组：',r.val_groups);
  add('最近清洗测试组：',r.test_groups);
  if(r.train_groups!=null&&q.min_train_groups!=null)add('距门槛还差：',Math.max(0,q.min_train_groups-r.train_groups));
  if(r.train_groups!=null&&q.target_train_groups!=null)add(`距${fmt(q.target_train_groups)}组目标还差：`,Math.max(0,q.target_train_groups-r.train_groups));
  if(r.qualified===false&&r.train_groups>=q.min_train_groups&&q.min_train_groups!=null&&(!r.val_groups||!r.test_groups))parts.push('还需独立验证或测试样本');
  const headline = parts.filter(t=>/^(正式图库参考图|最近清洗训练组|距门槛还差)/.test(t));
  const rest = parts.filter(t=>!headline.includes(t));
  return parts.length?`<details class="role-sample-quality"><summary>${H(headline.join(' · ')||'样本统计')}</summary><p>${H(rest.join('；'))}</p></details>`:'';
}

async function openCharacter(cid) {
  const seq = ++detailSequence;
  const dialog = $('#detail-dialog');
  if (!dialog.open) {
    $('#detail-content').innerHTML = '<div class="loading-state"><span class="spinner" aria-hidden="true"></span>正在读取角色档案…</div>';
    dialog.showModal();
  }
  try {
    const c = await api('/api/characters/' + encodeURIComponent(cid));
    if (seq !== detailSequence) return;
    const appearances = c.appearances?.length ? c.appearances : (c.works || []);
    const aliases = (c.aliases || []).filter(Boolean);
    const evidence = c.attribute_evidence
      ? `外观标签由 ${fmt(c.attribute_evidence.images)} 张已采集图片统计得出（最低出现频率 ${pct(c.attribute_evidence.minimum_frequency)}）。`
      : c.mapping_evidence ? '外观标签来自 Danbooru 角色 Wiki 的显式链接。' : '尚未补充外观标签统计。';
    $('#detail-content').innerHTML = `
      <div class="detail-hero">
        ${image(castMap.get(String(c.id))?.image || c.image, title(c))}
        <div>
          <span class="section-kicker">角色档案 #${H(c.id)}</span>
          ${safeURL(castMap.get(String(c.id))?.source) ? `<a href="${H(safeURL(castMap.get(String(c.id)).source))}" class="text-button" target="_blank" rel="noopener noreferrer">查看插画出处 ↗</a>` : ''}
          <h2>${H(title(c))}</h2>
          <div class="original-name">${H(c.name)}</div>
          ${c.cv ? `<div class="detail-cv">配音 / CV：<strong>${H(c.cvs?.length ? c.cvs.join(' / ') : c.cv)}</strong></div>` : ''}
          ${aliases.length ? `<div class="alias-list">${aliases.slice(0, 8).map(a => `<span>${H(a)}</span>`).join('')}</div>` : ''}
          <div class="detail-flag${c.recognition_available ? ' in' : ''}">${c.recognition_available ? '已进入识别图库' : '尚未进入识别图库'}</div>
          <p class="detail-flag-note">${c.recognition_available
            ? '这位角色在当前图库中有训练参考图，可能出现在图片识别的候选里；是否识别正确仍需人工核对。'
            : '这位角色目前只有资料档案，图片识别不会返回它；仍可查看作品、简介与百科入口。'}</p>
          ${renderRoleSampleQuality(c)}
          <p>${c.danbooru_tag ? '图片标签：' + H(c.danbooru_tag) : '图片标签尚未映射'}</p>
          <div class="detail-attrs">${(c.attributes || []).map(a => `<button type="button" class="badge blue" data-attr-filter="${H(a)}">${H(a)}</button>`).join('')}</div>
        </div>
      </div>
      <div class="detail-body">
        <h3>${c.appearances?.length ? '出场作品' : '关联范围'}</h3>
        <div class="detail-works">
          ${appearances.length
            ? appearances.map(w => `<a href="https://bgm.tv/subject/${encodeURIComponent(w.bangumi_id)}" target="_blank" rel="noopener noreferrer"><span>${H(w.title)}</span><small>${H(w.role || '未标注')}</small></a>`).join('')
            : '<p class="small-text">暂无关联作品。</p>'}
        </div>
        <h3>角色简介</h3>
        <p>${H(c.summary || '暂无简介，欢迎通过下方来源查看详情。')}</p>
        <h3>继续了解这个角色</h3>
        <div class="detail-links">${(c.links || []).map(l => `<a href="${H(safeURL(l.url))}" target="_blank" rel="noopener noreferrer">${H(l.name)} ↗</a>`).join('')}</div>
        <p class="source-note">以上为外部搜索入口，是否存在精确匹配由对应站点决定。</p>
        <div class="anilist-info">
          ${c.anilist
            ? `<p>AniList：${H(c.anilist.name?.full || '')} · 已确认唯一名称匹配</p>`
            : '<button type="button" class="secondary" data-anilist="' + H(c.id) + '">查询 AniList 补充资料</button>'}
        </div>
        <p class="source-note">外观标签来源：${H(evidence)}</p>
        ${safeURL(c.metadata_source) ? `<a class="source-note" href="${H(safeURL(c.metadata_source))}" target="_blank" rel="noopener noreferrer">角色元数据与头像来源：Bangumi 归档 ↗</a>` : ''}
      </div>`;
    $('#close-detail').focus();
  } catch (e) {
    if (seq === detailSequence) {
      $('#detail-content').innerHTML = `<div class="empty-search"><h3>无法读取角色档案</h3><p>${H(e.message)}</p></div>`;
    }
  }
}
$('#close-detail').addEventListener('click', () => $('#detail-dialog').close());
$('#detail-dialog').addEventListener('click', e => {
  if (e.target !== $('#detail-dialog')) return;
  const r = e.target.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) e.target.close();
});
$('#detail-content').addEventListener('click', e => {
  const b = e.target.closest('[data-attr-filter]');
  if (!b) return;
  $('#detail-dialog').close();
  $('#attr-filter').value = b.dataset.attrFilter;
  $('#search').value = '';
  $('#work-filter').value = '';
  state.page = 1;
  navigate('characters');
});

document.addEventListener('click', async e => {
  const button = e.target.closest('[data-anilist]');
  if (!button) return;
  button.disabled = true;
  button.textContent = '正在查询 AniList…';
  try {
    const r = await api(`/api/characters/${encodeURIComponent(button.dataset.anilist)}/anilist`, { method: 'POST' });
    if (r.matched) {
      notify(`已关联 AniList：${r.character?.name?.full || ''}`);
      await openCharacter(button.dataset.anilist);
    } else {
      notify('未确认唯一匹配，请通过外部搜索入口核对。');
      button.textContent = '未确认匹配，可稍后重试';
    }
  } catch (err) {
    notify(err.message);
    button.textContent = '重新查询 AniList';
  } finally {
    button.disabled = false;
  }
});

/* ───────────────────────── 作品范围 ───────────────────────── */

async function loadWorks() {
  const params = new URLSearchParams({
    q: $('#work-query').value,
    status: $('#work-status').value,
    page: 1,
    limit: state.workLimit
  });
  $('#work-summary').textContent = '正在读取作品记录…';
  try {
    const payload = await api('/api/works?' + params);
    // 带 page 时后端返回 {items,total,page,limit}；不带 page 才是数组，两种都兼容。
    const rows = Array.isArray(payload) ? payload : (payload.items || []);
    const total = Array.isArray(payload) ? rows.length : (payload.total ?? rows.length);
    $('#work-summary').textContent = total
      ? `共 ${fmt(total)} 条作品记录，当前显示 ${fmt(rows.length)} 条${total > rows.length ? '（可在上方切换显示条数）' : ''}。同名或版本有歧义时保留待核对状态。`
      : '没有符合条件的作品记录。';
    $('#work-rows').innerHTML = rows.length
      ? rows.map(w => `<tr>
          <td data-label="作品">${H(w.title)}</td>
          <td data-label="年份">${H(w.year || '—')}</td>
          <td data-label="角色数">${w.character_count ?? '—'}</td>
          <td data-label="收录状态"><span class="badge ${w.status === 'synced' ? 'blue' : w.status === 'needs_review' ? 'yellow' : ''}">${H(WORK_STATUS[w.status] || w.status)}</span></td>
          <td data-label="资料来源">${w.bangumi_id ? `<a href="https://bgm.tv/subject/${encodeURIComponent(w.bangumi_id)}" target="_blank" rel="noopener noreferrer">Bangumi ↗</a>` : '—'}</td>
          <td data-label="操作"><button type="button" class="text-button" data-work-characters="${H(w.title)}">查看角色</button></td>
        </tr>`).join('')
      : '<tr><td colspan="6" class="empty-cell">没有符合条件的作品记录。</td></tr>';
  } catch (e) {
    $('#work-summary').textContent = e.message;
    $('#work-rows').innerHTML = '<tr><td colspan="6" class="empty-cell">读取失败，请检查本地服务。</td></tr>';
  }
}
$('#work-rows').addEventListener('click', e => {
  const b = e.target.closest('[data-work-characters]');
  if (!b) return;
  $('#work-filter').value = b.dataset.workCharacters;
  $('#search').value = '';
  $('#attr-filter').value = '';
  setRecognized('');
  state.page = 1;
  navigate('characters');
});
$('#work-query').addEventListener('input', debounce(loadWorks));
$('#work-status').addEventListener('change', loadWorks);
$('#work-limit').addEventListener('change', e => { state.workLimit = Number(e.target.value) || 200; loadWorks(); });

/* ───────────────────────── 数据与模型 ───────────────────────── */

const QUALITY_STAGE_LABELS = {
  quality_collect: '数据采集',
  quality_clean: '数据清洗',
  quality_recover_pending_data: '恢复待处理数据',
  quality_extract: '特征提取',
  quality_select_features: '特征筛选',
  quality_train_gpu: 'GPU 训练',
  quality_build_and_validate: '构建与验证',
  quality_resume_validation: '继续验证',
  quality_gallery_ready: '图库就绪',
  quality_rounds_finished: '轮次完成',
  quality_upgrade_interrupted: '升级中断'
};

function renderTask(job, collection, target) {
  const box = $('#task-card');
  if (!job && !collection) {
    box.innerHTML = '<p class="small-text">当前没有后台建设任务记录。</p>';
    return;
  }
  const state_ = job?.state || collection?.state || '';
  const label = JOB_STATE[state_] || state_ || '未知';
  const cls = state_ === 'running' ? 'is-running' : state_ === 'failed' ? 'is-failed' : state_ === 'paused' ? 'is-paused' : 'is-idle';
  const images = Math.max(collection?.images || 0, job?.images || 0);
  const goal = job?.target_images ?? collection?.target_images ?? target ?? 0;
  const ratio = goal ? Math.min(100, (images / goal) * 100) : 0;
  box.innerHTML = `
    <div class="task-head"><span class="task-state ${cls}">${H(label)}</span><span class="task-stage">${H(QUALITY_STAGE_LABELS[job?.stage] || job?.stage || '—')}</span></div>
    <div class="coverage-bar" role="img" aria-label="采集进度 ${fmt(images)} / ${fmt(goal)}"><span class="coverage-fill" style="width:${ratio.toFixed(2)}%"></span></div>
    <p class="task-meta">已采集 ${fmt(images)} 张 / 预算上限 ${fmt(goal)} 张（${ratio.toFixed(2)}%）。<b>预算是上限，不是已完成量，也不代表所有角色都可识别。</b></p>
    ${job?.updated_at ? `<p class="task-meta">最近更新：${H(timeText(job.updated_at))}</p>` : ''}
    ${state_ === 'paused' ? '<p class="task-meta">任务处于暂停状态，已采集数量保留，可随时继续。</p>' : ''}
    ${state_ === 'finished_pass' && job?.target_reached === false ? '<p class="task-meta">本轮结束时未达到预算图片数。</p>' : ''}
    ${state_ === 'finished_pass' && job?.target_reached === true ? '<p class="task-meta">本轮已达到预算图片数。</p>' : ''}
    ${job && collection?.state ? `<p class="task-meta">采集记录状态：${H(JOB_STATE[collection.state] || collection.state)}</p>` : ''}
    ${job?.note ? `<p class="task-meta">${H(job.note)}</p>` : ''}
    ${job?.error ? `<p class="task-meta task-error">错误：${H(job.error)}</p>` : ''}
    <p class="task-meta">暂停与继续由 <code>暂停后台建设.cmd</code> / <code>继续完整建设.cmd</code> 控制，前端只读取状态。</p>`;
}

function renderRuntime(s) {
  const sha = s.feature_manifest_sha256 || '';
  const rows = [
    ['识别可用', s.recognition_ready ? '是' : '否（尚未建立图库索引）', ''],
    ['已训练角色模型', s.classifier_ready ? '可用' : '不可用或与当前图库版本不一致', ''],
    ['基础模型', s.models_ready ? '人物检测与 CCIP 已就绪' : '尚未安装', ''],
    ['推理环境', s.inference_provider || '—', ''],
    ['图库参考图', `${fmt(s.gallery_images)} 张`, ''],
    ['已关联标签角色', `${fmt(s.mapped_characters)} 位`, ''],
    ['图库版本', s.gallery_version || '—', ''],
    ['特征清单摘要', sha ? `${sha.slice(0, 12)}…` : '—', sha]
  ];
  $('#runtime-info').innerHTML = rows.map(([k, v, t]) => `<div class="runtime-row"><span>${H(k)}</span><b${t ? ` title="${H(t)}"` : ''}>${H(v)}</b></div>`).join('');
}

function renderEvaluation(ev, s) {
  if (!ev) {
    $('#evaluation-progress').textContent = '当前图库版本还没有独立评估报告；不展示未经测试的准确率。';
    return;
  }
  const parts = [
    `独立测试集：${fmt(ev.queries)} 张查询 / ${fmt(ev.classes)} 位角色`,
    `Top-1 ${pct(ev.top1)}`,
    `Top-5 ${pct(ev.top5)}`
  ];
  if (Number.isFinite(ev.macro_f1)) parts.push(`宏平均 F1 ${pct(ev.macro_f1)}`);
  const scope = [];
  if (ev.split) scope.push(`划分 ${ev.split}`);
  if (ev.method) scope.push(`方式 ${ev.method === 'classifier' ? '已训练角色模型' : '视觉相似检索'}`);
  if (Number.isFinite(ev.gallery_characters)) scope.push(`报告图库 ${fmt(ev.gallery_characters)} 位角色 / ${fmt(ev.gallery_images)} 张参考图`);
  if (ev.gallery_version) scope.push(`图库版本 ${ev.gallery_version}`);
  const stale = Boolean(s?.gallery_version && ev.gallery_version && s.gallery_version !== ev.gallery_version);
  const openSet = ev.open_set_evaluation
    ? (ev.open_set_evaluation === 'not_available_without_separate_unknown_character_queries'
      ? '这份报告注明没有独立的未知角色查询，因此报告本身不含开放集结论'
      : ev.open_set_evaluation)
    : '';
  $('#evaluation-progress').innerHTML = `${H(parts.join('，'))}。`
    + (scope.length ? `<br><span class="eval-scope">${H(scope.join(' · '))}</span>` : '')
    + `<br><b>只代表这份报告所评估的小规模子集，不能外推为全库识别准确率。</b>`
    + (ev.unrepresented_query_characters?.length ? ` 有 ${fmt(ev.unrepresented_query_characters.length)} 位查询角色不在图库中。` : '')
    + (stale ? '<br><b class="eval-stale">报告的图库版本与当前发布版本不同，仅供历史参考。</b>' : '')
    + (openSet ? `<br>开放集评估：${H(openSet)}。` : '')
    + (ev.caveat ? `<br><span class="eval-caveat">报告原文备注：${H(ev.caveat)}</span>` : '');
}

function renderUnknownEvaluation(u, s) {
  const box = $('#unknown-evaluation');
  if (!box) return;
  if (!u) {
    // 后端在报告与当前图库版本不一致时返回 null；下一版发布后会重新评估。
    box.innerHTML = '<p class="small-text">当前版本尚无可用的未知角色报告。报告只在与当前图库版本一致时展示，下一版图库发布后会重新评估；这不代表项目没有未知角色测试数据。</p>';
    return;
  }
  const countText = v => (v == null || !Number.isFinite(Number(v))) ? '—' : fmt(v);
  const stale = Boolean(s?.gallery_version && u.gallery_version && s.gallery_version !== u.gallery_version);
  const rows = [
    ['样本量', `${countText(u.queries)} 张库外单人图`],
    ['库外身份数', `${countText(u.unknown_identities)} 位角色`],
    ['视觉相似检索误接受率', pct(u.gallery_false_accept_rate)],
    ['已训练模型误接受率', pct(u.classifier_false_accept_rate)],
    ['所属图库版本', u.gallery_version || '—']
  ];
  const usage = [];
  if (u.used_for_training === false) usage.push('未用于训练');
  if (u.used_for_threshold_selection === false) usage.push('未用于挑选判定阈值');
  box.innerHTML = `
    <div class="runtime-info">${rows.map(([k, v]) => `<div class="runtime-row"><span>${H(k)}</span><b>${H(v)}</b></div>`).join('')}</div>
    <p class="task-meta">误接受率指库外角色图片被判定为已知角色的比例。${usage.length ? `这批图片${H(usage.join('，'))}。` : ''}</p>
    <p class="task-meta"><b>仅小样本探测，不能外推为全库开放集表现；全库开放集尚未验证。</b></p>
    ${stale ? '<p class="task-meta task-error">报告的图库版本与当前发布版本不同，仅供历史参考。</p>' : ''}
    ${u.caveat ? `<p class="task-meta"><span class="eval-caveat">报告原文备注：${H(u.caveat)}</span></p>` : ''}`;
}

function renderSampleQuality(s){
  const host=document.getElementById('coverage');
  document.getElementById('sample-quality')?.remove();
  if(!host)return;
  const q=s?.sample_quality,p=s?.sample_quality_progress,parts=[];
  const has=v=>v!=null;
  if(has(q?.min_train_groups))parts.push(`最低${q.min_train_groups}组`);
  if(has(q?.target_train_groups))parts.push(`目标${q.target_train_groups}组`);
  if(has(q?.min_actual_train_groups))parts.push(`实际最低${q.min_actual_train_groups}组`);
  if(has(q?.admitted_characters))parts.push(`入库角色${q.admitted_characters}`);
  if(has(q?.target_reached_characters))parts.push(`达到${q.target_train_groups??'目标'}组角色${fmt(q.target_reached_characters)}位`);
  const series=Object.entries(p?.priority_series||{}).slice(0,3);
  if(!parts.length&&!series.length)return;
  const el=document.createElement('div');
  el.id='sample-quality';
  if(parts.length){
    const formal=document.createElement('p');
    formal.className='small-text';
    formal.textContent=`正式图库样本质量 · ${parts.join('；')}`;
    el.appendChild(formal);
  }
  if(series.length){
    const recent=document.createElement('section');
    recent.className='series-health';
    recent.innerHTML='<h3>三个系列的补图进度</h3><p>按最近一次清洗结果统计，正式识别人数以发布后的图库为准。</p><div class="trio-grid">'+series.map(([name,v])=>{
      const example=[...castMap.values()].find(i=>i.series===name);
      return `<article>${example?image(example.image,example.name):''}<div><strong>${H(name)}</strong>
       <span>清洗达标 <b>${fmt(v.qualified_characters)}</b> / ${fmt(v.catalog_characters)} 位</span>
       <span>其中 ${fmt(v.at_target)} 位达到 ${fmt(p.target_train_groups||q?.target_train_groups)} 组</span></div></article>`
    }).join('')+'</div>';
    el.appendChild(recent);
  }
  host.appendChild(el);
}

async function loadStatus(show = false) {
  try {
    const s = await api('/api/status');
    state.status = s;
    $('#method-wrap').hidden = !s.classifier_ready;
    if (!s.classifier_ready && $('#method').value === 'classifier') $('#method').value = 'gallery';
    const guideTarget = $('#guide-target');
    if (guideTarget) guideTarget.textContent = fmt(s.target_images);
    const pill = $('#scope-pill');
    pill.hidden = false;
    $('#scope-pill-text').textContent = s.recognition_ready
      ? `可识别 ${fmt(s.gallery_characters)} 位角色`
      : '识别图库尚未建立';
    $('#scope-note').textContent = s.recognition_ready
      ? `当前识别图库覆盖 ${fmt(s.gallery_characters)} 位角色；资料库共建档 ${fmt(s.characters)} 位，两者不是同一个数字。`
      : '识别图库尚未建立，当前只能使用文字检索。';
    if (!show) return;

    const target = s.target_images || 0;
    const collection = s.collection || {};
    $('#stats').innerHTML = [
      ['已建档角色', s.characters, '资料库中的人物记录，含主角与配角'],
      ['图库可识别角色', s.gallery_characters, '当前模型真正能检索的角色数'],
      ['图库训练参考图', s.gallery_images, '索引中的图片数，仅来自训练划分'],
      ['已采集图片', collection.images || 0, `原始图数量，预算上限 ${fmt(target)} 张`]
    ].map(([label, n, note]) => `<div class="stat"><strong>${fmt(n)}</strong><span>${H(label)}</span><small>${H(note)}</small></div>`).join('');

    const coverage = $('#coverage');
    if (s.characters > 0) {
      const ratio = Math.min(100, (s.gallery_characters / s.characters) * 100);
      coverage.hidden = false;
      coverage.innerHTML = `<div class="coverage-head"><b>识别覆盖</b><span>${fmt(s.gallery_characters)} / ${fmt(s.characters)} 位建档角色（${ratio.toFixed(2)}%）</span></div>
        <div class="coverage-bar" role="img" aria-label="识别覆盖 ${fmt(s.gallery_characters)} / ${fmt(s.characters)}"><span class="coverage-fill" style="width:${ratio.toFixed(2)}%"></span></div>
        <p class="small-text">覆盖比例只说明有多少角色进入了索引，不代表这些角色的识别准确率。图片不足的角色保留资料与百科入口。</p>`;
    } else {
      coverage.hidden = true;
    }

    renderSampleQuality(s);
    $('#catalog-progress').textContent = `${fmt(s.characters)} 位角色 / ${fmt(s.synced_works)} 条已同步作品，${fmt(s.review_works)} 条待核对版本，作品记录共 ${fmt(s.works)} 条。`;
    $('#collection-progress').textContent = `${fmt(s.mapped_characters)} 位角色已关联图片标签；已采集 ${fmt(collection.images || 0)} 张，涉及 ${fmt(collection.characters_with_images || 0)} 位角色。`;
    $('#model-progress').textContent = `${s.models_ready ? '人物检测与 CCIP 模型已就绪' : '模型尚未安装'}；图库索引 ${fmt(s.gallery_images)} 张参考图，覆盖 ${fmt(s.gallery_characters)} 位角色。`;
    renderEvaluation(s.evaluation, s);
    renderUnknownEvaluation(s.unknown_evaluation, s);
    renderTask(s.job, collection, target);
    renderRuntime(s);

    try {
      const events = await api('/api/events');
      $('#events').innerHTML = events.length
        ? events.map(e => `<div class="event" data-event-id="${H(e.id ?? '')}"><time>${H(timeText(e.created_at))}</time><span class="event-kind">${H(e.kind)}</span><span>${H(e.message)}</span></div>`).join('')
        : '<p class="small-text">暂无处理记录。</p>';
    } catch {
      $('#events').innerHTML = '<p class="small-text">暂时无法读取处理记录。</p>';
    }
  } catch (e) {
    if (show) {
      $('#stats').innerHTML = `<div class="stat stat-error"><strong>—</strong><span>状态读取失败</span><small>${H(e.message)}</small></div>`;
      notify(e.message);
    }
  }
}
$('#refresh-status').addEventListener('click', () => loadStatus(true));
setInterval(() => { if (location.hash === '#data' && $('#auto-refresh').checked) loadStatus(true); }, 30000);

/* ───────────────────────── 样例 ───────────────────────── */

// Album interaction primitives by WorkBuddy MiniMax-M4, integrated with local character IDs.
import {pickSix,popToggle} from './album.js?v=1';
const castMap = new Map();
const icon = name => `<svg class="ico" aria-hidden="true"><use href="#i-${name}"/></svg>`;
popToggle($('#skin'),$('#pal'));
const coverKey='animelens-campus-cover';
function setCover(album){
 $('.sky').classList.toggle('campus',!album);
 const control=$('#change-cover');
 control.textContent=album?'切换到校园':'切换到相册';
 control.setAttribute('aria-pressed',String(album));
}
try{setCover(localStorage.getItem(coverKey)==='album')}catch{setCover(false)}
$('.campus-art').addEventListener('error',()=>setCover(true));
$('#change-cover').onclick=()=>{
 const album=$('.sky').classList.contains('campus');
 setCover(album);
 try{localStorage.setItem(coverKey,album?'album':'campus')}catch{}
};
popToggle($('#tune'),$('#pref'));
const info = $('#mascot-card');
for(const trigger of [$('#about'),$('.main-shot')])trigger.addEventListener('click',()=>info.showModal());
$('.close',info).onclick=()=>info.close();
$('.primary',info).onclick=()=>{
  info.close();navigate('recognize');setInputTab(true);
  setTimeout(()=>$('#description').focus(),50);
};
info.addEventListener('click',e=>{if(e.target===info&&e.target.getBoundingClientRect().top>e.clientY)info.close()});
const favKey='animelens-favorites-v1';
let saved=new Set();
try { const list=JSON.parse(localStorage.getItem(favKey)||'[]'); if(Array.isArray(list))saved=new Set(list.map(String)); } catch {}
let currentSeries='',pickOffset=0,sampleOffset=0,expanded=false;
function renderPicks(){
  const list = [...castMap.values()].filter(i=>i.series);
  const pool = currentSeries==='stars'?list.filter(i=>saved.has(i.id)):list;
  const series=currentSeries==='stars'?'':currentSeries;
  const matching=pool.filter(i=>!series||i.series===series);
  const expand=$('#expand-cast');
  expand.hidden=!currentSeries||matching.length<=6;
  if(expand.hidden)expanded=false;
  expand.setAttribute('aria-expanded',String(expanded));
  expand.textContent=expanded?'收起角色列表':`展开全部 ${matching.length} 位角色`;
  const picks=expanded?matching:pickSix(matching,'',pickOffset);
  $('#shuffle-picks').hidden=expanded||matching.length<=6;
  $('#series-tabs').innerHTML = [['','推荐'],['高达系列','高达'],['物语系列','物语'],['型月系列','型月'],['stars',icon('heart')+'收藏']].map(([v,t])=>
    `<button data-series="${v}" aria-pressed="${currentSeries===v}">${t}</button>`).join('');
  $('#pick-row').innerHTML=picks.map(i=>`<article class="cast-card">
     <button data-character="${H(i.id)}" aria-label="查看${H(i.name)}的档案">
       <span class="cover">${image(i.image,i.name)}</span>
       <strong>${H(i.name)}</strong><small>${H(i.work)}</small>
     </button>
     <button class="fav" data-fav="${H(i.id)}" aria-pressed="${saved.has(i.id)}" aria-label="收藏${H(i.name)}" title="${saved.has(i.id)?'取消收藏':'收藏角色'}">${icon('heart')}</button>
    </article>`).join('')||'<p class="none-yet">点击精选卡片上的爱心，收藏喜欢的角色。</p>';
}
$('#series-tabs').onclick=e=>{
 const b=e.target.closest('button');if(!b)return;
 currentSeries=b.dataset.series;expanded=false;pickOffset=0;renderPicks();
 $('#series-tabs [aria-pressed="true"]').focus({preventScroll:true});
};
$('#expand-cast').onclick=()=>{
 expanded=!expanded;
 renderPicks();
 if(!expanded)$('#picks').scrollIntoView({block:'start'});
};
$('#shuffle-picks').onclick=()=>{pickOffset+=6;renderPicks()};
$('#pick-row').onclick=e=>{
 const b=e.target.closest('[data-fav]');if(!b)return;
 const id=b.dataset.fav;
 if(saved.has(id)) saved.delete(id);else saved.add(id);
 try{localStorage.setItem(favKey, JSON.stringify([...saved]))}catch{notify('仅本次访问保留收藏')}
 if(currentSeries==='stars'){pickOffset=0;renderPicks()}else{
 b.setAttribute('aria-pressed',String(saved.has(id)));b.title=saved.has(id)?'取消收藏':'收藏角色'}
};
function showSamples(){
 const samples=['275','111918','10596','706','1227','pair','48','1667','20533','100','1','3215','855','4546','710','711','3214','pair'];
 const batch=samples.slice(sampleOffset,sampleOffset+6);
 $('#examples').innerHTML=batch.map(id=>{
   const item=castMap.get(id), name=item?.name||'泉此方和柊镜',src=item?.image||'/static/assets/cast/pair.jpg';
   return `<button class="try-pic" data-example="${id}" aria-label="识别${H(name)}" title="${H(name)} · 点击识别"><img src="${H(src)}" alt="${H(name)}">${id==='pair'?'<span>双人</span>':''}</button>`;
 }).join('');
}
$('#shuffle-ex').onclick=()=>{sampleOffset=(sampleOffset+6)%18;showSamples()};
$('#examples').addEventListener('click',async e=>{
 const btn=e.target.closest('[data-example]');if(!btn||state.busy)return;
 const img=$('img',btn);
 try{
 const r=await fetch(img.src);if(!r.ok)throw new Error('样例图片读取失败');
 const blob=await r.blob();if(state.busy)return;
 if(btn.dataset.example==='pair')$('#multi').checked=true;
 selectFile(new File([blob],img.alt+'.jpg',{type:blob.type}));
 await recognize();
 }catch(e){notify(e.message)}
});
async function loadExamples(){
 try{
 const list=await api('/static/assets/cast/cast.json?v=4');
 list.forEach(i=>castMap.set(String(i.id),i));
 showSamples();renderPicks();
 if(document.body.dataset.view==="data" && state.status) renderSampleQuality(state.status);
 }catch{ $('#examples').textContent='样例暂不可用，请直接上传图片。';$('#picks').hidden=true; }
}


async function init() {
  route();
  loadStatus();
  loadExamples();
  const [attrs, works] = await Promise.allSettled([api('/api/attributes'), api('/api/works')]);
  if (attrs.status === 'fulfilled') attrs.value.forEach(v => { $('#attr-filter').add(new Option(v, v)); });
  if (works.status === 'fulfilled') $('#work-options').innerHTML = works.value.map(w => `<option value="${H(w.title)}"></option>`).join('');
}
setInterval(()=>{
 if(!document.hidden && document.body.dataset.view==='data' && state.status?.job?.state==='running')loadStatus(true);
},60000);
window.addEventListener('pagehide', () => { if (state.objectURL) URL.revokeObjectURL(state.objectURL); });
init().catch(e => notify(e.message));
