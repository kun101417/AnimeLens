export function pickSix(items, series, offset) {
  const seen = new Set();
  const list = items.filter(item => !series || item.series === series).filter(item => !seen.has(item.id) && seen.add(item.id));
  if (!list.length) return [];
  const start = ((Math.trunc(Number(offset) || 0) % list.length) + list.length) % list.length;
  return Array.from({ length: Math.min(6, list.length) }, (_, i) => list[(start + i) % list.length]);
}
export function popToggle(btn, panel) {
  const close = restore => (panel.hidden = true, btn.setAttribute("aria-expanded", "false"), restore && btn.focus());
  btn.addEventListener("click", () => {
    panel.hidden = !panel.hidden;
    btn.setAttribute("aria-expanded", String(!panel.hidden));
  });
  document.addEventListener("click", e => {
    if (!panel.hidden && !btn.contains(e.target) && !panel.contains(e.target)) close(false);
  });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && !panel.hidden) close(true);
  });
}