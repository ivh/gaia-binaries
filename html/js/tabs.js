// Buttons #opentabs and #randtabs: open stars of the selection in new tabs.

// sorted, selection: functions giving the current row numbers; sid: row number -> source_id; saveNav(ids): store the list for ‹ ›, without ids the whole table.
// Returns the function to call when the table has changed.
export function initTabs({ sorted, selection, sid, saveNav }) {
  const next = document.getElementById("opentabs");
  let pos = 0;

  function label() {
    const n = sorted().length;
    next.textContent = pos < n ? `open ${pos + 1}–${Math.min(pos + 10, n)} in tabs` : "all opened";
    next.disabled = pos >= n;
  }

  function open(ids, navIds) {
    saveNav(navIds);   // new tabs inherit sessionStorage, so ‹ › work there
    let opened = 0;
    for (const id of ids) {
      if (!window.open(`source.html?id=${id}`, "_blank")) break;   // pop-up blocker
      opened++;
    }
    if (opened < ids.length)
      alert(`The browser blocked ${ids.length - opened} of ${ids.length} tabs. Allow pop-ups for this site and click again.`);
    return opened;
  }

  next.onclick = () => {
    const ids = sorted().slice(pos, pos + 10).map(sid);
    if (!ids.length) return;
    pos += open(ids); label();
  };
  document.getElementById("randtabs").onclick = () => {
    // partial Fisher-Yates: 10 distinct, uniform over the selection
    const a = Array.from(selection()), k = Math.min(10, a.length);
    for (let i = 0; i < k; i++) {
      const j = i + Math.floor(Math.random() * (a.length - i));
      [a[i], a[j]] = [a[j], a[i]];
    }
    const ids = a.slice(0, k).map(sid);
    if (ids.length) open(ids, ids);
  };
  return () => { pos = 0; label(); };
}
