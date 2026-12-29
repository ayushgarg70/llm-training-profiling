(() => {
  const query = document.getElementById('runfilter');
  const count = document.getElementById('runcount');
  count.setAttribute('aria-live', 'polite');
  const rows = Array.from(document.querySelectorAll('table.runs tbody tr'),
    row => [row, row.cells[2].textContent.toLowerCase(), Array.from(row.cells, c => c.textContent).join(' ').toLowerCase()]);
  query.addEventListener('input', () => {
    const words = query.value.trim().toLowerCase().split(/\s+/);
    let visible = 0;
    for (const [row, test, text] of rows) {
      row.hidden = !words.every(word => /^t(?:10|\d)$/.test(word)
        ? test === word || test.startsWith(word + '-') : text.includes(word));
      if (!row.hidden) visible++;
    }
    count.textContent = visible + ' of ' + rows.length + ' runs';
  });
  function reveal() {
    const target = document.getElementById(location.hash.slice(1));
    if (target?.matches('details.app')) {
      target.open = true;
      requestAnimationFrame(() => target.scrollIntoView({block:'start'}));
    }
  }
  window.addEventListener('hashchange', reveal);
  document.addEventListener('click', event => {
    const link = event.target.closest('a');
    if (link && link.hash === location.hash) reveal();
  });
  reveal();
  const nav = document.querySelector('nav.toc');
  function locate() {
    if (innerWidth <= 900) return;
    const link = nav.querySelector('a.on');
    if (!link) return;
    const box = link.getBoundingClientRect();
    if (box.top < 15 || box.bottom > innerHeight - 15)
      nav.scrollTop += box.top - nav.clientHeight / 2;
  }
  new MutationObserver(locate).observe(nav, {subtree:true, attributes:true, attributeFilter:['aria-current']});
  locate();
})();
