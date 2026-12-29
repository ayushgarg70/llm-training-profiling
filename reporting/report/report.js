(() => {
  const root = document.documentElement;
  const theme = document.querySelector('#theme');
  const contents = document.querySelector('#contents');
  const links = document.querySelector('#links');
  const list = [...links.querySelectorAll('a')];
  const targets = list.map(a => document.getElementById(a.hash.slice(1)));
  const mobile = matchMedia('(max-width: 900px)');
  const dark = matchMedia('(prefers-color-scheme: dark)');
  const isDark = () => root.dataset.theme ? root.dataset.theme === 'dark' : dark.matches;
  function themeLabel() {
    theme.textContent = isDark() ? 'Light' : 'Dark';
    theme.setAttribute('aria-label', 'Use ' + theme.textContent.toLowerCase() + ' theme');
  }
  theme.onclick = () => {
    root.dataset.theme = isDark() ? 'light' : 'dark';
    try { localStorage.setItem('training-report-theme', root.dataset.theme); } catch {}
    themeLabel();
  };
  dark.addEventListener('change', themeLabel);
  themeLabel();
  theme.hidden = false;
  function menu(open) {
    links.hidden = mobile.matches && !open;
    contents.hidden = !mobile.matches;
    contents.setAttribute('aria-expanded', String(open));
  }
  contents.onclick = () => menu(links.hidden);
  mobile.addEventListener('change', () => menu(false));
  links.addEventListener('click', e => { if (e.target.closest('a')) menu(false); });
  menu(false);
  root.classList.add('js');
  let current = -1;
  function locate() {
    let index = 0;
    for (const [i, element] of targets.entries()) {
      if (element.getBoundingClientRect().top <= (mobile.matches ? 108 : 84)) index = i;
    }
    if (scrollY > 0 && scrollY + innerHeight >= root.scrollHeight - 3) index = list.length - 1;
    if (index === current) return;
    current = index;
    list.forEach((a, i) => {
      a.classList.toggle('on', i === index);
      if (i === index) a.setAttribute('aria-current','location');
      else a.removeAttribute('aria-current');
    });
  }
  const tip = document.querySelector('#tip');
  function clear() { tip.style.display = 'none'; }
  function show(e) {
    const mark = e.target.closest('[data-tip]');
    if (!mark) return clear();
    const [label, ...lines] = mark.dataset.tip.split('\n');
    const heading = document.createElement('b');
    heading.textContent = label;
    tip.replaceChildren(heading, lines.join('\n'));
    tip.style.display = 'block';
    const x = Math.max(8, Math.min(innerWidth - tip.offsetWidth - 8, e.clientX + 14));
    const y = e.clientY > tip.offsetHeight + 24 ? e.clientY - tip.offsetHeight - 16 : e.clientY + 20;
    tip.style.left = x + 'px';
    tip.style.top = y + 'px';
  }
  document.addEventListener('pointermove', e => { if (e.pointerType === 'mouse') show(e); });
  document.addEventListener('pointerdown', e => {
    if (e.pointerType !== 'mouse') show(e);
    if (!e.target.closest('.toc')) menu(false);
  });
  document.addEventListener('pointerleave', e => { if (e.pointerType === 'mouse') clear(); });
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      clear();
      if (mobile.matches && !links.hidden) { menu(false); contents.focus(); }
    }
  });
  addEventListener('scroll', () => { clear(); locate(); }, {passive: true});
  addEventListener('resize', () => { clear(); locate(); });
  document.addEventListener('toggle', locate, true);
  locate();
})();
