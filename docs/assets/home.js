(() => {
  const one = selector => document.querySelector(selector);
  const all = selector => [...document.querySelectorAll(selector)];

  // Keep bookmarks to earlier homepages and the original paper working.
  const paperSections = ['abstract','stack','loop','operators','results','training','transfer','bibtex','project-video'];
  const previousSections = {
    system:'approach', evidence:'research', resources:'research', challenge:'rewardbench', news:'latest',
    'meta-model-resources':'meta-model', 'agent-harness-resources':'agent-harness',
    'discovery-harness-resources':'discovery-harness'
  };
  function routeSection() {
    const replacement = previousSections[location.hash.slice(1)];
    if (typeof replacement === 'string') {
      history.replaceState(null,'','#' + replacement);
      document.getElementById(replacement).scrollIntoView({behavior:'instant'});
      return;
    }
    if (paperSections.includes(location.hash.slice(1))) {
      location.replace('frontis-ma1.html' + location.hash);
    }
  }
  routeSection();
  window.addEventListener('hashchange',routeSection);

  const menu = one('.menu');
  const nav = one('#navigation');
  function setMenu(open) {
    nav.classList.toggle('open',open);
    menu.setAttribute('aria-expanded',String(open));
    menu.setAttribute('aria-label',open ? 'Close menu' : 'Open menu');
  }
  menu.addEventListener('click',() => {
    setMenu(!nav.classList.contains('open'));
    if (nav.classList.contains('open')) nav.querySelector('a').focus({preventScroll:true});
  });
  document.addEventListener('click',event => {
    if (!menu.contains(event.target)) setMenu(false);
  });
  document.addEventListener('keydown',event => {
    if (event.key==='Escape' && nav.classList.contains('open')) {
      setMenu(false);
      menu.focus();
    }
  });
  document.addEventListener('focusin', event => {
    if (!event.target.closest('.nav')) setMenu(false);
  });

  const links = all('nav a');
  const sections = links.map(link => one(link.hash));
  function markSection() {
    const top = window.innerHeight * .32;
    const atEnd = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
    let index = 0;
    sections.forEach((section,i) => {
      if (section.getBoundingClientRect().top <= top || atEnd) index = i;
    });
    links.forEach((link,i) => {
      if (i === index) link.setAttribute('aria-current','location');
      else link.removeAttribute('aria-current');
    });
  }
  markSection();
  window.addEventListener('scroll',markSection,{passive:true});
  window.addEventListener('resize',markSection);

  // No automatic advance. The newest headline is first in the markup.
  const ticker = one('.ticker');
  const headlines = all('.headlines a');
  let shown = 0;
  function showHeadline(delta) {
    const moveFocus = headlines[shown] === document.activeElement;
    headlines[shown].hidden = true;
    shown = (shown + delta + headlines.length) % headlines.length;
    const next = headlines[shown];
    next.hidden = false;
    if (moveFocus) next.focus({preventScroll:true});
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
      next.querySelector('span').animate([{opacity:0,transform:'translateX(' + (12*delta) + 'px)'}, {opacity:1,transform:'none'}],{duration:240,easing:'ease-out'});
    }
  }
  one('#prev').addEventListener('click', () => showHeadline(-1));
  one('#next').addEventListener('click', () => showHeadline(1));
  ticker.addEventListener('keydown', event => {
    if (event.altKey || event.metaKey || event.ctrlKey) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      showHeadline(event.key === 'ArrowRight' ? 1 : -1);
    }
  });

  const viewer = one('#figure-viewer');
  const viewport = one('#figure-scroll');
  const zoom = one('#figure-zoom');
  function setZoom(enlarged, x = .5, y = .5) {
    viewport.classList.toggle('zoomed', enlarged);
    zoom.textContent = enlarged ? 'Fit to view' : 'Zoom in';
    if (enlarged) {
      viewport.scrollLeft = x * viewport.scrollWidth - viewport.clientWidth / 2;
      viewport.scrollTop = y * viewport.scrollHeight - viewport.clientHeight / 2;
      viewport.focus({preventScroll:true});
    }
  }
  for (const figure of all('.project-figure')) {
    figure.addEventListener('click', () => {
      const image = figure.querySelector('img');
      if (!viewer.showModal) {
        location.href = image.src;
        return;
      }
      one('#figure-title').textContent = figure.closest('.project').querySelector('h4').textContent.trim();
      const original = new Image();
      original.alt = image.alt;
      original.src = image.src;
      viewport.replaceChildren(original);
      setZoom(false);
      viewer.showModal();
    });
  }
  zoom.addEventListener('click', () => setZoom(!viewport.classList.contains('zoomed')));
  viewport.addEventListener('click', event => {
    if (event.target.tagName !== 'IMG') return;
    const rect = event.target.getBoundingClientRect();
    setZoom(!viewport.classList.contains('zoomed'), (event.clientX - rect.left) / rect.width, (event.clientY - rect.top) / rect.height);
  });
  one('#figure-close').addEventListener('click', () => viewer.close());
  viewer.addEventListener('click', event => {
    if (event.target === viewer) viewer.close();
  });

  // Four vector studies for the equation. Only narrow highlights move.
  function illustrate(term, draw) {
    let shapes = '';
    const path = (d, opacity=1, width=1, ink='currentColor') => {
      shapes += '<path d="'+d+'" opacity="'+opacity+'" stroke-width="'+width+'" stroke="'+ink+'"/>';
    };
    const signal = (d, delay=0, ink='currentColor') => {
      shapes += '<path class="signal" pathLength="100" d="'+d+'" style="animation-delay:-'+delay+'s;color:'+ink+'" stroke="currentColor"/>';
    };
    const node = (x,y,r=2,ink='currentColor') => {
      shapes += '<circle class="spark" cx="'+x+'" cy="'+y+'" r="'+r+'" stroke="none" fill="'+ink+'"/>';
    };
    draw(path, signal, node);
    // Repeat the equation symbols in the matching research groups.
    for (const label of all(`.term.${term}, .research-group.${term} h3`)) {
      label.insertAdjacentHTML('afterbegin','<svg viewBox="0 0 160 110" aria-hidden="true">'+shapes+'</svg>');
    }
  }
  illustrate('agent', (path,signal,node) => {
    // Three folded ribbons echo the outline of the OpenRSI mark.
    for (let i=0;i<3;i++) {
      const angle = i * 2 * Math.PI / 3;
      const project = (x,y) => (80+x*Math.cos(angle)-y*Math.sin(angle)).toFixed(2)+' '+(61+x*Math.sin(angle)+y*Math.cos(angle)).toFixed(2);
      const color = ['#ff9464','#44e8ed','#eef8ff'][i];
      for (let j=0;j<11;j++) {
        const d='M'+project(-44,19-j*.6)+' Q'+project(-17,-34+j*.25)+' '+project(-4+j*1.3,-48+j*.3)+' L'+project(18+j*1.5,-6+j*.6);
        path(d,.35+j*.055,.85,color);
        if (j===10) signal(d,i*1.5,color);
      }
      node(...project(-4,-48).split(' '),2.6,color);
    }
  });
  illustrate('model', (path,signal,node) => {
    for(let i=0;i<24;i++) {
      const t = i*Math.PI/12;
      const x = Math.cos(t)*40, y = Math.sin(t)*40;
      const d = 'M'+(80+x)+' '+(55+y)+' Q'+(80-y*1.15)+' '+(55+x*1.15)+' '+(80-x)+' '+(55-y);
      path(d,.6,.85);
      if(i%4===0) node(80+x,55+y,2);
      if(i%6===0) signal(d,i*.28);
    }
    path('M80 15a40 40 0 1 1 0 80a40 40 0 1 1 0-80',.86);
    node(80,55,4);
  });
  illustrate('harness', (path,signal,node) => {
    for(let i=0;i<3;i++) {
      const y = 72-i*18;
      const outline = 'M29 '+y+'l51 -23 51 23 -51 23Z';
      for(let j=1;j<9;j++) {
        const x = 29+j*5.1;
        path('M'+x+' '+(y-j*2.3)+'l51 23 M'+x+' '+(y+j*2.3)+'l51 -23',.26,.7);
      }
      path(outline,.9,1.3);
      signal(outline,i*1.45);
      node(29,y); node(131,y);
    }
  });
  illustrate('discovery', (path,signal,node) => {
    for(let i=-5;i<=5;i++) {
      const y=55+i*8.4;
      const x=137-Math.abs(i)*2;
      const branch='M24 55C73 55 66 '+y+' '+x+' '+y;
      path(branch,.42,1.2);
      if (i%3===0) signal(branch,(i+3)*.45);
      node(x,y,i===-3?3.8:1.85,i===-3?'white':'currentColor');
    }
    path('M24 55C73 55 66 29.8 131 29.8',1,1.55);
    node(24,55,4); node(67,46,2.5); node(79,77,2.5);
  });

})();
