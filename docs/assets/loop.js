// Three lobes trace the search, evaluation and learning cycle.
// Keep the fine strands on a static layer. Only the traveling signals need repainting.
(() => {
  const canvas = document.querySelector('#knot');
  const ctx = canvas.getContext('2d');
  const motion = document.querySelector('#motion');
  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  const {PI, sin, cos} = Math, tau = PI * 2;
  const layer = document.createElement('canvas');
  const g = layer.getContext('2d');
  let seed = 847;
  function random() {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  // The ribbon twists independently of its path, narrowing into three asymmetric folds.
  function point(t, angle, radius) {
    const u = t + .19;
    const v = t * 2 + .19;
    const x = 77 * (sin(u) + 2 * sin(v));
    const y = 67 * (cos(u) - 2 * cos(v));
    const dx = 77 * (cos(u) + 4 * cos(v));
    const dy = -67 * (sin(u) + 4 * sin(v));
    const norm = Math.hypot(dx,dy);
    const a = angle + t * 3 + .65 * sin(3 * t);
    const w = radius * (46 + 15 * sin(3 * t + .6));
    const across = w * cos(a), depth = w * sin(a);
    return {
      x: 359 + x - dy / norm * across + .16 * depth,
      y: 316 + y + dx / norm * across + .22 * depth,
      z: 100 * sin(3 * t) + depth
    };
  }
  const palette = [
    [0, 0,161,178], [.115, 0,204,216], [.21, 0,124,145],
    [.30, 4,46,57], [.365, 18,46,55], [.42, 240,102,43],
    [.47, 255,100,31], [.57, 255,136,67], [.62, 39,59,63],
    [.70, 9,45,56], [.77, 0,157,179], [.9, 0,198,215], [1, 0,161,178]
  ];
  function color(t, light=1) {
    const p = (t / tau + 1) % 1;
    const n = palette.findIndex(row => row[0] > p);
    const a = palette[n-1], b = palette[n];
    const f = (p - a[0]) / (b[0] - a[0]);
    return 'rgb(' + [1,2,3].map(k => Math.round((a[k]*(1-f) + b[k]*f)*light)).join(',') + ')';
  }
  const dot = (c,x,y,r) => {
    c.beginPath();
    c.arc(x,y,r,0,tau);
    c.fill();
  };
  // Paint short sections from back to front so the strands weave over each other.
  function drawLoop() {
    seed = 7337;
    const rows = Array.from({length: 240}, (_,i) => i);
    const dt = tau / rows.length;
    rows.sort((a,b) => sin(3*(a+.5)*dt) - sin(3*(b+.5)*dt));
    const threads = Array.from({length: 92}, (_,i) => ({
      angle: i * tau / 92,
      radius: i % 5 ? 1 : .63 + .27 * random(),
      width: i % 11 ? .58 : 1.2,
      light: .78 + .5 * random()
    }));
    for (const i of rows) {
      const t = i * dt;
      const start = point(t,0,0);
      const end = point(t+dt,0,0);
      g.globalAlpha = .94;
      g.lineWidth = 1.78 * (46 + 15 * sin(3*t+.6));
      g.strokeStyle = '#fff';
      g.beginPath();
      g.moveTo(start.x, start.y);
      g.lineTo(end.x,end.y);
      g.stroke();
      for (const thread of threads) {
        const {angle,radius} = thread;
        const a = point(t,angle,radius);
        const b = point(t+dt*1.06,angle,radius);
        g.globalAlpha = a.z > start.z ? .74 : .17;
        g.lineWidth = thread.width;
        g.strokeStyle = color(t + .06*cos(angle),thread.light);
        g.beginPath();
        g.moveTo(a.x,a.y);
        g.lineTo(b.x,b.y);
        g.stroke();
      }
      for(let j=0; j<80; j++) {
        const theta = t + dt*random();
        const a = random()*tau;
        const halo = j < 19;
        const r = halo ? 1.06 + .86*random()**2 : .5 + .55*Math.sqrt(random());
        const p = point(theta,a,r);
        g.fillStyle = color(theta + .05*sin(a), .74 + .52*random());
        g.globalAlpha = (.2 + random()*.8) * (halo ? .64 : 1);
        dot(g,p.x,p.y, .35 + 1.25*random()**3);
      }
    }
    g.globalAlpha = 1;
  }
  const particles = Array.from({length: 152}, (_,i) => ({
    offset: random(), speed: .026 + .023*random(), angle: random()*tau,
    radius: 1.03 + .3*random(), size: i%13 ? 1.3 : 3.6
  }));
  function draw(time) {
    ctx.clearRect(0,0,720,600);
    ctx.drawImage(layer,0,0,720,600);
    for(const p of particles) {
      const t = tau*((p.offset + time*p.speed)%1);
      const {x,y,z} = point(t,p.angle,p.radius);
      const ink = color(t,.9);
      ctx.globalAlpha = z < -60 ? .35 : .98;
      ctx.fillStyle = ink;
      const big = p.size > 3;
      if (big) {
        ctx.fillStyle = 'white';
        dot(ctx,x,y,p.size+1.4);
        ctx.fillStyle = ink;
      }
      dot(ctx,x,y,p.size);
      if(big) {
        ctx.globalAlpha = .14;
        dot(ctx,x,y,9);
      }
    }
    ctx.globalAlpha = 1;
  }
  let paused = still.matches, visible = false, animation, last = 0, elapsed = 0;
  function tick(now) {
    if (now - last >= 32) {
      elapsed += Math.min(65, now - last)/1000;
      last = now;
      draw(elapsed);
    }
    animation = requestAnimationFrame(tick);
  }
  function update() {
    cancelAnimationFrame(animation);
    if (visible && !paused && !document.hidden) animation = requestAnimationFrame(tick);
    motion.setAttribute('aria-label', paused ? 'Play animation' : 'Pause animation');
    motion.querySelector('use').setAttribute('href', paused ? '#play' : '#pause');
  }
  function resize() {
    const w = Math.round(canvas.clientWidth * Math.min(devicePixelRatio,2));
    if (!w || layer.width === w) return;
    layer.width = canvas.width = w;
    layer.height = canvas.height = Math.round(w*5/6);
    for (const c of [g,ctx]) c.setTransform(w/720,0,0,w/720,0,0);
    drawLoop();
    draw(elapsed);
  }
  layer.width = 0;
  resize();
  let resizeTimer;
  new ResizeObserver(() => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(resize,120);
  }).observe(canvas);
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    update();
  }).observe(canvas);
  motion.addEventListener('click', () => { paused = !paused; update(); });
  still.addEventListener('change', () => { paused = still.matches; update(); });
  document.addEventListener('visibilitychange', update);
})();
