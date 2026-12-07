/* sim.js - cold-chain routing model in JavaScript (same formulas and planners as the
   Python package coldchain/). Used by the showcase website; testable in Node. */
(function (G) {
  'use strict';
  const CATS = ['Frozen', 'Dairy', 'Tropical fruit', 'Vegetables'];
  const DEF = {
    numStores: 50, numDepots: 3, kmPerUnit: 50, speedKmh: 35, pCong: 0.2, congLo: 1.4, congHi: 2.5,
    storeClose: 3.0, depotClose: 4.6, svcLo: 0.15, svcHi: 0.18, Q: 645, caps: [75, 120, 180, 270],
    mean: [25, 40, 60, 90], sd: 2.5, range: [[18, 30], [30, 50], [50, 70], [80, 100]],
    T: [1.5, 2.0, 2.6, 2.2], beta: [1.8, 1.4, 0.5, 0.9], w: [3.0, 2.0, 0.8, 1.0], S: 25.8,
    Lfloor: 2.8, costKm: 20
  };

  // ---------- random numbers (seeded) ----------
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function normal(r) {
    let u = 0;
    while (u === 0) u = r();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
  }
  function kmeanspp(pts, k, r) {
    const c = [pts[Math.floor(r() * pts.length)].slice()];
    const d2 = (p, q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2;
    while (c.length < k) {
      const w = pts.map(p => Math.min(...c.map(q => d2(p, q))));
      let x = r() * w.reduce((s, v) => s + v, 0), i = 0;
      while (i < pts.length - 1 && (x -= w[i]) > 0) i++;
      c.push(pts[i].slice());
    }
    for (let it = 0; it < 50; it++) {
      const sum = c.map(() => [0, 0, 0]);
      pts.forEach(p => { let b = 0; c.forEach((q, h) => { if (d2(p, q) < d2(p, c[b])) b = h; }); sum[b][0] += p[0]; sum[b][1] += p[1]; sum[b][2]++; });
      let moved = false;
      sum.forEach((s, h) => { if (s[2]) { const nx = [s[0] / s[2], s[1] / s[2]]; if (d2(nx, c[h]) > 1e-18) moved = true; c[h] = nx; } });
      if (!moved) break;
    }
    return c;
  }

  // ---------- instance ----------
  function params(over) { return Object.assign({}, DEF, over || {}); }
  function trafficMatrix(n, p, r) {
    const t = new Float64Array(n * n).fill(1);
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      if (i !== j && r() < p) t[i * n + j] = DEF.congLo + (DEF.congHi - DEF.congLo) * r();
    }
    return t;
  }
  function distanceLimit(locs, D, r) {
    let best = Infinity;
    for (let h = 0; h < D; h++) {
      let m = 0;
      for (let j = D; j < locs.length; j++) m = Math.max(m, Math.hypot(locs[j][0] - locs[h][0], locs[j][1] - locs[h][1]));
      best = Math.min(best, m);
    }
    const lo = 2 * best + 1e-6;
    return lo + (Math.max(DEF.Lfloor, lo + 1e-6) - lo) * r();
  }
  function randomInstance(p, seed) {
    const r = rng(seed);
    const stores = Array.from({ length: p.numStores }, () => [r(), r()]);
    const depots = kmeanspp(stores, p.numDepots, r);
    const locs = depots.concat(stores);
    const dem = stores.map(() => p.mean.map((m, c) => {
      const [lo, hi] = p.range[c];
      return Math.min(hi, Math.max(lo, Math.round(m + p.sd * normal(r))));
    }));
    const n = locs.length, D = p.numDepots;
    const svc = locs.map((_, i) => i < D ? 0 : p.svcLo + (p.svcHi - p.svcLo) * r());
    const traffic = trafficMatrix(n, p.pCong, r);
    const L = distanceLimit(locs, D, r);
    const names = locs.map((_, i) => i < D ? 'Depot ' + String.fromCharCode(65 + i) : 'Store ' + (i - D + 1));
    return build({ D, locs, dem, svc, traffic, L, names }, p);
  }
  /* data: {D, locs, dem, svc, traffic (flat), L, names?} in grid units; p: params */
  function build(data, p) {
    const inst = Object.assign({}, data, { p, N: data.dem.length });
    const n = inst.D + inst.N;
    inst.traffic = data.traffic instanceof Float64Array ? data.traffic : Float64Array.from(data.traffic);
    inst.dist = new Float64Array(n * n);
    inst.time = new Float64Array(n * n);
    const v = p.speedKmh / p.kmPerUnit;
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
      const d = Math.hypot(inst.locs[i][0] - inst.locs[j][0], inst.locs[i][1] - inst.locs[j][1]);
      inst.dist[i * n + j] = d;
      inst.time[i * n + j] = d / v * inst.traffic[i * n + j];
    }
    inst.n = n;
    inst.share = p.caps.map(c => Math.round(c / p.Q * 100) / 100);       // r_c, rounded as in the repo
    inst.close = (j) => j < inst.D ? p.depotClose : p.storeClose;
    inst.kMax = maxStops(inst);
    return inst;
  }
  function maxStops(inst) {
    const p = inst.p, cum = (arr, cap) => { arr.sort((a, b) => a - b); let s = 0, k = 0; for (const x of arr) { s += x; if (s > cap + 1e-9) break; k++; } return k; };
    let k = cum(inst.dem.map(d => d[0] + d[1] + d[2] + d[3]), p.Q);
    for (let c = 0; c < 4; c++) k = Math.min(k, cum(inst.dem.map(d => d[c]), p.caps[c]));
    return Math.max(1, k);
  }

  // ---------- spoilage (Equation 3) ----------
  function lost(p, c, end) { const over = Math.min(5, Math.max(0, end - p.T[c])); return 1 - Math.exp(-p.beta[c] * over); }
  function storePenalty(inst, s, end) {
    const p = inst.p; let pen = 0, kg = 0;
    for (let c = 0; c < 4; c++) {
      const f = lost(p, c, end);
      pen += (inst.dem[s][c] / p.caps[c]) * inst.share[c] * p.w[c] * f;
      kg += inst.dem[s][c] * f;
    }
    return { pen: p.S * pen, kg };
  }

  // ---------- one trip, exact rules ----------
  function evalTrip(inst, h, seq) {
    const p = inst.p, n = inst.n, D = inst.D, load = [0, 0, 0, 0];
    const broken = [];
    seq.forEach(s => { for (let c = 0; c < 4; c++) load[c] += inst.dem[s][c]; });
    if (load[0] + load[1] + load[2] + load[3] > p.Q + 1e-9) broken.push('van capacity');
    for (let c = 0; c < 4; c++) if (load[c] > p.caps[c] + 1e-9) broken.push(CATS[c] + ' capacity');
    let t = 0, d = 0, prev = h, pen = 0, kg = 0;
    const starts = [], ends = [], legs = [];
    for (const s of seq) {
      const j = D + s;
      d += inst.dist[prev * n + j];
      const arr = t + inst.time[prev * n + j];
      if (!(arr < p.storeClose)) broken.push('late at ' + inst.names[j]);
      legs.push([prev, j, t, arr]);
      const st = Math.max(arr, 0);
      t = st + inst.svc[j];
      starts.push(st); ends.push(t);
      const sp = storePenalty(inst, s, t); pen += sp.pen; kg += sp.kg;
      prev = j;
    }
    d += inst.dist[prev * n + h];
    const back = t + inst.time[prev * n + h];
    legs.push([prev, h, t, back]);
    if (seq.length && !(back < p.depotClose)) broken.push('late back at depot');
    if (d > inst.L + 1e-9) broken.push('trip too long');
    return { depot: h, stores: seq.slice(), dist: d, pen, kg, starts, ends, back, load, legs, broken, ok: broken.length === 0 };
  }

  function evalPlan(inst, trips) {
    const p = inst.p, seen = new Array(inst.N).fill(0), probs = [];
    const ev = trips.filter(t => t[1].length).map(([h, seq]) => evalTrip(inst, h, seq));
    ev.forEach(e => { e.stores.forEach(s => seen[s]++); probs.push(...e.broken); });
    const miss = seen.filter(x => x !== 1).length;
    if (miss) probs.unshift(miss + ' stores not served exactly once');
    const end = new Array(inst.N).fill(0);
    ev.forEach(e => e.stores.forEach((s, i) => { end[s] = e.ends[i]; }));
    const dist = ev.reduce((a, e) => a + e.dist, 0), pen = ev.reduce((a, e) => a + e.pen, 0);
    const late = [0, 1, 2, 3].map(c => end.filter(x => x > p.T[c] + 1e-12).length);
    const sizes = {}; ev.forEach(e => { sizes[e.stores.length] = (sizes[e.stores.length] || 0) + 1; });
    const unit = p.kmPerUnit * p.costKm;
    return { trips: ev, ok: probs.length === 0, problems: probs, dist, pen, total: dist + pen, km: dist * p.kmPerUnit,
      transportInr: dist * unit, spoilInr: pen * unit, costInr: (dist + pen) * unit,
      kg: ev.reduce((a, e) => a + e.kg, 0), late, end, sizes, makespan: Math.max(0, ...ev.map(e => e.back)) };
  }

  // ---------- planners ----------
  function permutations(a) {                       // same order as Python itertools.permutations
    if (a.length <= 1) return [a.slice()];
    const out = [];
    a.forEach((x, i) => permutations(a.slice(0, i).concat(a.slice(i + 1))).forEach(r => out.push([x].concat(r))));
    return out;
  }
  function tripCache(inst, objective) {
    const memo = new Map(), p = inst.p, n = inst.n, D = inst.D;
    function simulate(h, order) {
      let t = 0, d = 0, pen = 0, prev = h;
      for (const s of order) {
        const j = D + s;
        d += inst.dist[prev * n + j];
        const arr = t + inst.time[prev * n + j];
        if (!(arr < p.storeClose)) return null;
        t = Math.max(arr, 0) + inst.svc[j];
        pen += storePenalty(inst, s, t).pen;
        prev = j;
      }
      d += inst.dist[prev * n + h];
      if (!(t + inst.time[prev * n + h] < p.depotClose) || d > inst.L + 1e-9) return null;
      return objective === 'total' ? d + pen : d;
    }
    return function best(group) {
      const g = group.slice().sort((a, b) => a - b), key = g.join(',');
      if (memo.has(key)) return memo.get(key);
      let res = null;
      const load = [0, 0, 0, 0];
      g.forEach(s => { for (let c = 0; c < 4; c++) load[c] += inst.dem[s][c]; });
      const fits = g.length <= inst.kMax && load.reduce((a, b) => a + b, 0) <= p.Q + 1e-9 && load.every((x, c) => x <= p.caps[c] + 1e-9);
      if (fits) {
        const orders = g.length <= 5 ? permutations(g) : [g];
        for (let h = 0; h < D; h++) {
          let bi = null, bv = Infinity;
          orders.forEach((o, i) => { const v = simulate(h, o); if (v !== null && v < bv) { bv = v; bi = i; } });
          if (bi !== null && (res === null || bv < res[0])) res = [bv, h, orders[bi]];
        }
      }
      memo.set(key, res);
      return res;
    };
  }

  function savings(inst, objective) {
    const best = tripCache(inst, objective), k = inst.kMax;
    let trips = [];
    for (let s = 0; s < inst.N; s++) { if (!best([s])) throw new Error('Store ' + (s + 1) + ' cannot be served even by a direct trip.'); trips.push([s]); }
    const cost = g => best(g)[0];
    for (;;) {                                                     // 1) savings merges
      let gainBest = 1e-9, pair = null;
      for (let a = 0; a < trips.length; a++) for (let b = a + 1; b < trips.length; b++) {
        if (trips[a].length + trips[b].length > k) continue;
        const m = best(trips[a].concat(trips[b]));
        if (!m) continue;
        const gain = cost(trips[a]) + cost(trips[b]) - m[0];
        if (gain > gainBest) { gainBest = gain; pair = [a, b]; }
      }
      if (!pair) break;
      const merged = trips[pair[0]].concat(trips[pair[1]]);
      trips = trips.filter((_, i) => i !== pair[0] && i !== pair[1]).concat([merged]);
    }
    for (let round = 0; round < 50; round++) {                     // 2) relocate / swap
      let improved = false;
      outer:
      for (let a = 0; a < trips.length; a++) for (let b = 0; b < trips.length; b++) {
        if (a === b) continue;
        const A = trips[a], B = trips[b], base = cost(A) + cost(B);
        for (const s of A.slice().sort((x, y) => x - y)) {
          const A2 = A.filter(x => x !== s), B2 = B.concat([s]), cb = best(B2);
          if (!cb) continue;
          if ((A2.length ? cost(A2) : 0) + cb[0] < base - 1e-9) {
            trips[a] = A2; trips[b] = B2; trips = trips.filter(t => t.length); improved = true; break outer;
          }
        }
        for (const s of A.slice().sort((x, y) => x - y)) for (const u of B.slice().sort((x, y) => x - y)) {
          const A2 = A.filter(x => x !== s).concat([u]), B2 = B.filter(x => x !== u).concat([s]);
          const ca = best(A2), cb = best(B2);
          if (!ca || !cb) continue;
          if (ca[0] + cb[0] < base - 1e-9) { trips[a] = A2; trips[b] = B2; improved = true; break outer; }
        }
      }
      if (!improved) break;
    }
    return trips.map(g => { const r = best(g); return [r[1], r[2]]; });
  }

  function nearestNeighbour(inst) {                 // the repo's greedy baseline
    const p = inst.p, n = inst.n, D = inst.D, unv = new Set(Array.from({ length: inst.N }, (_, i) => i));
    const trips = [], stuck = new Set(); let depot = 0;
    while (unv.size) {
      const seq = [], load = [0, 0, 0, 0]; let t = 0, d = 0, prev = depot, next = null;
      for (;;) {
        let best = null, bd = Infinity;
        for (const s of [...unv].sort((x, y) => x - y)) {
          const j = D + s, arr = t + inst.time[prev * n + j];
          if (!(arr < p.storeClose)) continue;
          const end = Math.max(arr, 0) + inst.svc[j];
          if (!(end + inst.time[j * n + depot] < p.depotClose)) continue;
          if (d + inst.dist[prev * n + j] + inst.dist[j * n + depot] > inst.L + 1e-9) continue;
          const nl = load.map((x, c) => x + inst.dem[s][c]);
          if (nl.reduce((a, b) => a + b, 0) > p.Q + 1e-9 || nl.some((x, c) => x > p.caps[c] + 1e-9)) continue;
          if (inst.dist[prev * n + j] < bd) { best = ['s', s]; bd = inst.dist[prev * n + j]; }
        }
        const used = load.reduce((a, b) => a + b, 0);
        const allowed = []; for (let h = 0; h < D; h++) if (!(h === 0 && used < p.Q)) allowed.push(h);
        if (seq.length) allowed.forEach(h => { if (inst.dist[prev * n + h] < bd) { best = ['d', h]; bd = inst.dist[prev * n + h]; } });
        if (!best || best[0] === 'd') {
          if (best) next = best[1];
          else if (seq.length && allowed.length) next = allowed.reduce((a, h) => inst.dist[prev * n + h] < inst.dist[prev * n + a] ? h : a);
          break;
        }
        const s = best[1], j = D + s;
        d += inst.dist[prev * n + j];
        t = Math.max(t + inst.time[prev * n + j], 0) + inst.svc[j];
        for (let c = 0; c < 4; c++) load[c] += inst.dem[s][c];
        seq.push(s); unv.delete(s); prev = j;
      }
      if (seq.length) { trips.push([depot, seq]); stuck.clear(); if (next !== null) depot = next; }
      else {                                        // stuck: move to the depot closest to a remaining store
        stuck.add(depot);
        const rest = [...unv].sort((x, y) => x - y);
        const near = s => Math.min(...Array.from({ length: D }, (_, h) => inst.dist[h * n + D + s]));
        const s0 = rest.reduce((a, s) => near(s) < near(a) ? s : a);
        const order = Array.from({ length: D }, (_, h) => h).sort((a, b) => inst.dist[a * n + D + s0] - inst.dist[b * n + D + s0] || a - b);
        const fresh = order.filter(h => !stuck.has(h));
        if (fresh.length) depot = fresh[0];
        else {                                      // no depot can start a greedy trip: serve s0 directly
          let best = null;
          for (let h = 0; h < D; h++) { const e = evalTrip(inst, h, [s0]); if (e.ok && (!best || e.dist + e.pen < best.dist + best.pen)) best = e; }
          if (!best) throw new Error(inst.names[D + s0] + ' cannot be served in time from any warehouse.');
          trips.push([best.depot, [s0]]); unv.delete(s0); stuck.clear();
        }
      }
    }
    return trips;
  }

  function oneStore(inst) {
    const trips = [];
    for (let s = 0; s < inst.N; s++) {
      let best = null;
      for (let h = 0; h < inst.D; h++) {
        const e = evalTrip(inst, h, [s]);
        if (e.ok && (!best || e.dist + e.pen < best[0])) best = [e.dist + e.pen, h];
      }
      if (!best) throw new Error('Store ' + (s + 1) + ' cannot be served by any depot.');
      trips.push([best[1], [s]]);
    }
    return trips;
  }

  // ---------- van positions for the animation ----------
  function vanAt(inst, e, t) {
    for (const [a, b, t0, t1] of e.legs) {
      if (t < t0) { return inst.locs[a]; }                          // serving at a
      if (t <= t1) { const f = t1 > t0 ? (t - t0) / (t1 - t0) : 1; return [inst.locs[a][0] + f * (inst.locs[b][0] - inst.locs[a][0]), inst.locs[a][1] + f * (inst.locs[b][1] - inst.locs[a][1])]; }
    }
    return null;                                                    // back home
  }

  const PLANNERS = {
    aware: { label: 'Spoilage-aware planner', run: i => savings(i, 'total') },
    distance: { label: 'Distance-only planner', run: i => savings(i, 'distance') },
    nn: { label: 'Nearest neighbour', run: nearestNeighbour },
    one: { label: 'One store per trip', run: oneStore }
  };

  G.ColdChain = { CATS, DEF, params, rng, randomInstance, build, trafficMatrix, evalTrip, evalPlan, savings,
    nearestNeighbour, oneStore, storePenalty, lost, vanAt, PLANNERS };
})(typeof window !== 'undefined' ? window : globalThis);
