export function unpackConditionModel(models, {file, counts}, values) {
  let i = 0;
  counts.forEach((count, layer) => {
    const components = Array.from({length: count}, () => {
      const [weight, x, y, xx, xy, yy] = values.subarray(i, i + 6);
      i += 6;
      return {weight, mean: [x, y], covariance: [[xx, xy], [xy, yy]]};
    });
    models.set(file + '/' + layer, components);
  });
}

// Along one horizontal grid row a Gaussian's log density is a quadratic in x.
// Its successive mass ratios therefore differ by the constant exp(-precisionXX * pitch²).
// A sparse score grid also accumulates both spatial derivatives.
function addGaussianRows(moments, data, xs, ys, rowStart, rowEnd) {
  const densityOnly = !rowStart;
  const pitch = xs[1] - xs[0];
  const rowPitch = ys[1] - ys[0];
  const minLog = -80;
  for (let i = 0; i < data.length; i += 6) {
    const mx = data[i], my = data[i + 1], xx = data[i + 2], xy = data[i + 3], yy = data[i + 4];
    const logPeak = data[i + 5], tilt = xy / xx, rowPrecision = yy - xy * tilt;
    const stepX = xx * pitch, stepY = xy * pitch, curvature = stepX * pitch;
    const decay = Math.exp(-curvature);
    const yRadius = Math.sqrt(2 * (logPeak - minLog) / rowPrecision);
    const firstRow = Math.max(0, Math.ceil((my - yRadius - ys[0]) / rowPitch));
    const lastRow = Math.min(ys.length - 1, Math.floor((my + yRadius - ys[0]) / rowPitch));
    for (let row = firstRow; row <= lastRow; row++) {
      if (!densityOnly && rowEnd[row] < rowStart[row]) continue;
      const dy = my - ys[row];
      const rowPeak = logPeak - 0.5 * rowPrecision * dy * dy;
      if (rowPeak < minLog) continue;
      const center = mx + tilt * dy;
      const radius = Math.sqrt(2 * (rowPeak - minLog) / xx);
      const first = Math.max(rowStart?.[row] ?? 0, Math.ceil((center - radius - xs[0]) / pitch));
      const last = Math.min(rowEnd?.[row] ?? xs.length - 1, Math.floor((center + radius - xs[0]) / pitch));
      if (first > last) continue;
      const dx = mx - xs[first];
      let vx = xx * dx + xy * dy, vy = xy * dx + yy * dy;
      let mass = Math.exp(logPeak - 0.5 * (dx * vx + dy * vy));
      let ratio = Math.exp(vx * pitch - 0.5 * curvature);
      if (densityOnly) {
        const offset = row * xs.length;
        for (let col = first; col <= last; col++) {
          moments[offset + col] += mass;
          mass *= ratio;
          ratio *= decay;
        }
        continue;
      }
      let slot = 3 * (row * xs.length + first);
      for (let col = first; col <= last; col++, slot += 3) {
        moments[slot] += mass;
        moments[slot + 1] += mass * vx;
        moments[slot + 2] += mass * vy;
        mass *= ratio;
        ratio *= decay;
        vx -= stepX;
        vy -= stepY;
      }
    }
  }
}

function bandFields(event, w, unconditional, logUnconditional, coreScore, logCore) {
  const logCenter = Math.min(logCore - logUnconditional, -1e-12);
  const logEdge = Math.log(-Math.expm1(logCenter));
  const factor = event.positive ? 1 : -Math.exp(logCenter - logEdge);
  const guidance = coreScore.map((v, i) => factor * (v - unconditional[i]));
  const conditional = unconditional.map((v, i) => v + guidance[i]);
  const logBand = event.positive ? logCenter : logEdge;
  return {conditional, unconditional, guidance,
    cfg: w === 0 ? unconditional : conditional.map((v, i) => v + (w - 1) * guidance[i]),
    posterior: Math.exp(logBand),
    logConditional: logUnconditional + logBand - Math.log(event.prior), logUnconditional};
}

// The prepared component coefficients are shared by all point queries at a noise level.
export function makeScoreQuery(dataset, events = {}, spatialModels = new Map()) {
  const classes = {};
  for (const label of ['A', 'B']) classes[label] = dataset.components.filter(d => d.class === label);
  for (const [id, event] of Object.entries(events)) {
    if (event.ranges) classes[id] = event.ranges.flatMap(range => dataset.components.slice(...range));
  }
  const cache = new Map();

  function coefficients(label, sigma) {
    const key = label + ':' + sigma;
    if (cache.has(key)) return cache.get(key);
    const components = classes[label] ?? spatialModels.get(label);
    const data = new Float64Array(components.length * 6);
    components.forEach(({weight, mean, covariance}, index) => {
      const a = covariance[0][0] + sigma * sigma;
      const b = covariance[0][1];
      const c = covariance[1][1] + sigma * sigma;
      const det = a * c - b * b;
      data.set([mean[0], mean[1], c / det, -b / det, a / det,
        Math.log(weight) - Math.log(2 * Math.PI) - 0.5 * Math.log(det)], 6 * index);
    });
    cache.set(key, data);
    if (cache.size > 32) cache.delete(cache.keys().next().value);
    return data;
  }

  function evaluate(point, data) {
    let maximum = -Infinity, mass = 0, x = 0, y = 0;
    for (let i = 0; i < data.length; i += 6) {
      const dx = data[i] - point[0], dy = data[i + 1] - point[1];
      const vx = data[i + 2] * dx + data[i + 3] * dy;
      const vy = data[i + 3] * dx + data[i + 4] * dy;
      const exponent = data[i + 5] - 0.5 * (dx * vx + dy * vy);
      if (exponent > maximum) {
        const scale = Math.exp(maximum - exponent);
        mass *= scale;
        x *= scale;
        y *= scale;
        maximum = exponent;
      }
      const weight = Math.exp(exponent - maximum);
      mass += weight;
      x += weight * vx;
      y += weight * vy;
    }
    return { log: maximum + Math.log(mass), score: [x / mass, y / mass] };
  }

  function query(point, sigma, label, w) {
    const tree = label === 'B' ? 'B' : 'A';
    const c = evaluate(point, coefficients(tree, sigma));
    const other = evaluate(point, coefficients(tree === 'A' ? 'B' : 'A', sigma));
    const maximum = Math.max(c.log, other.log);
    const total = maximum + Math.log1p(Math.exp(Math.min(c.log, other.log) - maximum));
    const posteriorOther = Math.exp(other.log - total);
    const posteriorTarget = Math.exp(c.log - total);
    const unconditional = c.score.map((s, i) => posteriorTarget * s + posteriorOther * other.score[i]);
    const logUnconditional = total - Math.LN2;
    if (label === 'all') return {conditional: unconditional, unconditional, guidance: [0, 0],
      cfg: unconditional, posterior: 1, logConditional: logUnconditional, logUnconditional};
    const event = events[label];
    if (event?.model) {
      const core = evaluate(point, coefficients(event.model.file + '/0', sigma));
      return bandFields(event, w, unconditional, logUnconditional, core.score, core.log);
    }
    const subset = event?.ranges;
    const selected = subset ? evaluate(point, coefficients(label, sigma)) : c;
    // Component weights in the exported file already sum to one within each half.
    const logConditional = subset ? selected.log - Math.log(2 * events[label].prior) : c.log;
    const posterior = subset ? Math.min(1, Math.exp(selected.log - total)) : posteriorTarget;
    const guidance = subset ? selected.score.map((s, i) => s - unconditional[i])
      : c.score.map((s, i) => posteriorOther * (s - other.score[i]));
    const cfg = w === 0 ? unconditional : selected.score.map((s, i) => s + (w - 1) * guidance[i]);
    return {conditional: selected.score, unconditional, guidance, cfg, posterior, logConditional, logUnconditional};
  }

  // Shading assets trim each class tail independently. Re-evaluate the mixtures here:
  // even a visually faint complement can change the posterior raised to a large w.
  query.densityGrid = function(sigma, label, treeBound) {
    const bound = treeBound + 8.5 * sigma;
    // Aim for four cells per noise SD while resolving the low-noise branches.
    const side = Math.min(512, Math.max(96, Math.ceil(8 * bound / sigma)));
    const axis = Float64Array.from({length: side}, (_, i) => ((i + 0.5) * 2 / side - 1) * bound);
    const sumMixture = (values, key) => addGaussianRows(values, coefficients(key, sigma), axis, axis);
    const unconditional = new Float64Array(side * side);
    const posterior = new Float64Array(unconditional.length);
    const tree = label === 'B' ? 'B' : 'A';
    sumMixture(unconditional, tree);
    if (label === tree) posterior.set(unconditional);
    sumMixture(unconditional, tree === 'A' ? 'B' : 'A');
    const event = events[label];
    if (event?.ranges) sumMixture(posterior, label);
    if (event?.model) sumMixture(posterior, event.model.file + '/0');
    for (let i = 0; i < unconditional.length; i++) {
      // Tree/subset component weights sum to two across both trees. Band model
      // weights use the joint probability scale and describe the center event.
      unconditional[i] *= 0.5;
      if (label === 'all') posterior[i] = 1;
      else if (unconditional[i] > 0) {
        const joint = event?.model ? posterior[i] : 0.5 * posterior[i];
        const probability = Math.min(1, joint / unconditional[i]);
        posterior[i] = event?.model && !event.positive ? 1 - probability : probability;
      }
    }
    return {side, bound, unconditional, posterior};
  };

  // Both band conditions use the same joint and centerline mixtures.
  query.bandGrid = function(xs, ys, points, sigma, label, w) {
    const event = events[label];
    if (!event?.model || !points.length || xs.length < 2 || ys.length < 2) return null;
    const dx = xs[1] - xs[0], dy = ys[1] - ys[0];
    const rowStart = new Int32Array(ys.length).fill(xs.length);
    const rowEnd = new Int32Array(ys.length).fill(-1);
    for (const [x, y] of points) {
      const row = Math.round((y - ys[0]) / dy), col = Math.round((x - xs[0]) / dx);
      rowStart[row] = Math.min(rowStart[row], col);
      rowEnd[row] = Math.max(rowEnd[row], col);
    }
    const joint = new Float64Array(3 * xs.length * ys.length);
    const core = new Float64Array(joint.length);
    addGaussianRows(joint, coefficients('A', sigma), xs, ys, rowStart, rowEnd);
    addGaussianRows(joint, coefficients('B', sigma), xs, ys, rowStart, rowEnd);
    addGaussianRows(core, coefficients(event.model.file + '/0', sigma), xs, ys, rowStart, rowEnd);
    const tail = Math.exp(-28);
    return point => {
      const col = Math.round((point[0] - xs[0]) / dx), row = Math.round((point[1] - ys[0]) / dy);
      const i = 3 * (row * xs.length + col);
      const u = joint[i], c = core[i];
      // Deep in either tail, tiny terms can matter after normalization. Use log-sum-exp there.
      if (u < tail || c < tail) return query(point, sigma, label, w);
      return bandFields(event, w, [joint[i + 1] / u, joint[i + 2] / u], Math.log(u) - Math.LN2,
        [core[i + 1] / c, core[i + 2] / c], Math.log(c));
    };
  };
  return query;
}
