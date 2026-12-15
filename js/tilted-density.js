// On an equal-area grid the common cell area cancels in every mass quantile.
export function massContours(density, contours, percentages) {
  const total = density.reduce((sum, value) => sum + value, 0);
  const sorted = density.slice().sort();
  let i = sorted.length, mass = 0;
  return percentages.map(percent => {
    const target = total * percent / 100;
    while (mass < target) mass += sorted[--i];
    return {percent, shape: contours.contour(density, sorted[i])};
  }).reverse();
}

export function tiltedContours({unconditional, posterior}, w, contours) {
  const density = unconditional.map((p, i) => p * (w === 0 ? 1 : posterior[i] ** w));
  return massContours(density, contours, [50, 80, 95]);
}

export function tiltedDensity(basis, w) {
  const {side, bound} = basis;
  const levels = tiltedContours(basis, w, d3.contours().size([side, side])).map(({percent, shape}) => {
    const path = new Path2D();
    d3.geoPath(null, path)(shape);
    return {percent, path};
  });
  return {side, bound, levels, w};
}

export function countTiltedParticles(ctx, {side, bound, levels}, particles) {
  const scale = side / (2 * bound);
  const counts = levels.map(() => 0);
  ctx.save();
  ctx.resetTransform();
  for (let i = 0; i < particles.length; i += 2) {
    const x = (particles[i] + bound) * scale;
    const y = (particles[i + 1] + bound) * scale;
    for (let j = 0; j < levels.length; j++) {
      if (!ctx.isPointInPath(levels[j].path, x, y, 'evenodd')) break;
      counts[j]++;
    }
  }
  ctx.restore();
  return counts;
}

export function drawTiltedDensity(plot, {side, bound, levels}) {
  const {ctx} = plot;
  const scale = 2 * bound * plot.unit / side;
  ctx.save();
  ctx.translate(plot.x(-bound), plot.y(-bound));
  ctx.scale(scale, -scale);
  ctx.fillStyle = '#7651a947';
  ctx.strokeStyle = '#67418db0';
  ctx.lineWidth = 0.8 / scale;
  ctx.lineJoin = 'round';
  for (const {path} of levels) {
    ctx.fill(path, 'evenodd');
    ctx.stroke(path);
  }
  ctx.restore();
}
