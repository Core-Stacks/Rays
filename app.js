const canvas = document.getElementById("fieldCanvas");
const ctx = canvas.getContext("2d");

const bounds = { minX: -10, maxX: 10, minY: -10, maxY: 10 };
const maxRayLength = Math.hypot(bounds.maxX - bounds.minX, bounds.maxY - bounds.minY);
const state = {
  running: false,
  mode: "agent",
  iteration: 0,
  agent: { x: -8, y: 6 },
  path: [{ x: -8, y: 6 }],
  targets: [
    { x: 0, y: 0, strength: -10, sigma: 1.8 },
    { x: 6, y: -5, strength: -7, sigma: 1.5 }
  ],
  obstacles: [
    { x: 2, y: 2, strength: 12, sigma: 1.3 },
    { x: -3, y: -2, strength: 11, sigma: 1.2 }
  ],
  stepSize: 0.34,
  rayLength: 4.8,
  raySpacing: 6,
  ds: 0.12,
  autoRayLength: false,
  previousMoveCost: null,
  previousImprovement: null,
  autoTrend: "Manual",
  rays: [],
  bestRay: null,
  lastGradient: { x: 0, y: 0 },
  lastField: 0
};

const els = {
  startBtn: document.getElementById("startBtn"),
  stopBtn: document.getElementById("stopBtn"),
  resumeBtn: document.getElementById("resumeBtn"),
  stepBtn: document.getElementById("stepBtn"),
  resetBtn: document.getElementById("resetBtn"),
  clearObstacles: document.getElementById("clearObstacles"),
  clearTargets: document.getElementById("clearTargets"),
  runStatus: document.getElementById("runStatus"),
  objectList: document.getElementById("objectList"),
  posMetric: document.getElementById("posMetric"),
  thetaMetric: document.getElementById("thetaMetric"),
  costMetric: document.getElementById("costMetric"),
  autoMetric: document.getElementById("autoMetric"),
  gradMetric: document.getElementById("gradMetric"),
  fieldMetric: document.getElementById("fieldMetric"),
  iterMetric: document.getElementById("iterMetric"),
  stepSize: document.getElementById("stepSize"),
  rayLength: document.getElementById("rayLength"),
  autoRayLength: document.getElementById("autoRayLength"),
  raySpacing: document.getElementById("raySpacing"),
  ds: document.getElementById("ds"),
  stepSizeValue: document.getElementById("stepSizeValue"),
  rayLengthValue: document.getElementById("rayLengthValue"),
  raySpacingValue: document.getElementById("raySpacingValue"),
  dsValue: document.getElementById("dsValue")
};

function worldToCanvas(point) {
  const x = ((point.x - bounds.minX) / (bounds.maxX - bounds.minX)) * canvas.width;
  const y = canvas.height - ((point.y - bounds.minY) / (bounds.maxY - bounds.minY)) * canvas.height;
  return { x, y };
}

function canvasToWorld(point) {
  const x = bounds.minX + (point.x / canvas.clientWidth) * (bounds.maxX - bounds.minX);
  const y = bounds.maxY - (point.y / canvas.clientHeight) * (bounds.maxY - bounds.minY);
  return { x, y };
}

function gaussian(point, item) {
  const dx = point.x - item.x;
  const dy = point.y - item.y;
  const r2 = dx * dx + dy * dy;
  return item.strength * Math.exp(-r2 / (2 * item.sigma * item.sigma));
}

function field(point) {
  return [...state.targets, ...state.obstacles].reduce((sum, item) => sum + gaussian(point, item), 0);
}

function gradient(point) {
  let gx = 0;
  let gy = 0;
  for (const item of [...state.targets, ...state.obstacles]) {
    const value = gaussian(point, item);
    gx += value * (-(point.x - item.x) / (item.sigma * item.sigma));
    gy += value * (-(point.y - item.y) / (item.sigma * item.sigma));
  }
  return { x: gx, y: gy };
}

function rayCost(theta) {
  const direction = { x: Math.cos(theta), y: Math.sin(theta) };
  let cost = 0;
  for (let s = 0; s <= state.rayLength; s += state.ds) {
    const point = {
      x: state.agent.x + s * direction.x,
      y: state.agent.y + s * direction.y
    };
    cost += field(point) * state.ds;
  }
  return { theta, direction, cost };
}

function chooseDirection() {
  const rays = [];
  let best = null;
  for (let deg = 0; deg < 360; deg += state.raySpacing) {
    const candidate = rayCost((deg * Math.PI) / 180);
    rays.push(candidate);
    if (!best || candidate.cost < best.cost) {
      best = candidate;
    }
  }
  state.rays = rays;
  state.bestRay = best;
  state.lastGradient = gradient(state.agent);
  state.lastField = field(state.agent);
  return best;
}

function integrateStep() {
  const best = chooseDirection();
  if (!best) return;

  const beforeCost = best.cost;
  state.agent = {
    x: clamp(state.agent.x + state.stepSize * best.direction.x, bounds.minX, bounds.maxX),
    y: clamp(state.agent.y + state.stepSize * best.direction.y, bounds.minY, bounds.maxY)
  };
  const nextBest = chooseDirection();
  adaptRayLength(beforeCost, nextBest.cost);
  state.path.push({ ...state.agent });
  if (state.path.length > 700) state.path.shift();
  state.iteration += 1;
  chooseDirection();
  render();
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function adaptRayLength(beforeCost, afterCost) {
  if (!state.autoRayLength) {
    state.previousMoveCost = afterCost;
    state.previousImprovement = null;
    state.autoTrend = "Manual";
    return;
  }

  const improvement = beforeCost - afterCost;
  const progressDelta = state.previousImprovement === null ? 0 : improvement - state.previousImprovement;
  const movementDelta = afterCost - beforeCost;
  const momentumDelta = state.previousMoveCost === null ? 0 : afterCost - state.previousMoveCost;
  const score = movementDelta + 0.45 * momentumDelta;
  const oldLength = state.rayLength;

  if (score > 0.015 || improvement <= 0.002 || progressDelta < -0.015) {
    const stallBoost = improvement <= 0.002 ? 0.2 : 0;
    const slowdownBoost = progressDelta < -0.015 ? Math.min(0.26, Math.abs(progressDelta) * 0.8) : 0;
    state.rayLength = clamp(state.rayLength + 0.22 + stallBoost + slowdownBoost + Math.min(0.28, Math.max(0, score) * 0.22), 0.1, maxRayLength);
    state.autoTrend = `Worse: ${oldLength.toFixed(1)} to ${state.rayLength.toFixed(1)}`;
  } else if (score < -0.015) {
    state.rayLength = clamp(state.rayLength - 0.14 - Math.min(0.18, Math.abs(score) * 0.12), 0.1, maxRayLength);
    state.autoTrend = `Better: ${oldLength.toFixed(1)} to ${state.rayLength.toFixed(1)}`;
  } else {
    state.autoTrend = "Stable";
  }

  state.previousMoveCost = afterCost;
  state.previousImprovement = improvement;
  els.rayLength.value = state.rayLength.toFixed(1);
  els.rayLengthValue.textContent = state.rayLength.toFixed(1);
}

function colorForValue(value) {
  const t = clamp((value + 9) / 20, 0, 1);
  const cold = [22, 131, 114];
  const mid = [8, 13, 23];
  const hot = [163, 54, 78];
  const a = t < 0.5 ? cold : mid;
  const b = t < 0.5 ? mid : hot;
  const local = t < 0.5 ? t * 2 : (t - 0.5) * 2;
  const r = Math.round(a[0] + (b[0] - a[0]) * local);
  const g = Math.round(a[1] + (b[1] - a[1]) * local);
  const blue = Math.round(a[2] + (b[2] - a[2]) * local);
  return `rgb(${r}, ${g}, ${blue})`;
}

function drawField() {
  const cell = 10;
  for (let y = 0; y < canvas.height; y += cell) {
    for (let x = 0; x < canvas.width; x += cell) {
      const point = canvasToWorld({ x: (x / canvas.width) * canvas.clientWidth, y: (y / canvas.height) * canvas.clientHeight });
      ctx.fillStyle = colorForValue(field(point));
      ctx.fillRect(x, y, cell + 1, cell + 1);
    }
  }
}

function drawGrid() {
  ctx.strokeStyle = "rgba(255,255,255,0.055)";
  ctx.lineWidth = 1;
  for (let v = -10; v <= 10; v += 2) {
    const x0 = worldToCanvas({ x: v, y: bounds.minY });
    const y0 = worldToCanvas({ x: bounds.minX, y: v });
    ctx.beginPath();
    ctx.moveTo(x0.x, 0);
    ctx.lineTo(x0.x, canvas.height);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, y0.y);
    ctx.lineTo(canvas.width, y0.y);
    ctx.stroke();
  }
}

function drawRays() {
  if (!state.rays.length) chooseDirection();
  const costs = state.rays.map((ray) => ray.cost);
  const min = Math.min(...costs);
  const max = Math.max(...costs);

  for (const ray of state.rays) {
    const start = worldToCanvas(state.agent);
    const end = worldToCanvas({
      x: state.agent.x + ray.direction.x * state.rayLength,
      y: state.agent.y + ray.direction.y * state.rayLength
    });
    const rank = (ray.cost - min) / Math.max(0.001, max - min);
    ctx.strokeStyle = `rgba(116, 183, 255, ${0.07 + (1 - rank) * 0.28})`;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.lineTo(end.x, end.y);
    ctx.stroke();
  }

  if (state.bestRay) {
    const start = worldToCanvas(state.agent);
    const end = worldToCanvas({
      x: state.agent.x + state.bestRay.direction.x * state.rayLength,
      y: state.agent.y + state.bestRay.direction.y * state.rayLength
    });
    ctx.strokeStyle = "#ffcb67";
    ctx.lineWidth = 4;
    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.lineTo(end.x, end.y);
    ctx.stroke();
  }
}

function drawPath() {
  if (state.path.length < 2) return;
  ctx.strokeStyle = "#eef4ff";
  ctx.lineWidth = 3;
  ctx.beginPath();
  state.path.forEach((point, index) => {
    const pixel = worldToCanvas(point);
    if (index === 0) ctx.moveTo(pixel.x, pixel.y);
    else ctx.lineTo(pixel.x, pixel.y);
  });
  ctx.stroke();
}

function drawObjects() {
  for (const target of state.targets) {
    const p = worldToCanvas(target);
    drawStar(p.x, p.y, 14, "#72e08f");
  }
  for (const obstacle of state.obstacles) {
    const p = worldToCanvas(obstacle);
    drawCross(p.x, p.y, 13, "#ff647c");
  }
  const agent = worldToCanvas(state.agent);
  ctx.fillStyle = "#6db7ff";
  ctx.strokeStyle = "#eef4ff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(agent.x, agent.y, 12, 0, Math.PI * 2);
  ctx.fill();
  ctx.stroke();
}

function drawStar(x, y, radius, color) {
  ctx.save();
  ctx.translate(x, y);
  ctx.fillStyle = color;
  ctx.strokeStyle = "rgba(255,255,255,0.88)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = 0; i < 10; i += 1) {
    const r = i % 2 === 0 ? radius : radius * 0.44;
    const angle = -Math.PI / 2 + (i * Math.PI) / 5;
    ctx.lineTo(Math.cos(angle) * r, Math.sin(angle) * r);
  }
  ctx.closePath();
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

function drawCross(x, y, size, color) {
  ctx.strokeStyle = color;
  ctx.lineWidth = 5;
  ctx.lineCap = "round";
  ctx.beginPath();
  ctx.moveTo(x - size, y - size);
  ctx.lineTo(x + size, y + size);
  ctx.moveTo(x + size, y - size);
  ctx.lineTo(x - size, y + size);
  ctx.stroke();
  ctx.lineCap = "butt";
}

function updateMetrics() {
  const theta = state.bestRay ? ((state.bestRay.theta * 180) / Math.PI + 360) % 360 : 0;
  els.posMetric.textContent = `(${state.agent.x.toFixed(2)}, ${state.agent.y.toFixed(2)})`;
  els.thetaMetric.textContent = `${theta.toFixed(1)} deg`;
  els.costMetric.textContent = state.bestRay ? state.bestRay.cost.toFixed(3) : "0.000";
  els.autoMetric.textContent = state.autoRayLength ? state.autoTrend : "Manual";
  els.gradMetric.textContent = `(${state.lastGradient.x.toFixed(3)}, ${state.lastGradient.y.toFixed(3)})`;
  els.fieldMetric.textContent = state.lastField.toFixed(3);
  els.iterMetric.textContent = String(state.iteration);
  els.runStatus.textContent = state.running ? "Running" : "Paused";
  els.runStatus.classList.toggle("running", state.running);
}

function updateObjectList() {
  const rows = [];
  rows.push(`<div class="object-row"><span><strong>Agent</strong> x=${state.agent.x.toFixed(2)}, y=${state.agent.y.toFixed(2)}</span><span>1</span></div>`);
  for (const [index, target] of state.targets.entries()) {
    rows.push(`<div class="object-row"><span><strong>Target ${index + 1}</strong> x=${target.x.toFixed(2)}, y=${target.y.toFixed(2)}, A=${target.strength}</span><span>σ=${target.sigma}</span><button class="remove-object" data-kind="target" data-index="${index}" type="button" aria-label="Remove target ${index + 1}">Remove</button></div>`);
  }
  for (const [index, obstacle] of state.obstacles.entries()) {
    rows.push(`<div class="object-row"><span><strong>Obstacle ${index + 1}</strong> x=${obstacle.x.toFixed(2)}, y=${obstacle.y.toFixed(2)}, A=${obstacle.strength}</span><span>σ=${obstacle.sigma}</span><button class="remove-object" data-kind="obstacle" data-index="${index}" type="button" aria-label="Remove obstacle ${index + 1}">Remove</button></div>`);
  }
  els.objectList.innerHTML = rows.join("");
}

function render() {
  drawField();
  drawGrid();
  drawRays();
  drawPath();
  drawObjects();
  updateMetrics();
  updateObjectList();
}

function setRunning(value) {
  state.running = value;
  updateMetrics();
}

function resetScene() {
  setRunning(false);
  state.iteration = 0;
  state.rayLength = 4.8;
  state.autoRayLength = false;
  state.previousMoveCost = null;
  state.previousImprovement = null;
  state.autoTrend = "Manual";
  els.rayLength.value = "4.8";
  els.rayLengthValue.textContent = "4.8";
  els.autoRayLength.checked = false;
  state.agent = { x: -8, y: 6 };
  state.path = [{ ...state.agent }];
  state.targets = [
    { x: 0, y: 0, strength: -10, sigma: 1.8 },
    { x: 6, y: -5, strength: -7, sigma: 1.5 }
  ];
  state.obstacles = [
    { x: 2, y: 2, strength: 12, sigma: 1.3 },
    { x: -3, y: -2, strength: 11, sigma: 1.2 }
  ];
  chooseDirection();
  render();
}

function eraseNearest(point) {
  const objects = [
    ...state.targets.map((item, index) => ({ type: "target", index, item })),
    ...state.obstacles.map((item, index) => ({ type: "obstacle", index, item }))
  ];
  let nearest = null;
  for (const object of objects) {
    const dx = object.item.x - point.x;
    const dy = object.item.y - point.y;
    const distance = Math.hypot(dx, dy);
    if (!nearest || distance < nearest.distance) nearest = { ...object, distance };
  }
  if (!nearest || nearest.distance > 1.0) return;
  if (nearest.type === "target") state.targets.splice(nearest.index, 1);
  if (nearest.type === "obstacle") state.obstacles.splice(nearest.index, 1);
}

function placeAt(point) {
  if (state.mode === "agent") {
    state.agent = point;
    state.path = [{ ...point }];
    state.iteration = 0;
  }
  if (state.mode === "target") {
    state.targets.push({ ...point, strength: -8, sigma: 1.65 });
  }
  if (state.mode === "obstacle") {
    state.obstacles.push({ ...point, strength: 11, sigma: 1.25 });
  }
  if (state.mode === "erase") {
    eraseNearest(point);
  }
  chooseDirection();
  render();
}

function bindControls() {
  els.startBtn.addEventListener("click", () => {
    state.path = [{ ...state.agent }];
    state.iteration = 0;
    setRunning(true);
  });
  els.stopBtn.addEventListener("click", () => setRunning(false));
  els.resumeBtn.addEventListener("click", () => setRunning(true));
  els.stepBtn.addEventListener("click", () => {
    setRunning(false);
    integrateStep();
  });
  els.resetBtn.addEventListener("click", resetScene);
  els.clearObstacles.addEventListener("click", () => {
    state.obstacles = [];
    chooseDirection();
    render();
  });
  els.clearTargets.addEventListener("click", () => {
    state.targets = [];
    chooseDirection();
    render();
  });
  els.objectList.addEventListener("click", (event) => {
    const button = event.target.closest(".remove-object");
    if (!button) return;
    const index = Number(button.dataset.index);
    if (button.dataset.kind === "target") state.targets.splice(index, 1);
    if (button.dataset.kind === "obstacle") state.obstacles.splice(index, 1);
    chooseDirection();
    render();
  });

  document.querySelectorAll("[data-mode]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-mode]").forEach((item) => item.classList.remove("active"));
      button.classList.add("active");
      state.mode = button.dataset.mode;
    });
  });

  for (const input of [els.stepSize, els.rayLength, els.raySpacing, els.ds]) {
    input.addEventListener("input", () => {
      state.stepSize = Number(els.stepSize.value);
      state.rayLength = Number(els.rayLength.value);
      state.raySpacing = Number(els.raySpacing.value);
      state.ds = Number(els.ds.value);
      state.previousMoveCost = null;
      state.previousImprovement = null;
      if (input === els.rayLength && state.autoRayLength) {
        state.autoTrend = "Manual override";
      }
      els.stepSizeValue.textContent = state.stepSize.toFixed(2);
      els.rayLengthValue.textContent = state.rayLength.toFixed(1);
      els.raySpacingValue.textContent = `${state.raySpacing} deg`;
      els.dsValue.textContent = state.ds.toFixed(2);
      chooseDirection();
      render();
    });
  }

  els.autoRayLength.addEventListener("change", () => {
    state.autoRayLength = els.autoRayLength.checked;
    state.previousMoveCost = null;
    state.previousImprovement = null;
    state.autoTrend = state.autoRayLength ? "Waiting for movement" : "Manual";
    updateMetrics();
  });

  canvas.addEventListener("click", (event) => {
    const rect = canvas.getBoundingClientRect();
    placeAt(canvasToWorld({ x: event.clientX - rect.left, y: event.clientY - rect.top }));
  });
}

function animate() {
  if (state.running) integrateStep();
  window.setTimeout(() => requestAnimationFrame(animate), 90);
}

bindControls();
chooseDirection();
render();
animate();
