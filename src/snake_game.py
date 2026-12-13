"""Smooth HTML5 Canvas Snake mini-game (black, white, blue palette, Inter font, wrap-around walls)."""

SNAKE_GAME_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  * {
    box-sizing: border-box;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  }
  body {
    margin: 0;
    padding: 8px;
    background: transparent;
    color: #F8FAFC;
    display: flex;
    flex-direction: column;
    align-items: center;
  }
  .card {
    background: #0B111E;
    border: 1px solid #1E293B;
    border-radius: 16px;
    padding: 16px 20px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 12px;
    width: 100%;
    max-width: 390px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55);
  }
  .header {
    width: 100%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 14px;
  }
  .title {
    font-weight: 700;
    color: #60A5FA;
    letter-spacing: -0.01em;
  }
  .scores {
    display: flex;
    gap: 14px;
    font-weight: 500;
    color: #CBD5E1;
  }
  .scores strong {
    color: #FFFFFF;
    font-weight: 700;
  }
  canvas {
    background: #05070B;
    border: 1px solid #1E3A8A;
    border-radius: 12px;
    display: block;
    width: 320px;
    height: 320px;
    outline: none;
    transition: border-color 0.2s ease;
  }
  canvas:focus {
    border-color: #3B82F6;
  }
  .controls {
    display: flex;
    gap: 10px;
    align-items: center;
    justify-content: center;
    flex-wrap: wrap;
  }
  button {
    background: #111827;
    color: #F8FAFC;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 7px 14px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.1s ease;
  }
  button:hover {
    background: #1E3A8A;
    border-color: #3B82F6;
  }
  button:active {
    transform: scale(0.96);
  }
  .dpad {
    display: grid;
    grid-template-columns: repeat(3, 38px);
    grid-template-rows: repeat(2, 34px);
    gap: 5px;
  }
  .dpad button {
    padding: 0;
    font-size: 13px;
  }
  .hint {
    font-size: 12px;
    color: #94A3B8;
    text-align: center;
  }
</style>
</head>
<body>
<div class="card">
  <div class="header">
    <span class="title">SNAKE // WAIT MODE</span>
    <div class="scores">
      <span>Score: <strong id="score">0</strong></span>
      <span>Best: <strong id="best">0</strong></span>
    </div>
  </div>
  <canvas id="board" width="320" height="320" tabindex="0"></canvas>
  <div class="controls">
    <div class="dpad">
      <div></div>
      <button onclick="queueDir(0,-1)" title="Up">▲</button>
      <div></div>
      <button onclick="queueDir(-1,0)" title="Left">◀</button>
      <button onclick="queueDir(0,1)" title="Down">▼</button>
      <button onclick="queueDir(1,0)" title="Right">▶</button>
    </div>
    <button onclick="togglePause()" id="pauseBtn">Pause</button>
    <button onclick="resetGame()">Restart</button>
  </div>
  <div class="hint">Click the board &amp; use Arrow keys or WASD (walls wrap around)</div>
</div>

<script>
  const canvas = document.getElementById("board");
  const ctx = canvas.getContext("2d");
  const scoreEl = document.getElementById("score");
  const bestEl = document.getElementById("best");
  const pauseBtn = document.getElementById("pauseBtn");

  // Crisp HiDPI / Retina rendering
  const SIZE = 320;
  const DPR = window.devicePixelRatio || 1;
  canvas.width = SIZE * DPR;
  canvas.height = SIZE * DPR;
  ctx.scale(DPR, DPR);

  const GRID = 16;
  const CELL = SIZE / GRID;
  const STEP_MS = 105;
  const BEST_KEY = "social_face_finder_snake_best_v2";

  let best = Number(localStorage.getItem(BEST_KEY) || 0);
  bestEl.textContent = best;

  let snake, prevSnake, dir, dirQueue, food, score, paused, gameOver;
  let lastTick = 0;

  function randomFood() {
    while (true) {
      const fx = Math.floor(Math.random() * GRID);
      const fy = Math.floor(Math.random() * GRID);
      if (!snake.some(s => s.x === fx && s.y === fy)) return { x: fx, y: fy };
    }
  }

  function resetGame() {
    snake = [{ x: 8, y: 8 }, { x: 7, y: 8 }, { x: 6, y: 8 }];
    prevSnake = snake.map(s => ({ ...s }));
    dir = { x: 1, y: 0 };
    dirQueue = [];
    score = 0;
    paused = false;
    gameOver = false;
    lastTick = performance.now();
    pauseBtn.textContent = "Pause";
    scoreEl.textContent = "0";
    food = randomFood();
  }

  function queueDir(dx, dy) {
    if (gameOver) return;
    const lastPlanned = dirQueue.length ? dirQueue[dirQueue.length - 1] : dir;
    if (dx === -lastPlanned.x && dy === -lastPlanned.y) return;
    if (dx === lastPlanned.x && dy === lastPlanned.y) return;
    if (dirQueue.length < 2) dirQueue.push({ x: dx, y: dy });
  }

  function togglePause() {
    if (gameOver) { resetGame(); return; }
    paused = !paused;
    pauseBtn.textContent = paused ? "Resume" : "Pause";
    if (!paused) lastTick = performance.now();
  }

  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if (["arrowup", "arrowdown", "arrowleft", "arrowright", " "].includes(k)) {
      e.preventDefault();
    }
    if (k === "arrowup" || k === "w") queueDir(0, -1);
    else if (k === "arrowdown" || k === "s") queueDir(0, 1);
    else if (k === "arrowleft" || k === "a") queueDir(-1, 0);
    else if (k === "arrowright" || k === "d") queueDir(1, 0);
    else if (k === " ") togglePause();
  });

  function stepLogic() {
    if (dirQueue.length) {
      dir = dirQueue.shift();
    }
    prevSnake = snake.map(s => ({ ...s }));

    // Wrap around walls smoothly (no game over on edges)
    const nx = (snake[0].x + dir.x + GRID) % GRID;
    const ny = (snake[0].y + dir.y + GRID) % GRID;
    const head = { x: nx, y: ny };

    const willEat = head.x === food.x && head.y === food.y;
    const bodyToCheck = willEat ? snake : snake.slice(0, -1);

    // Game over ONLY if snake touches itself
    if (bodyToCheck.some(s => s.x === head.x && s.y === head.y)) {
      gameOver = true;
      return;
    }

    snake.unshift(head);
    if (willEat) {
      // Snake grows by 1 unit (tail not popped)
      score += 10;
      scoreEl.textContent = score;
      if (score > best) {
        best = score;
        bestEl.textContent = best;
        localStorage.setItem(BEST_KEY, String(best));
      }
      food = randomFood();
    } else {
      snake.pop();
    }
  }

  function lerpCoord(a, b, t) {
    // Avoid interpolating across wrap-around jumps
    if (Math.abs(b - a) > 1) return b;
    return a + (b - a) * t;
  }

  function draw(now) {
    if (!paused && !gameOver) {
      while (now - lastTick >= STEP_MS) {
        stepLogic();
        lastTick += STEP_MS;
        if (gameOver) break;
      }
    }

    const alpha = (paused || gameOver) ? 1 : Math.min(1, (now - lastTick) / STEP_MS);

    // Pure black background
    ctx.fillStyle = "#05070B";
    ctx.fillRect(0, 0, SIZE, SIZE);

    // Subtle dark-blue grid
    ctx.strokeStyle = "#0F172A";
    ctx.lineWidth = 1;
    for (let i = 1; i < GRID; i++) {
      ctx.beginPath();
      ctx.moveTo(i * CELL, 0);
      ctx.lineTo(i * CELL, SIZE);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, i * CELL);
      ctx.lineTo(SIZE, i * CELL);
      ctx.stroke();
    }

    // Glowing white/blue food dot
    const pulse = 0.34 + 0.04 * Math.sin(now * 0.008);
    ctx.save();
    ctx.shadowColor = "#3B82F6";
    ctx.shadowBlur = 12;
    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.arc(food.x * CELL + CELL / 2, food.y * CELL + CELL / 2, CELL * pulse, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();

    // Smoothly interpolated snake segments in white & blue shades
    for (let i = snake.length - 1; i >= 0; i--) {
      const curr = snake[i];
      const prev = prevSnake[Math.min(i, prevSnake.length - 1)] || curr;
      const ix = lerpCoord(prev.x, curr.x, alpha);
      const iy = lerpCoord(prev.y, curr.y, alpha);

      const pad = i === 0 ? 1.5 : 2.2;
      const w = CELL - pad * 2;
      const x = ix * CELL + pad;
      const y = iy * CELL + pad;

      if (i === 0) {
        ctx.fillStyle = "#FFFFFF";
      } else if (i < 4) {
        ctx.fillStyle = "#60A5FA";
      } else {
        ctx.fillStyle = "#2563EB";
      }

      ctx.beginPath();
      ctx.roundRect(x, y, w, w, 5);
      ctx.fill();
    }

    if (gameOver) {
      ctx.fillStyle = "rgba(5, 7, 11, 0.82)";
      ctx.fillRect(0, 0, SIZE, SIZE);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "700 20px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Game Over", SIZE / 2, SIZE / 2 - 10);
      ctx.font = "500 13px Inter, sans-serif";
      ctx.fillStyle = "#93C5FD";
      ctx.fillText("You touched yourself · Press Restart or Space", SIZE / 2, SIZE / 2 + 16);
    }

    requestAnimationFrame(draw);
  }

  resetGame();
  requestAnimationFrame(draw);
</script>
</body>
</html>
"""
