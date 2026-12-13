"""Mobile-friendly HTML5 Canvas Dino Runner mini-game (black, white, blue palette, Inter font)."""

DINO_GAME_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet" />
<style>
  * {
    box-sizing: border-box;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-tap-highlight-color: transparent;
    user-select: none;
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
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    width: 100%;
    max-width: 520px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.55);
  }
  .header {
    width: 100%;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 13px;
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
    width: 100%;
    height: auto;
    aspect-ratio: 480 / 200;
    touch-action: manipulation;
    outline: none;
  }
  .mobile-controls {
    width: 100%;
    display: grid;
    grid-template-columns: 1fr 1fr auto;
    gap: 8px;
  }
  button {
    background: #111827;
    color: #F8FAFC;
    border: 1px solid #1E293B;
    border-radius: 10px;
    padding: 12px 14px;
    cursor: pointer;
    font-size: 14px;
    font-weight: 600;
    touch-action: manipulation;
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.08s ease;
  }
  button:hover {
    background: #1E3A8A;
    border-color: #3B82F6;
  }
  button:active {
    transform: scale(0.97);
    background: #2563EB;
  }
  .jump-btn {
    background: #1E3A8A;
    border-color: #3B82F6;
    color: #FFFFFF;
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
    <span class="title">DINO RUNNER // MOBILE</span>
    <div class="scores">
      <span>Score: <strong id="score">0</strong></span>
      <span>Best: <strong id="best">0</strong></span>
    </div>
  </div>
  <canvas id="board" width="480" height="200" tabindex="0"></canvas>
  <div class="mobile-controls">
    <button class="jump-btn" id="jumpBtn" ontouchstart="handleJump(event)" onclick="handleJump(event)">▲ JUMP</button>
    <button id="duckBtn" ontouchstart="setDuck(true, event)" ontouchend="setDuck(false, event)" ontouchcancel="setDuck(false, event)" onmousedown="setDuck(true)" onmouseup="setDuck(false)" onmouseleave="setDuck(false)">▼ DUCK</button>
    <button onclick="resetGame()">Restart</button>
  </div>
  <div class="hint">Tap screen or Jump button on mobile · Space / ↑ / ↓ on keyboard</div>
</div>

<script>
  const canvas = document.getElementById("board");
  const ctx = canvas.getContext("2d");
  const scoreEl = document.getElementById("score");
  const bestEl = document.getElementById("best");

  const W = 480;
  const H = 200;
  const GROUND_Y = 164;
  const DPR = window.devicePixelRatio || 1;
  canvas.width = W * DPR;
  canvas.height = H * DPR;
  ctx.scale(DPR, DPR);

  const BEST_KEY = "social_face_finder_dino_best_v1";
  let best = Number(localStorage.getItem(BEST_KEY) || 0);
  bestEl.textContent = best;

  let dino, obstacles, stars, score, speed, gameOver, spawnTimer, lastTime, legPhase;

  function initStars() {
    stars = [];
    for (let i = 0; i < 24; i++) {
      stars.push({
        x: Math.random() * W,
        y: 16 + Math.random() * 90,
        r: 0.8 + Math.random() * 1.4,
        s: 0.15 + Math.random() * 0.25
      });
    }
  }

  function resetGame() {
    dino = {
      x: 52,
      y: GROUND_Y,
      vy: 0,
      w: 28,
      h: 36,
      duckH: 20,
      jumping: false,
      ducking: false
    };
    obstacles = [];
    score = 0;
    speed = 260; // px/sec
    gameOver = false;
    spawnTimer = 0.8;
    legPhase = 0;
    lastTime = performance.now();
    scoreEl.textContent = "0";
    initStars();
  }

  function jump() {
    if (gameOver) {
      resetGame();
      return;
    }
    if (!dino.jumping) {
      dino.vy = -490;
      dino.jumping = true;
      dino.ducking = false;
    }
  }

  function handleJump(e) {
    if (e) e.preventDefault();
    jump();
  }

  function setDuck(active, e) {
    if (e) e.preventDefault();
    if (gameOver) return;
    dino.ducking = active;
    if (active && dino.jumping) {
      // Fast-fall on mobile/keyboard duck
      dino.vy = Math.max(dino.vy, 280);
    }
  }

  canvas.addEventListener("touchstart", (e) => {
    e.preventDefault();
    jump();
  }, { passive: false });

  canvas.addEventListener("mousedown", () => {
    jump();
  });

  window.addEventListener("keydown", (e) => {
    const k = e.key.toLowerCase();
    if ([" ", "arrowup", "arrowdown"].includes(k)) e.preventDefault();
    if (k === " " || k === "arrowup" || k === "w") jump();
    else if (k === "arrowdown" || k === "s") setDuck(true);
  });

  window.addEventListener("keyup", (e) => {
    const k = e.key.toLowerCase();
    if (k === "arrowdown" || k === "s") setDuck(false);
  });

  function spawnObstacle() {
    const canFly = score >= 120 && Math.random() < 0.32;
    if (canFly) {
      const flyY = Math.random() < 0.5 ? GROUND_Y - 38 : GROUND_Y - 56;
      obstacles.push({
        type: "drone",
        x: W + 20,
        y: flyY,
        w: 30,
        h: 16
      });
    } else {
      const tall = Math.random() < 0.5;
      const h = tall ? 38 : 26;
      const w = tall ? 18 : 22;
      obstacles.push({
        type: "pillar",
        x: W + 20,
        y: GROUND_Y - h,
        w,
        h
      });
    }
  }

  function update(dt) {
    if (gameOver) return;

    speed = Math.min(540, 260 + score * 0.28);
    legPhase += dt * (speed / 28);

    // Dino physics
    if (dino.jumping) {
      dino.vy += 1450 * dt;
      dino.y += dino.vy * dt;
      if (dino.y >= GROUND_Y) {
        dino.y = GROUND_Y;
        dino.vy = 0;
        dino.jumping = false;
      }
    }

    // Parallax stars
    for (const st of stars) {
      st.x -= speed * st.s * dt;
      if (st.x < -4) st.x = W + 4;
    }

    // Spawn obstacles
    spawnTimer -= dt;
    if (spawnTimer <= 0) {
      spawnObstacle();
      const minGap = Math.max(0.62, 1.25 - (speed - 260) / 700);
      spawnTimer = minGap + Math.random() * 0.65;
    }

    // Move obstacles & check collisions
    const currH = (dino.ducking && !dino.jumping) ? dino.duckH : dino.h;
    const dinoBox = {
      x: dino.x + 4,
      y: dino.y - currH + 4,
      w: dino.w - 8,
      h: currH - 6
    };

    for (let i = obstacles.length - 1; i >= 0; i--) {
      const ob = obstacles[i];
      ob.x -= speed * dt;

      if (
        dinoBox.x < ob.x + ob.w - 3 &&
        dinoBox.x + dinoBox.w > ob.x + 3 &&
        dinoBox.y < ob.y + ob.h - 3 &&
        dinoBox.y + dinoBox.h > ob.y + 3
      ) {
        gameOver = true;
      }

      if (ob.x + ob.w < -20) {
        obstacles.splice(i, 1);
      }
    }

    score += dt * 15;
    const shownScore = Math.floor(score);
    scoreEl.textContent = shownScore;
    if (shownScore > best) {
      best = shownScore;
      bestEl.textContent = best;
      localStorage.setItem(BEST_KEY, String(best));
    }
  }

  function drawDino() {
    const h = (dino.ducking && !dino.jumping) ? dino.duckH : dino.h;
    const w = (dino.ducking && !dino.jumping) ? 36 : dino.w;
    const topY = dino.y - h;

    // Body
    ctx.fillStyle = "#FFFFFF";
    ctx.beginPath();
    ctx.roundRect(dino.x, topY, w, h - 6, 6);
    ctx.fill();

    // Eye (blue accent)
    ctx.fillStyle = "#2563EB";
    ctx.beginPath();
    ctx.arc(dino.x + w - 7, topY + 8, 2.5, 0, Math.PI * 2);
    ctx.fill();

    // Animated legs
    ctx.fillStyle = "#93C5FD";
    const step = dino.jumping ? 0 : Math.sin(legPhase) * 4;
    ctx.fillRect(dino.x + 5, dino.y - 6 + (step > 0 ? -step : 0), 5, 6);
    ctx.fillRect(dino.x + w - 12, dino.y - 6 + (step < 0 ? step : 0), 5, 6);
  }

  function draw(now) {
    const dt = Math.min(0.05, (now - lastTime) / 1000);
    lastTime = now;
    update(dt);

    // Pure black sky
    ctx.fillStyle = "#05070B";
    ctx.fillRect(0, 0, W, H);

    // Subtle blue stars
    ctx.fillStyle = "#1E3A8A";
    for (const st of stars) {
      ctx.beginPath();
      ctx.arc(st.x, st.y, st.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // Ground line
    ctx.strokeStyle = "#2563EB";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(0, GROUND_Y);
    ctx.lineTo(W, GROUND_Y);
    ctx.stroke();

    // Obstacles in blue shades
    for (const ob of obstacles) {
      if (ob.type === "drone") {
        ctx.fillStyle = "#60A5FA";
        ctx.beginPath();
        ctx.roundRect(ob.x, ob.y, ob.w, ob.h, 5);
        ctx.fill();
        ctx.fillStyle = "#FFFFFF";
        ctx.fillRect(ob.x + 6, ob.y + 5, 6, 4);
      } else {
        ctx.fillStyle = "#3B82F6";
        ctx.beginPath();
        ctx.roundRect(ob.x, ob.y, ob.w, ob.h, 4);
        ctx.fill();
        ctx.fillStyle = "#93C5FD";
        ctx.fillRect(ob.x + 4, ob.y + 4, 3, ob.h - 8);
      }
    }

    drawDino();

    if (gameOver) {
      ctx.fillStyle = "rgba(5, 7, 11, 0.80)";
      ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = "700 20px Inter, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Game Over", W / 2, H / 2 - 8);
      ctx.font = "500 13px Inter, sans-serif";
      ctx.fillStyle = "#93C5FD";
      ctx.fillText("Tap screen, Jump, or Space to play again", W / 2, H / 2 + 16);
    }

    requestAnimationFrame(draw);
  }

  resetGame();
  requestAnimationFrame(draw);
</script>
</body>
</html>
"""
