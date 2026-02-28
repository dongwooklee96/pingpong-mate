let pollInterval = null;

function showGame(data) {
  document.getElementById('config-panel').classList.add('hidden');
  const gameView = document.getElementById('game-view');
  gameView.classList.add('active');

  // display:none 상태에서 MJPEG 스트림이 끊길 수 있으므로 재연결
  const img = document.getElementById('camera-stream');
  img.src = '/video_feed?' + Date.now();

  renderScore(data);
  startPolling();
}

async function startGame() {
  const p1Name = document.getElementById('p1-name').value.trim() || 'Player 1';
  const p2Name = document.getElementById('p2-name').value.trim() || 'Player 2';
  const setsToWin = parseInt(document.getElementById('sets-to-win').value);
  const pointsPerSet = parseInt(document.getElementById('points-per-set').value);

  const localState = {
    p1_name: p1Name,
    p2_name: p2Name,
    p1_points: 0,
    p2_points: 0,
    p1_sets: 0,
    p2_sets: 0,
    set_history: [],
    game_winner: null,
  };

  try {
    const resp = await fetch('/score/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        p1_name: p1Name,
        p2_name: p2Name,
        sets_to_win: setsToWin,
        points_per_set: pointsPerSet,
      }),
    });
    const data = await resp.json();
    showGame(data);
  } catch (e) {
    console.warn('Server unreachable, showing game with local state:', e);
    showGame(localState);
  }
}

function showConfig() {
  stopPolling();
  document.getElementById('game-view').classList.remove('active');
  document.getElementById('winner-banner').classList.add('hidden');
  document.getElementById('config-panel').classList.remove('hidden');
}

async function addPoint(player) {
  try {
    const resp = await fetch('/score/point', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ player }),
    });
    const data = await resp.json();
    renderScore(data);
  } catch (e) {
    console.warn('addPoint failed:', e);
  }
}

async function resetGame() {
  try {
    const resp = await fetch('/score/reset', { method: 'POST' });
    const data = await resp.json();
    renderScore(data);
  } catch (e) {
    console.warn('resetGame failed:', e);
  }
}

function renderScore(d) {
  document.getElementById('sb-p1-name').textContent = d.p1_name;
  document.getElementById('sb-p2-name').textContent = d.p2_name;
  document.getElementById('sb-p1-sets').textContent = d.p1_sets;
  document.getElementById('sb-p2-sets').textContent = d.p2_sets;
  document.getElementById('sb-p1-points').textContent = d.p1_points;
  document.getElementById('sb-p2-points').textContent = d.p2_points;

  const currentSet = d.set_history.length + 1;
  document.getElementById('set-label').textContent = currentSet + '세트';

  const historyEl = document.getElementById('set-history');
  historyEl.innerHTML = d.set_history
    .map((s, i) => `<div>${i + 1}세트: ${s[0]} – ${s[1]}</div>`)
    .join('');

  const banner = document.getElementById('winner-banner');
  if (d.game_winner) {
    const winnerName = d.game_winner === 1 ? d.p1_name : d.p2_name;
    banner.textContent = '🏆 ' + winnerName + ' 승리!';
    banner.classList.remove('hidden');
  } else {
    banner.classList.add('hidden');
  }
}

function startPolling() {
  stopPolling();
  pollInterval = setInterval(async () => {
    try {
      const resp = await fetch('/score');
      const data = await resp.json();
      renderScore(data);
    } catch (e) {
      // silent fail during polling
    }
  }, 1000);
}

function stopPolling() {
  if (pollInterval) {
    clearInterval(pollInterval);
    pollInterval = null;
  }
}
