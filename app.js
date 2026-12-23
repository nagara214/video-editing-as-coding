(() => {
  const demoVideo = document.getElementById('demo-video');
  const appVideos = [...document.querySelectorAll('.app-video')];

  function setupPlaybackSpeed(container, getVideos) {
    const control = container.querySelector('[data-playback-speed]');
    if (!control) return () => {};
    function applySpeed() {
      const speed = Number(control.value);
      for (const v of getVideos()) {
        v.defaultPlaybackRate = speed;
        v.playbackRate = speed;
      }
    }
    control.addEventListener('change', applySpeed);
    control.closest('label').hidden = false;
    return applySpeed;
  }

  setupPlaybackSpeed(document.getElementById('demo'), () => [demoVideo])();

  // Pause other standalone videos when one plays
  const standalone = [demoVideo, ...appVideos];
  const allGalleryPauseFns = [];

  for (const vid of standalone) {
    vid.addEventListener('play', () => {
      for (const other of standalone) {
        if (other !== vid) other.pause();
      }
      for (const pauseFn of allGalleryPauseFns) pauseFn();
    });
  }

  // Copy BibTeX (matching JanusWorld)
  const copyBibtex = document.querySelector('[data-copy-bib]');
  if (copyBibtex) {
    copyBibtex.addEventListener('click', async () => {
      const citation = document.getElementById('citation-bibtex').textContent;
      const status = document.querySelector('[data-copy-status]');
      try {
        await navigator.clipboard.writeText(citation);
        status.textContent = 'Copied';
      } catch {
        const ta = document.createElement('textarea');
        ta.value = citation;
        ta.setAttribute('readonly', '');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        document.body.append(ta);
        ta.select();
        document.execCommand('copy');
        ta.remove();
        status.textContent = 'Copied';
      }
      window.setTimeout(() => { status.textContent = ''; }, 1800);
    });
  }

  function ordinaryClick(event) {
    return event.button === 0 && !event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey;
  }

  function formatSec(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '0.0s';
    return `${sec.toFixed(1)}s`;
  }

  function createSplitFigure({ title, rightLabel, leftSrc, rightSrc, isOurs, initialSplit = 58 }) {
    const fig = document.createElement('figure');
    fig.className = `tile-figure${isOurs ? ' is-ours' : ''}`;

    const head = document.createElement('div');
    head.className = 'tile-head';
    head.innerHTML = `<span class="tile-title">${title}</span><span class="tile-sub">${title} ↔ ${rightLabel}</span>`;
    fig.append(head);

    const stage = document.createElement('div');
    stage.className = 'split-stage';
    stage.style.setProperty('--split', `${initialSplit}%`);
    stage.setAttribute('role', 'slider');
    stage.setAttribute('tabindex', '0');
    stage.setAttribute('aria-label', `Compare ${title} and ${rightLabel}`);
    stage.setAttribute('aria-valuemin', '0');
    stage.setAttribute('aria-valuemax', '100');
    stage.setAttribute('aria-valuenow', String(initialSplit));

    const vLeft = document.createElement('video');
    vLeft.className = 'layer-left';
    vLeft.src = leftSrc;
    vLeft.muted = true;
    vLeft.loop = true;
    vLeft.playsInline = true;
    vLeft.preload = 'auto';

    const vRight = document.createElement('video');
    vRight.className = 'layer-right';
    vRight.src = rightSrc;
    vRight.muted = true;
    vRight.loop = true;
    vRight.playsInline = true;
    vRight.preload = 'auto';

    const tagLeft = document.createElement('span');
    tagLeft.className = 'split-tag left';
    tagLeft.textContent = title;

    const tagRight = document.createElement('span');
    tagRight.className = 'split-tag right';
    tagRight.textContent = rightLabel;

    const divider = document.createElement('div');
    divider.className = 'split-divider';
    divider.innerHTML = '<span class="split-knob" aria-hidden="true">‹ ›</span>';

    stage.append(vLeft, vRight, tagLeft, tagRight, divider);
    fig.append(stage);

    let pct = initialSplit;
    function setSplit(nextPct) {
      pct = Math.max(0, Math.min(100, nextPct));
      stage.style.setProperty('--split', `${pct.toFixed(2)}%`);
      stage.setAttribute('aria-valuenow', String(Math.round(pct)));
      // Fade corner tags subtly when pushed off-side
      tagLeft.style.opacity = pct < 12 ? '0.2' : '1';
      tagRight.style.opacity = pct > 88 ? '0.2' : '1';
    }

    function updateFromClientX(clientX) {
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0) return;
      const ratio = ((clientX - rect.left) / rect.width) * 100;
      setSplit(ratio);
    }

    let dragging = false;
    stage.addEventListener('pointerdown', (e) => {
      dragging = true;
      stage.classList.add('is-dragging');
      stage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    });
    stage.addEventListener('pointermove', (e) => {
      if (!dragging) return;
      updateFromClientX(e.clientX);
    });
    const endDrag = (e) => {
      if (!dragging) return;
      dragging = false;
      stage.classList.remove('is-dragging');
      if (stage.hasPointerCapture(e.pointerId)) {
        stage.releasePointerCapture(e.pointerId);
      }
    };
    stage.addEventListener('pointerup', endDrag);
    stage.addEventListener('pointercancel', endDrag);

    stage.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft') { e.preventDefault(); setSplit(pct - 5); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); setSplit(pct + 5); }
      else if (e.key === 'Home') { e.preventDefault(); setSplit(0); }
      else if (e.key === 'End') { e.preventDefault(); setSplit(100); }
    });

    return { figure: fig, videos: [vLeft, vRight] };
  }

  function createBaselineFigure(label, src) {
    const fig = document.createElement('figure');
    fig.className = 'baseline-figure';
    const cap = document.createElement('figcaption');
    cap.textContent = label;
    const v = document.createElement('video');
    v.src = src;
    v.muted = true;
    v.loop = true;
    v.playsInline = true;
    v.preload = 'auto';
    fig.append(cap, v);
    return { figure: fig, video: v };
  }

  function initGallery({ groupId, cases, includeBaselines }) {
    const group = document.getElementById(groupId);
    if (!group || !cases || !cases.length) return;

    const strip = group.querySelector('.scene-strip');
    const controls = group.querySelector('.scene-scroll');
    const [leftBtn, rightBtn] = controls.querySelectorAll('button');
    const panel = group.querySelector('.comparison-panel');
    const titleEl = panel.querySelector('.selected-scene');
    const promptEl = panel.querySelector('.selected-prompt');
    const modelsEl = panel.querySelector('.models');
    const scrubber = panel.querySelector('[data-scrubber]');
    const timeEl = panel.querySelector('[data-time]');

    let currentVideos = [];
    let selectedCard = null;
    let userPaused = false;
    let isVisible = false;
    let scrubbing = false;
    let rafId = null;

    const applySpeed = setupPlaybackSpeed(panel, () => currentVideos);

    // Build horizontal thumbnail strip
    const cards = cases.map((item) => {
      const a = document.createElement('a');
      a.className = 'scene';
      a.href = item.videos.ours;
      a.setAttribute('aria-controls', panel.id);
      a.innerHTML = `<img src="${item.thumb}" width="480" height="270" loading="lazy" alt="${item.title}"><span class="scene-label">${item.title}</span>`;
      a.dataset.id = item.id;
      strip.append(a);
      return a;
    });

    function playAll(fromStart = false) {
      applySpeed();
      if (fromStart) {
        for (const v of currentVideos) {
          try { v.currentTime = 0; } catch {}
        }
      }
      // Pause standalone demos when gallery plays manually
      if (fromStart) {
        for (const s of standalone) s.pause();
      }
      for (const v of currentVideos) {
        v.play().catch(() => {});
      }
    }

    function pauseAll() {
      for (const v of currentVideos) v.pause();
    }

    allGalleryPauseFns.push(() => {
      pauseAll();
    });

    function syncTick() {
      if (currentVideos.length && !scrubbing) {
        const master = currentVideos[0];
        const dur = master.duration;
        if (Number.isFinite(dur) && dur > 0) {
          const t = master.currentTime;
          scrubber.value = String(Math.round((t / dur) * 1000));
          timeEl.textContent = `${formatSec(t)} / ${formatSec(dur)}`;
          if (!master.paused) {
            for (let i = 1; i < currentVideos.length; i++) {
              const v = currentVideos[i];
              if (v.readyState >= 2 && Number.isFinite(v.duration) && v.duration > 0) {
                const target = Math.min(t, v.duration - 0.02);
                if (Math.abs(v.currentTime - target) > 0.08) {
                  v.currentTime = target;
                }
              }
            }
          }
        }
      }
      rafId = window.requestAnimationFrame(syncTick);
    }

    function selectCase(idx, autoStart = true) {
      const item = cases[idx];
      const card = cards[idx];
      if (!item || card === selectedCard) return;

      selectedCard?.removeAttribute('aria-current');
      selectedCard = card;
      card.setAttribute('aria-current', 'true');
      titleEl.textContent = item.title;
      promptEl.textContent = item.prompt;

      // Release previous videos cleanly (matching JanusWorld)
      for (const v of currentVideos) {
        v.pause();
        v.removeAttribute('src');
        v.load();
      }
      currentVideos = [];
      scrubber.value = '0';
      timeEl.textContent = '0.0s / 0.0s';

      const frag = document.createDocumentFragment();

      const pairGrid = document.createElement('div');
      pairGrid.className = 'split-pair-grid';

      const srcSplit = createSplitFigure({
        title: 'Source',
        rightLabel: 'Reconstructed 3D',
        leftSrc: item.videos.source,
        rightSrc: item.videos.recon_wm,
        isOurs: false,
        initialSplit: 58
      });
      const oursSplit = createSplitFigure({
        title: 'Ours',
        rightLabel: 'Edited 3D',
        leftSrc: item.videos.ours,
        rightSrc: item.videos.edited_wm,
        isOurs: true,
        initialSplit: 58
      });
      pairGrid.append(srcSplit.figure, oursSplit.figure);
      frag.append(pairGrid);
      currentVideos.push(...srcSplit.videos, ...oursSplit.videos);

      if (includeBaselines) {
        const baseBlock = document.createElement('div');
        baseBlock.className = 'baselines-block';
        const baseTitle = document.createElement('div');
        baseTitle.className = 'baselines-label';
        baseTitle.textContent = 'Baseline Comparisons';
        const baseGrid = document.createElement('div');
        baseGrid.className = 'baselines-grid';

        const baselines = [
          ['ThinkV2V', item.videos.thinkv2v],
          ['Bernini-R-14B', item.videos.bernini],
          ['I2VT-14B', item.videos.i2vt],
          ['MiniMax H3', item.videos.h3]
        ];
        for (const [label, src] of baselines) {
          const b = createBaselineFigure(label, src);
          baseGrid.append(b.figure);
          currentVideos.push(b.video);
        }
        baseBlock.append(baseTitle, baseGrid);
        frag.append(baseBlock);
      }

      modelsEl.replaceChildren(frag);
      applySpeed();

      if (autoStart && isVisible && !userPaused) {
        playAll(false);
      }
    }

    function revealCard(card) {
      const rail = strip.getBoundingClientRect();
      const box = card.getBoundingClientRect();
      if (box.left < rail.left) strip.scrollBy({ left: box.left - rail.left });
      if (box.right > rail.right) strip.scrollBy({ left: box.right - rail.right });
    }

    function updateScrollButtons() {
      leftBtn.disabled = strip.scrollLeft < 2;
      rightBtn.disabled = strip.scrollWidth - strip.clientWidth - strip.scrollLeft < 2;
    }

    for (const btn of [leftBtn, rightBtn]) {
      btn.addEventListener('click', () => {
        strip.scrollBy({ left: Number(btn.dataset.scroll) * strip.clientWidth * 0.82 });
      });
    }
    strip.addEventListener('scroll', updateScrollButtons, { passive: true });
    new ResizeObserver(updateScrollButtons).observe(strip);

    cards.forEach((card, idx) => {
      card.addEventListener('click', (e) => {
        if (!ordinaryClick(e)) return;
        e.preventDefault();
        userPaused = false;
        selectCase(idx, true);
        revealCard(card);
        playAll(true);
      });
    });

    strip.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      const cur = cards.indexOf(e.target);
      const nextIdx = cur + (e.key === 'ArrowLeft' ? -1 : 1);
      if (cur < 0 || !cards[nextIdx]) return;
      e.preventDefault();
      cards[nextIdx].focus({ preventScroll: true });
      userPaused = false;
      selectCase(nextIdx, true);
      revealCard(cards[nextIdx]);
      playAll(true);
    });

    panel.querySelector('[data-play-views]').addEventListener('click', () => {
      userPaused = false;
      playAll(true);
    });
    panel.querySelector('[data-pause-views]').addEventListener('click', () => {
      userPaused = true;
      pauseAll();
    });

    scrubber.addEventListener('pointerdown', () => { scrubbing = true; });
    scrubber.addEventListener('input', () => {
      const master = currentVideos[0];
      if (!master || !Number.isFinite(master.duration) || master.duration <= 0) return;
      const frac = Number(scrubber.value) / 1000;
      const targetT = frac * master.duration;
      timeEl.textContent = `${formatSec(targetT)} / ${formatSec(master.duration)}`;
      for (const v of currentVideos) {
        if (Number.isFinite(v.duration) && v.duration > 0) {
          v.currentTime = Math.min(targetT, v.duration - 0.02);
        }
      }
    });
    const endScrub = () => { scrubbing = false; };
    scrubber.addEventListener('pointerup', endScrub);
    scrubber.addEventListener('change', endScrub);

    // Auto-play muted when scrolled into view, pause when scrolled away
    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        isVisible = entry.isIntersecting;
        if (isVisible && !userPaused) {
          playAll(false);
        } else if (!isVisible) {
          pauseAll();
        }
      }
    }, { threshold: 0.18 });
    observer.observe(panel);

    selectCase(0, false);
    panel.hidden = false;
    controls.hidden = false;
    updateScrollButtons();
    if (!rafId) rafId = window.requestAnimationFrame(syncTick);
  }

  initGallery({
    groupId: 'compare-group',
    cases: window.COMPARE_CASES,
    includeBaselines: true
  });

  initGallery({
    groupId: 'more-group',
    cases: window.MORE_CASES,
    includeBaselines: false
  });

  // Quantitative benchmark table tabs
  const benchTabs = [...document.querySelectorAll('.bench-tab')];
  const benchPanels = [...document.querySelectorAll('.bench-panel')];
  if (benchTabs.length) {
    benchTabs.forEach((tab) => {
      tab.addEventListener('click', () => {
        const targetId = tab.getAttribute('aria-controls');
        for (const t of benchTabs) {
          t.setAttribute('aria-selected', String(t === tab));
        }
        for (const p of benchPanels) {
          p.hidden = p.id !== targetId;
        }
      });
    });
  }
})();
