/* ==========================================================================
   NoteLens · Spatial Glass OS — Pure Ambient Interaction (B)
   Pinpoint Harp-String Pluck with Slow Resonant Sway, Outward Traveling
   After-Waves (余波扩散震动) & Delicate Micro Droplet Ripples.
   Zero functional clutter, zero idle CPU, prefers-reduced-motion aware.
   ========================================================================== */
(function () {
  "use strict";

  const reduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  class GhostStaffEngine {
    constructor(canvas, opts = {}) {
      this.canvas = canvas;
      this.ctx = canvas.getContext("2d");
      this.mode = opts.mode || "home"; // "home" | "studio"
      this.width = 0;
      this.height = 0;
      this.baseY = 0;
      this.dpr = Math.min(window.devicePixelRatio || 1, 2);

      // 5 slow-swaying resonant staff strings with traveling after-wave packets
      this.lines = Array.from({ length: 5 }, (_, idx) => ({
        idx,
        offset: (idx - 2) * 18,
        amp: 0,
        vel: 0,
        bendX: 0.5,
        lastPluckAt: 0,
        waves: [], // { x0, amp, age }
      }));
      this.ripples = [];
      this.pointer = { x: -999, y: -999, prevX: -999, prevY: -999, prevTime: 0, inside: false };
      this.rafId = 0;
      this.active = false;
      this.phase = 0;

      this._resize = this._resize.bind(this);
      this._tick = this._tick.bind(this);

      this._resize();
      window.addEventListener("resize", this._resize);
      if (typeof ResizeObserver !== "undefined" && canvas.parentElement) {
        this._ro = new ResizeObserver(this._resize);
        this._ro.observe(canvas.parentElement);
      }

      const host = canvas.parentElement;
      if (host && this.mode === "home" && !reduced) {
        host.addEventListener("pointermove", (ev) => {
          const r = canvas.getBoundingClientRect();
          if (!r.width || !r.height) return;
          const now = performance.now();
          const x = ev.clientX - r.left;
          const y = ev.clientY - r.top;
          if (!this.pointer.inside) {
            this.pointer.x = x;
            this.pointer.y = y;
            this.pointer.prevX = x;
            this.pointer.prevY = y;
            this.pointer.prevTime = now;
            this.pointer.inside = true;
            return;
          }
          const prevX = this.pointer.x;
          const prevY = this.pointer.y;
          const rawDt = now - (this.pointer.prevTime || now);
          // If pointer rested before starting a fresh stroke, use a 16ms frame step so quick flicks aren't dampened
          const dt = rawDt > 100 ? 16 : Math.max(4, rawDt);
          this.pointer.prevX = prevX;
          this.pointer.prevY = prevY;
          this.pointer.x = x;
          this.pointer.y = y;
          this.pointer.prevTime = now;

          if (ev.target && ev.target.closest && ev.target.closest(".sp-halo")) {
            return;
          }

          if (this._handlePointerPluck(x, y, prevX, prevY, dt, now)) {
            this.wake();
          }
        });

        host.addEventListener("pointerdown", (ev) => {
          if (ev.target && ev.target.closest && ev.target.closest("button, a, input, label, select, .sp-halo, .sp-guide-strip, .seg, .sp-mode-notice")) {
            return;
          }
          const r = canvas.getBoundingClientRect();
          const x = ev.clientX - r.left;
          const y = ev.clientY - r.top;
          let hit = false;
          for (const ln of this.lines) {
            const y0 = this._getLineY(ln.idx);
            const dy = y - y0;
            if (Math.abs(dy) < 6) {
              const dir = dy >= 0 ? -1 : 1;
              ln.bendX = Math.max(0.05, Math.min(0.95, x / Math.max(1, this.width)));
              ln.amp = Math.max(-13.5, Math.min(13.5, ln.amp + dir * 7.5));
              ln.vel += dir * 2.6;
              this._spawnStringWave(ln, x, dir * 7.5);
              this.spawnRipple(x, y0, 0.22, 34);
              hit = true;
            }
          }
          if (hit) this.wake();
        });

        host.addEventListener("pointerleave", () => {
          this.pointer.inside = false;
        });
      }

      // Sync once layout settles so baseY locks dead-center onto .sp-halo
      requestAnimationFrame(this._resize);
      setTimeout(this._resize, 180);
    }

    _computeBaseY() {
      if (this.mode === "studio") return this.height * 0.84;
      const halo = document.querySelector("#rosterDropzone .sp-halo");
      if (halo) {
        const cr = this.canvas.getBoundingClientRect();
        const hr = halo.getBoundingClientRect();
        if (cr.height > 0 && hr.height > 0) {
          return (hr.top + hr.height / 2) - cr.top;
        }
      }
      return this.height * 0.38;
    }

    _getLineY(idx) {
      const spacing = this.mode === "studio" ? 14 : 18;
      return this.baseY + (idx - 2) * spacing;
    }

    _spawnStringWave(ln, x0, amp) {
      if (ln.waves.length >= 3) ln.waves.shift();
      ln.waves.push({ x0, amp, age: 0 });
    }

    _handlePointerPluck(x, y, prevX, prevY, dt, now) {
      const dxMove = x - prevX;
      const dyMove = y - prevY;
      // Only vibrate when cursor genuinely moves vertically across a string (never on hover/rest)
      if (Math.abs(dyMove) < 0.3) return false;

      // Velocity in px/ms: slow glide (~0.08 px/ms) -> gentle micro-ripple; fast sweep (>=1.2 px/ms) -> full pluck
      const vy = Math.abs(dyMove) / dt;
      const vTotal = Math.hypot(dxMove, dyMove) / dt;
      const vEff = Math.max(vy, vTotal * 0.6);
      const norm = Math.max(0, Math.min(1, (vEff - 0.04) / 1.25));
      const k = Math.pow(norm, 0.78);

      let pluckedAny = false;
      for (const ln of this.lines) {
        const y0 = this._getLineY(ln.idx);
        const prevDist = prevY - y0;
        const dist = y - y0;

        const crossed = (prevDist < 0 && dist >= 0) || (prevDist > 0 && dist <= 0);
        if (!crossed || now - ln.lastPluckAt < 95) continue;

        ln.lastPluckAt = now;
        const denom = Math.abs(prevDist) + Math.abs(dist);
        const tCross = denom > 1e-4 ? Math.abs(prevDist) / denom : 0.5;
        const crossX = prevX + dxMove * tCross;
        ln.bendX = Math.max(0.04, Math.min(0.96, crossX / Math.max(1, this.width)));

        const dir = dyMove >= 0 ? 1 : -1;
        const targetAmp = 2.0 + k * 10.0;       // slow: ~2.2px micro-ripple | fast: ~12px full sway
        const targetVel = 0.55 + k * 3.1;
        const waveAmp = 1.6 + k * 8.0;          // slow: gentle soft after-wave | fast: rich traveling wave
        const rippleAlpha = 0.09 + k * 0.14;
        const rippleMaxR = 16 + k * 20;         // slow: tiny 16px droplet | fast: 36px crisp ring

        ln.amp = Math.max(-13.5, Math.min(13.5, dir * targetAmp));
        ln.vel = dir * targetVel;
        this._spawnStringWave(ln, crossX, dir * waveAmp);
        this.spawnRipple(crossX, y0, rippleAlpha, rippleMaxR);
        pluckedAny = true;
      }
      return pluckedAny;
    }

    _resize() {
      const parent = this.canvas.parentElement;
      if (!parent) return;
      const r = parent.getBoundingClientRect();
      if (r.width < 10 || r.height < 10) return;
      this.width = r.width;
      this.height = r.height;
      this.baseY = this._computeBaseY();
      this.canvas.width = Math.round(r.width * this.dpr);
      this.canvas.height = Math.round(r.height * this.dpr);
      this.ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
      this._draw(0);
    }

    spawnRipple(x, y, alpha = 0.20, maxR = 34) {
      if (reduced) return;
      if (this.ripples.length > 6) this.ripples.shift();
      this.ripples.push({ x, y, r: 2.5, maxR, alpha });
    }

    wake() {
      if (reduced || this.active) return;
      this.active = true;
      this.rafId = requestAnimationFrame(this._tick);
    }

    _isStudioPlaying() {
      const viz = document.getElementById("previewWaveViz");
      return Boolean(viz && viz.classList.contains("is-playing"));
    }

    _tick() {
      this.phase += 0.032;
      const playing = this.mode === "studio" && this._isStudioPlaying();
      let stillMoving = playing;

      if (this.mode === "home") {
        this.baseY = this._computeBaseY();
      }

      for (const ln of this.lines) {
        if (playing) {
          const targetAmp = Math.sin(this.phase * 1.2 + ln.idx * 0.65) * 7;
          ln.vel = (ln.vel + (targetAmp - ln.amp) * 0.08) * 0.88;
          ln.amp += ln.vel;
          ln.bendX = 0.5 + Math.sin(this.phase * 0.55) * 0.16;
        } else {
          // Slow, graceful cello/harp string oscillation with long lingering sustain
          const stiffness = 0.056;
          const damping = 0.952;
          ln.vel = (ln.vel + (0 - ln.amp) * stiffness) * damping;
          ln.amp = Math.max(-13.5, Math.min(13.5, ln.amp + ln.vel));
          if (Math.abs(ln.amp) > 0.06 || Math.abs(ln.vel) > 0.05) {
            stillMoving = true;
          } else {
            ln.amp = 0;
            ln.vel = 0;
          }
        }

        // Advance outward traveling after-waves along the string
        for (let i = ln.waves.length - 1; i >= 0; i--) {
          const wv = ln.waves[i];
          wv.age += 1;
          if (wv.age > 115) {
            ln.waves.splice(i, 1);
          } else {
            stillMoving = true;
          }
        }
      }

      // Advance delicate micro droplet ripples
      for (let i = this.ripples.length - 1; i >= 0; i--) {
        const rp = this.ripples[i];
        rp.r += 1.05;
        rp.alpha *= 0.946;
        if (rp.r >= rp.maxR || rp.alpha < 0.008) {
          this.ripples.splice(i, 1);
        } else {
          stillMoving = true;
        }
      }

      this._draw(playing ? 1 : 0);

      if (stillMoving) {
        this.rafId = requestAnimationFrame(this._tick);
      } else {
        this.active = false;
      }
    }

    _evalLineDy(ln, x, bx, sigma) {
      let dy = 0;
      // 1. Local resonant standing sway right at the pinpoint pluck spot
      if (Math.abs(ln.amp) >= 0.06) {
        const dx = x - bx;
        const twoSigmaSq = 2 * sigma * sigma;
        const env = Math.exp(-(dx * dx) / twoSigmaSq);
        dy += ln.amp * env;
      }
      // 2. Traveling after-wave ripples spreading smoothly left & right along the string
      for (let i = 0; i < ln.waves.length; i++) {
        const wv = ln.waves[i];
        const front = wv.age * 4.3;
        const d = Math.abs(x - wv.x0);
        const pktW = 32 + wv.age * 0.44;
        const diff = d - front;
        const env = Math.exp(-(diff * diff) / (2 * pktW * pktW));
        const fade = Math.exp(-wv.age * 0.028) * Math.exp(-d / 420);
        const osc = Math.cos(diff * 0.068 - wv.age * 0.11);
        dy += wv.amp * env * fade * osc;
      }
      return dy;
    }

    _draw(playingBoost) {
      const ctx = this.ctx;
      const w = this.width;
      const h = this.height;
      if (!w || !h) return;

      ctx.clearRect(0, 0, w, h);

      const sigma = this.mode === "studio" ? 110 : 21;

      const grad = ctx.createLinearGradient(0, 0, w, 0);
      grad.addColorStop(0.0, "rgba(13, 148, 136, 0)");
      grad.addColorStop(0.16, "rgba(13, 148, 136, 0.56)");
      grad.addColorStop(0.78, "rgba(56, 189, 248, 0.60)");
      grad.addColorStop(1.0, "rgba(13, 148, 136, 0)");

      for (const ln of this.lines) {
        const y0 = this._getLineY(ln.idx);
        const bx = w * ln.bendX;
        const hasWave = ln.waves.length > 0;
        const waveEnergy = hasWave
          ? Math.min(1, Math.max(...ln.waves.map((wv) => Math.exp(-wv.age * 0.03) * Math.abs(wv.amp) / 9)))
          : 0;
        const energy = Math.min(1, Math.max(Math.abs(ln.amp) / 11, waveEnergy * 0.85));
        const baseAlpha = this.mode === "studio" ? (playingBoost ? 0.22 : 0.10) : (ln.idx === 2 ? 0.24 : 0.14);
        const alpha = Math.min(0.60, baseAlpha + energy * 0.36);

        ctx.save();
        ctx.strokeStyle = grad;
        ctx.globalAlpha = alpha;
        ctx.lineWidth = (ln.idx === 2 ? 1.35 : 1.0) + energy * 0.55;
        ctx.beginPath();

        if (Math.abs(ln.amp) < 0.06 && !hasWave) {
          ctx.moveTo(0, y0);
          ctx.lineTo(w, y0);
        } else {
          const steps = 110;
          for (let s = 0; s <= steps; s++) {
            const x = (w * s) / steps;
            const dy = this._evalLineDy(ln, x, bx, sigma);
            if (s === 0) ctx.moveTo(x, y0 + dy);
            else ctx.lineTo(x, y0 + dy);
          }
        }
        ctx.stroke();

        // Delicate resonant harmonic shimmer trail during active vibration
        if (this.mode === "home" && energy > 0.14) {
          ctx.globalAlpha = energy * 0.18;
          ctx.lineWidth = 0.85;
          ctx.beginPath();
          const steps = 84;
          for (let s = 0; s <= steps; s++) {
            const x = (w * s) / steps;
            const dy = -this._evalLineDy(ln, x, bx, sigma) * 0.48;
            if (s === 0) ctx.moveTo(x, y0 + dy);
            else ctx.lineTo(x, y0 + dy);
          }
          ctx.stroke();
        }
        ctx.restore();
      }

      // Draw subtle, small droplet rings right where pointer touched a string
      for (const rp of this.ripples) {
        ctx.save();
        ctx.strokeStyle = `rgba(13, 148, 136, ${rp.alpha.toFixed(3)})`;
        ctx.lineWidth = 0.9;
        ctx.beginPath();
        ctx.arc(rp.x, rp.y, rp.r, 0, Math.PI * 2);
        ctx.stroke();

        if (rp.r > 11) {
          ctx.strokeStyle = `rgba(56, 189, 248, ${(rp.alpha * 0.45).toFixed(3)})`;
          ctx.lineWidth = 0.7;
          ctx.beginPath();
          ctx.arc(rp.x, rp.y, rp.r * 0.55, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.restore();
      }
    }
  }

  function bootAmbient() {
    const homeCanvas = document.getElementById("nlAmbientHome");
    if (homeCanvas) {
      window.__nlHomeAmbient = new GhostStaffEngine(homeCanvas, { mode: "home" });
    }
    const studioCanvas = document.getElementById("nlAmbientStudio");
    if (studioCanvas) {
      const studioEng = new GhostStaffEngine(studioCanvas, { mode: "studio" });
      window.__nlStudioAmbient = studioEng;
      const viz = document.getElementById("previewWaveViz");
      if (viz) {
        new MutationObserver(() => {
          if (viz.classList.contains("is-playing")) studioEng.wake();
        }).observe(viz, { attributes: true, attributeFilter: ["class"] });
      }
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", bootAmbient);
  } else {
    bootAmbient();
  }
})();
