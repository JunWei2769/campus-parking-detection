"""Separate slot-calibration demo for the E5·11 parking model.

This is intentionally a standalone experiment in `prototype_calibrated/`; it does not
modify `prototype/app.py`.

Workflow:
  1. upload an image (the left panel is a read-only preview);
  2. let E5·11 propose a first slot layout on the calibration image;
  3. correct the layout on that same image: add rectangles/polygons, remove false
     proposals, or toggle the OKU bay as excluded;
  4. run occupancy. Until occupancy is run, auto-detected slots are blue and manual slots
     are purple. After occupancy, every counted slot becomes green (free) or red
     (occupied); the OKU bay stays amber.

The model still does the per-slot occupancy decision. Drawing supplies geometry, not the
green/red labels.
"""

import argparse
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import logging
import math
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DEFAULT_WEIGHTS = PROJECT / "prototype" / "best.pt"
FALLBACK_WEIGHTS = ROOT / "best.pt"

E5_SHA256 = "dac514043fa41c3a89147c9e4c33305703a734102b2144bd037b8155f1136176"
CLASSES = {0: "free_slot", 1: "occupied_slot"}

AUTO = (64, 156, 255)        # RGB, auto-detected slot
MANUAL = (190, 120, 255)     # RGB, manually added slot
FREE = (25, 214, 146)        # RGB, result
OCCUPIED = (255, 94, 107)    # RGB, result
EXCLUDED = (245, 190, 70)    # RGB, OKU / excluded
PENDING = (255, 180, 50)     # RGB, first corner / polygon points
BLACK = (20, 20, 20)
DEFAULT_CONFIDENCE = 0.50
DEFAULT_AUTO_CONFIDENCE = 0.05

MODE_RECT = "Rectangle · 2 clicks"
MODE_POLY = "Polygon · 3+ clicks"
MODE_REMOVE = "Remove slot · click"
MODE_OKU = "Toggle OKU · click"
MODES = [MODE_RECT, MODE_POLY, MODE_REMOVE, MODE_OKU]

CSS = """
.gradio-container {max-width: 1240px !important; margin: 0 auto !important; padding: clamp(18px, 3vw, 38px) 20px 24px !important}
#header {text-align: center; border-bottom: 1px solid #dbe3ee; padding-bottom: 18px; margin: 0 auto 16px; max-width: 980px}
#header h1 {font-size: clamp(30px, 4vw, 46px); letter-spacing: -.04em; margin-bottom: 5px}
#header p {color: #475569; margin: 0}
.metrics {display: grid; grid-template-columns: repeat(4,1fr); gap: 12px; max-width: 1080px; margin: 0 auto 20px}
.metric {background: #132033; color: #eef5ff; border: 1px solid #334155; border-radius: 12px; padding: 14px 16px}
.metric span {display: block; color: #b8c7db; font-size: 13px}
.metric strong {display: block; font-size: 30px; font-variant-numeric: tabular-nums}
.metric-0 strong {color: #eef5ff}
.metric-1 strong, .free {color: #19d692}
.metric-2 strong, .occupied {color: #ff5e6b}
.metric-3 strong, .excluded {color: #f5be46}
#views {justify-content: center !important; align-items: flex-start !important; gap: 18px !important; max-width: 1160px; margin: 0 auto !important}
#upload_col {min-width: 280px !important; max-width: 390px}
#workspace_col {min-width: 0 !important}
#edit_row {justify-content: center !important; align-items: flex-start !important; gap: 12px !important}
#canvas_col {min-width: 0 !important}
#toolbox_col {min-width: 126px !important; max-width: 140px}
#toolbox {padding: 12px 10px !important; border-radius: 16px !important; background: #f8fafc !important; border: 1px solid #dbe3ee !important; box-shadow: 0 8px 22px -18px rgba(15,23,42,.45); gap: 8px !important}
#toolbox_title {text-align: center; margin: 0 0 2px !important}
#toolbox_title p {font-size: 10.5px !important; font-weight: 800 !important; letter-spacing: .12em !important; text-transform: uppercase !important; color: #64748b !important; margin: 0 !important}
#auto_btn button, #auto_btn {width: 100% !important; border-radius: 12px !important}
#run_btn button, #run_btn {width: 100% !important; border-radius: 12px !important; margin-top: 10px !important}
#calibration_status {text-align: center; font-size: 13px; color: #475569; min-height: 1.8em; max-width: 860px; margin: 8px auto 0}
#calibration_status p {margin: 0 !important}
#calibration_image, #calibration_image * {user-select: none !important}
#calibration_image img {-webkit-user-drag: none !important; user-drag: none !important}
#calibration_image button[aria-label="Upload file"],
#calibration_image button[aria-label="Drop an image file here to upload"],
#calibration_image button[aria-label="Capture from camera"],
#calibration_image button[aria-label="Paste from clipboard"],
#calibration_image button[aria-label="Remove Image"] {display: none !important}
#draw_payload, #draw_commit_btn {display: none !important}
footer {display: none !important}
#edit_mode {border: none !important; background: transparent !important; box-shadow: none !important; padding: 0 !important; min-width: 0 !important; overflow: visible !important}
#edit_mode > span {display: none !important}
#edit_mode .wrap {display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px !important}
#edit_mode label {position: relative; display: flex !important; align-items: center; justify-content: center; width: 100%; min-height: 42px; padding: 0 !important; margin: 0 !important; border: 1px solid #cbd5e1 !important; border-radius: 10px; background: #ffffff; color: #334155; cursor: pointer; transition: background .15s ease, border-color .15s ease, box-shadow .15s ease, color .15s ease}
#edit_mode label:hover {background: #f1f5f9; border-color: #94a3b8 !important}
#edit_mode label.selected {background: #dbeafe; border-color: #2563eb !important; color: #1d4ed8; box-shadow: 0 0 0 1px #2563eb inset}
#edit_mode label.selected:hover {background: #dbeafe; border-color: #2563eb !important}
#edit_mode label > input {position: absolute; inset: 0; width: 100%; height: 100%; margin: 0; opacity: 0; cursor: pointer}
#edit_mode label > span:not(.tool-icon-wrap) {display: none !important}
#edit_mode label:has(input:focus-visible) {outline: 2px solid #60a5fa; outline-offset: 2px}
.tool-btn {position: relative; width: 100%; min-width: 0 !important; min-height: 42px !important; height: 42px !important; padding: 0 !important; display: flex !important; align-items: center !important; justify-content: center !important; font-size: 0 !important; border-radius: 10px !important; color: #334155 !important}
.tool-btn:hover {background: #e2e8f0 !important; color: #0f172a !important}
.tool-btn.oku-tool {color: #b45309 !important}
.tool-btn.danger-tool:hover {background: #fee2e2 !important; color: #b91c1c !important}
.tool-icon-wrap {display: inline-flex; align-items: center; justify-content: center; pointer-events: none; line-height: 0}
.tool-icon {width: 21px; height: 21px; display: block; flex: none}
#edit_mode .tool-icon {width: 20px; height: 20px}
.legend {display: flex; gap: 14px; padding: 4px 0 0; flex-wrap: wrap; justify-content: center; font-size: 12.5px}
.legend .auto {color: #409cff}
.legend .manual {color: #be78ff}
.legend .excluded {color: #f5be46}
.legend .free {color: #19d692}
.legend .occupied {color: #ff5e6b}
.legend.secondary {font-size: 11.5px; color: #64748b; padding-top: 0}
#cal-tool-tip {position: fixed; z-index: 100; left: 0; top: 0; max-width: 240px; background: #0f172a; color: #f8fafc; font: 600 12px/1.35 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 7px 10px; border-radius: 8px; box-shadow: 0 8px 24px rgba(15,23,42,.28); pointer-events: none; opacity: 0; transform: translateY(3px); transition: opacity .12s ease, transform .12s ease; white-space: nowrap}
#cal-tool-tip.show {opacity: 1; transform: translateY(0)}
@media (max-width: 920px) {
  #views {flex-direction: column !important; align-items: center !important}
  #upload_col, #workspace_col {max-width: 720px; width: 100%}
}
@media (max-width: 700px) {
  .metrics {grid-template-columns: repeat(2, 1fr)}
  #edit_row {flex-direction: column !important; align-items: center !important}
  #toolbox_col {width: 100%; max-width: 300px}
  #toolbox {flex-direction: row !important; flex-wrap: wrap; justify-content: center}
  #edit_mode .wrap {grid-template-columns: repeat(4, 44px)}
}
"""


DRAW_OVERLAY_JS = r"""
() => {
  if (window.__calOverlayReady) return;
  window.__calOverlayReady = true;
  const PENDING_COLOR = '#ffb432';
  const state = {
    pending: [], hover: null, canvas: null, ctx: null, rect: null, dpr: 1,
    boundImg: null, lastSrc: '', message: '', msgTimer: null
  };

  function modeName() {
    const input = document.querySelector('#edit_mode input:checked');
    return input ? String(input.value) : 'Rectangle';
  }
  function getWrap() { return document.querySelector('#calibration_image'); }
  function getImage() {
    const wrap = getWrap();
    if (!wrap) return null;
    for (const img of wrap.querySelectorAll('img')) {
      if (img.naturalWidth > 50 && img.naturalHeight > 50) return img;
    }
    return null;
  }
  function contentRect(img) {
    const r = img.getBoundingClientRect();
    const nw = img.naturalWidth, nh = img.naturalHeight;
    if (!r.width || !r.height || !nw || !nh) return null;
    const s = Math.min(r.width / nw, r.height / nh, 1);
    const w = nw * s, h = nh * s;
    return {
      left: r.left + (r.width - w) / 2,
      top: r.top + (r.height - h) / 2,
      width: w, height: h, scale: s, nw, nh
    };
  }
  function ensureCanvas() {
    if (state.canvas) return;
    const c = document.createElement('canvas');
    c.id = 'cal-draw-overlay';
    c.style.position = 'fixed';
    c.style.pointerEvents = 'none';
    c.style.zIndex = '30';
    c.style.display = 'none';
    document.body.appendChild(c);
    state.canvas = c;
    state.ctx = c.getContext('2d');
    const hint = document.createElement('div');
    hint.id = 'cal-draw-hint';
    hint.style.position = 'fixed';
    hint.style.pointerEvents = 'none';
    hint.style.zIndex = '31';
    hint.style.display = 'none';
    hint.style.background = 'rgba(15, 23, 42, 0.88)';
    hint.style.color = '#ffb432';
    hint.style.font = '600 12px/1.4 ui-sans-serif, system-ui, sans-serif';
    hint.style.padding = '3px 8px';
    hint.style.borderRadius = '6px';
    hint.style.whiteSpace = 'nowrap';
    document.body.appendChild(hint);
    state.hintEl = hint;
  }
  function hideHint() {
    if (state.hintEl) state.hintEl.style.display = 'none';
  }
  function updateHint(cr) {
    if (!state.hintEl || !cr) { hideHint(); return; }
    const mode = modeName();
    let text = state.message;
    if (!text) {
      if (mode.startsWith('Rectangle') && state.pending.length === 1) {
        text = 'Click the opposite corner';
      } else if (mode.startsWith('Polygon') && state.pending.length > 0) {
        text = `Polygon: ${state.pending.length} corner(s) — click more or Finish polygon`;
      }
    }
    if (!text) {
      hideHint();
      return;
    }
    const h = state.hintEl;
    h.textContent = text;
    h.style.display = 'block';
    h.style.left = (cr.left + 8) + 'px';
    h.style.top = Math.max(4, cr.top + cr.height - 30) + 'px';
  }
  function flashHint(text) {
    state.message = text;
    redraw();
    clearTimeout(state.msgTimer);
    state.msgTimer = setTimeout(() => {
      state.message = '';
      redraw();
    }, 1800);
  }
  function clearPending() {
    state.pending = [];
    state.hover = null;
    state.message = '';
    clearTimeout(state.msgTimer);
  }

  const TOOL_ICONS = {
    rect: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="6" width="16" height="12" rx="2" stroke-dasharray="3 2.4"/><circle cx="4" cy="6" r="1.5" fill="currentColor" stroke="none"/><circle cx="20" cy="6" r="1.5" fill="currentColor" stroke="none"/><circle cx="20" cy="18" r="1.5" fill="currentColor" stroke="none"/><circle cx="4" cy="18" r="1.5" fill="currentColor" stroke="none"/></svg>',
    polygon: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3.5 20 9.5 17 19H7L4 9.5Z"/><circle cx="12" cy="3.5" r="1.4" fill="currentColor" stroke="none"/><circle cx="20" cy="9.5" r="1.4" fill="currentColor" stroke="none"/><circle cx="17" cy="19" r="1.4" fill="currentColor" stroke="none"/><circle cx="7" cy="19" r="1.4" fill="currentColor" stroke="none"/><circle cx="4" cy="9.5" r="1.4" fill="currentColor" stroke="none"/></svg>',
    remove: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="4" y="5" width="16" height="14" rx="2"/><path d="M9 9l6 6M15 9l-6 6"/></svg>',
    oku: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="16" cy="4" r="1"/><path d="m18 19 1-7-6 1"/><path d="m5 8 3-3 5.5 3-2.36 3.5"/><path d="M4.24 14.5a5 5 0 0 0 6.88 6"/><path d="M13.76 17.5a5 5 0 0 0-6.88-6"/></svg>',
    finish: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3.5 19.5 8.8 17 18H7L4.5 8.8Z"/><path d="m8.8 12 2.2 2.2 4.4-4.8"/></svg>',
    finish_oku: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="10" cy="4.2" r="1.7"/><path d="M10 5.9v4.8h2.8l1.3 4"/><path d="M10 10.7H7.4"/><path d="M7.8 13.2a4.2 4.2 0 1 0 6 4.8"/><path d="m15.3 17.4 1.8 1.8 3.1-3.4"/></svg>',
    undo_point: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 14 4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/></svg>',
    undo_slot: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 4.5 4.5 9 9 13.5"/><path d="M4.5 9h8.8a5.7 5.7 0 0 1 0 11.4H10"/><rect x="14" y="4" width="6.5" height="6.5" rx="1.2"/></svg>',
    clear: '<svg class="tool-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M6 6l1 14h10l1-14"/><path d="M10 11v5M14 11v5"/></svg>'
  };
  const TOOL_BUTTONS = [
    ['finish_poly_btn', 'finish', 'Finish polygon', ''],
    ['finish_oku_btn', 'finish_oku', 'Finish polygon as OKU / excluded', 'oku-tool'],
    ['undo_point_btn', 'undo_point', 'Undo last pending point', ''],
    ['undo_slot_btn', 'undo_slot', 'Undo last slot', ''],
    ['clear_slots_btn', 'clear', 'Clear all slots', 'danger-tool']
  ];
  const MODE_TOOLTIPS = {
    Rectangle: ['rect', 'Rectangle — click 2 opposite corners'],
    Polygon: ['polygon', 'Polygon — click corners, then Finish polygon'],
    Remove: ['remove', 'Remove slot — click a slot'],
    Toggle: ['oku', 'Toggle OKU — click a slot to exclude / include']
  };

  function ensureTooltip() {
    if (state.toolTip) return state.toolTip;
    const tip = document.createElement('div');
    tip.id = 'cal-tool-tip';
    tip.setAttribute('role', 'tooltip');
    document.body.appendChild(tip);
    state.toolTip = tip;
    return tip;
  }
  function hideTooltip() {
    if (state.toolTip) state.toolTip.classList.remove('show');
  }
  function showTooltip(target) {
    if (!target) return;
    const text = target.getAttribute('data-tooltip');
    if (!text) return;
    const tip = ensureTooltip();
    tip.textContent = text;
    tip.classList.add('show');
    const r = target.getBoundingClientRect();
    const tr = tip.getBoundingClientRect();
    let left, top;
    const inToolbox = target.closest && target.closest('#toolbox');
    if (inToolbox && r.left - tr.width - 8 >= 8) {
      left = r.left - tr.width - 8;
      top = r.top + r.height / 2 - tr.height / 2;
    } else {
      left = r.left + r.width / 2 - tr.width / 2;
      top = r.top - tr.height - 8;
      if (top < 8) top = r.bottom + 8;
    }
    left = Math.max(8, Math.min(window.innerWidth - tr.width - 8, left));
    top = Math.max(8, Math.min(window.innerHeight - tr.height - 8, top));
    tip.style.left = left + 'px';
    tip.style.top = top + 'px';
  }
  document.addEventListener('pointerover', (e) => {
    const target = e.target && e.target.closest ? e.target.closest('[data-tooltip]') : null;
    if (!target) { hideTooltip(); return; }
    showTooltip(target);
  });
  document.addEventListener('pointerout', (e) => {
    const target = e.target && e.target.closest ? e.target.closest('[data-tooltip]') : null;
    if (!target) return;
    if (e.relatedTarget && target.contains(e.relatedTarget)) return;
    hideTooltip();
  });
  document.addEventListener('focusin', (e) => {
    const target = e.target && e.target.closest ? e.target.closest('[data-tooltip]') : null;
    if (target) showTooltip(target);
  });
  document.addEventListener('focusout', () => hideTooltip());

  function findControl(id) {
    const node = document.getElementById(id);
    if (!node) return null;
    if (node.matches('button, label')) return node;
    return node.querySelector('button, label');
  }
  function injectToolIcon(node, key) {
    if (node.querySelector(':scope > .tool-icon-wrap')) return;
    const wrap = document.createElement('span');
    wrap.className = 'tool-icon-wrap';
    wrap.setAttribute('aria-hidden', 'true');
    wrap.innerHTML = TOOL_ICONS[key] || '';
    node.insertBefore(wrap, node.firstChild);
  }
  function setupToolbox() {
    for (const [id, key, tip, extraClass] of TOOL_BUTTONS) {
      const node = findControl(id);
      if (!node) continue;
      node.classList.add('tool-btn');
      if (extraClass) node.classList.add(extraClass);
      node.dataset.action = key;
      node.dataset.tooltip = tip;
      node.setAttribute('aria-label', tip);
      injectToolIcon(node, key);
    }
    const modeLabels = Array.from(document.querySelectorAll('#edit_mode label'));
    for (const label of modeLabels) {
      const input = label.querySelector('input');
      if (!input) continue;
      const value = String(input.value || '');
      const matchKey = Object.keys(MODE_TOOLTIPS).find(k => value.startsWith(k));
      if (!matchKey) continue;
      const [iconKey, tip] = MODE_TOOLTIPS[matchKey];
      label.dataset.tooltip = tip;
      label.setAttribute('aria-label', tip);
      injectToolIcon(label, iconKey);
    }
  }
  function triggerDrawCommit(payload) {
    const pwrap = document.querySelector('#draw_payload');
    const box = pwrap
      ? (pwrap.matches('textarea, input') ? pwrap : pwrap.querySelector('textarea, input'))
      : null;
    const bwrap = document.querySelector('#draw_commit_btn');
    const btn = bwrap
      ? (bwrap.matches('button') ? bwrap : bwrap.querySelector('button'))
      : null;
    if (!box || !btn) return;
    const proto = box.tagName === 'TEXTAREA'
      ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
    setter.call(box, JSON.stringify(payload));
    box.dispatchEvent(new Event('input', { bubbles: true }));
    box.dispatchEvent(new Event('change', { bubbles: true }));
    setTimeout(() => btn.click(), 10);
  }
  function redraw() {
    const img = state.boundImg || getImage();
    if (!img) {
      if (state.canvas) state.canvas.style.display = 'none';
      hideHint();
      return;
    }
    const cr = contentRect(img);
    if (!cr || cr.width < 2 || cr.height < 2) {
      if (state.canvas) state.canvas.style.display = 'none';
      hideHint();
      return;
    }
    ensureCanvas();
    const dpr = window.devicePixelRatio || 1;
    const c = state.canvas;
    const pw = Math.max(1, Math.round(cr.width * dpr));
    const ph = Math.max(1, Math.round(cr.height * dpr));
    c.style.display = 'block';
    c.style.left = cr.left + 'px';
    c.style.top = cr.top + 'px';
    c.style.width = cr.width + 'px';
    c.style.height = cr.height + 'px';
    if (c.width !== pw || c.height !== ph) { c.width = pw; c.height = ph; }
    state.rect = cr;
    state.dpr = dpr;
    updateHint(cr);
    const ctx = state.ctx;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, c.width, c.height);
    if (state.pending.length === 0) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const p2d = p => [p[0] * cr.scale, p[1] * cr.scale];
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.strokeStyle = PENDING_COLOR;
    ctx.fillStyle = PENDING_COLOR;
    ctx.lineWidth = 2;
    const mode = modeName();
    const pts = state.pending.map(p2d);
    if (mode.startsWith('Rectangle')) {
      if (pts.length === 1 && state.hover) {
        const q = p2d(state.hover);
        ctx.setLineDash([8, 5]);
        ctx.strokeRect(pts[0][0], pts[0][1], q[0] - pts[0][0], q[1] - pts[0][1]);
        ctx.setLineDash([]);
      }
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
        ctx.fill();
      }
    } else if (mode.startsWith('Polygon')) {
      if (pts.length > 1) {
        ctx.beginPath();
        ctx.moveTo(pts[0][0], pts[0][1]);
        for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
        ctx.stroke();
      }
      if (state.hover && pts.length >= 1) {
        const q = p2d(state.hover);
        ctx.setLineDash([8, 5]);
        ctx.beginPath();
        ctx.moveTo(pts[pts.length - 1][0], pts[pts.length - 1][1]);
        ctx.lineTo(q[0], q[1]);
        ctx.stroke();
        if (pts.length >= 2) {
          ctx.beginPath();
          ctx.moveTo(q[0], q[1]);
          ctx.lineTo(pts[0][0], pts[0][1]);
          ctx.stroke();
        }
        ctx.setLineDash([]);
      }
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 5, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }
  function naturalPoint(e, img) {
    const cr = contentRect(img);
    if (!cr) return null;
    const x = (e.clientX - cr.left) / cr.scale;
    const y = (e.clientY - cr.top) / cr.scale;
    if (x < 0 || x > cr.nw || y < 0 || y > cr.nh) return null;
    return [x, y];
  }
  function bindImage(img) {
    if (state.boundImg === img && state.lastSrc === img.src) return;
    state.boundImg = img;
    state.lastSrc = img.src;
    clearPending();
    if (img) {
      img.draggable = false;
      img.style.webkitUserDrag = 'none';
      img.style.userSelect = 'none';
      img.addEventListener('load', () => {
        clearPending();
        requestAnimationFrame(redraw);
      });
    }
    requestAnimationFrame(redraw);
  }
  function syncImage() {
    const img = getImage();
    if (!img) {
      if (state.canvas) state.canvas.style.display = 'none';
      return;
    }
    if (state.boundImg !== img || state.lastSrc !== img.src) {
      bindImage(img);
    } else {
      redraw();
    }
  }
  document.addEventListener('dragstart', (e) => {
    const target = e.target;
    if (target && target.closest && target.closest('#calibration_image')) {
      e.preventDefault();
    }
  }, true);
  document.addEventListener('selectstart', (e) => {
    const target = e.target;
    if (target && target.closest && target.closest('#calibration_image')) {
      e.preventDefault();
    }
  }, true);
  document.addEventListener('click', (e) => {
    const target = e.target;
    const img = target && target.closest ? target.closest('#calibration_image img') : null;
    if (img) {
      const p = naturalPoint(e, img);
      if (!p) return;
      const mode = modeName();
      if (mode.startsWith('Rectangle')) {
        if (state.pending.length === 0) {
          state.pending = [p];
          state.hover = null;
          state.message = '';
          redraw();
        } else {
          const p1 = state.pending[0];
          const area = Math.abs((p[0] - p1[0]) * (p[1] - p1[1]));
          if (area < 100) {
            flashHint('Rectangle too small — click farther');
            return;
          }
          triggerDrawCommit({ action: 'add_rect', p1: p1, p2: p });
          clearPending();
          redraw();
        }
      } else if (mode.startsWith('Polygon')) {
        state.pending.push(p);
        state.hover = null;
        state.message = '';
        redraw();
      } else if (mode.startsWith('Remove')) {
        triggerDrawCommit({ action: 'remove', x: p[0], y: p[1] });
        clearPending();
        redraw();
      } else {
        triggerDrawCommit({ action: 'toggle_oku', x: p[0], y: p[1] });
        clearPending();
        redraw();
      }
      return;
    }
    if (target && target.closest && target.closest('#edit_mode')) {
      clearPending();
      redraw();
      return;
    }
    const btn = target && target.closest ? target.closest('button') : null;
    if (!btn) return;
    const action = btn.dataset.action || '';
    const label = (btn.innerText || '').trim();
    if (action === 'undo_point' || label.includes('Undo point')) {
      if (state.pending.length) state.pending.pop();
      state.hover = null;
      state.message = '';
      redraw();
    } else if (action === 'finish' || action === 'finish_oku' || label.includes('Finish polygon')) {
      if (modeName().startsWith('Polygon')) {
        if (state.pending.length >= 3) {
          triggerDrawCommit({
            action: 'add_poly',
            points: state.pending.slice(),
            excluded: action === 'finish_oku' || label.includes('OKU')
          });
          clearPending();
          redraw();
        } else {
          flashHint('Polygon needs at least 3 corners');
        }
      }
    } else if (action === 'undo_slot' || action === 'clear' ||
               label.includes('Undo last slot') || label.includes('Clear slots')) {
      clearPending();
      redraw();
    } else if (label.includes('Auto-detect') || label.includes('Run occupancy')) {
      clearPending();
      redraw();
    }
  }, true);
  document.addEventListener('change', (e) => {
    if (e.target && e.target.closest && e.target.closest('#edit_mode')) {
      clearPending();
      redraw();
    }
  }, true);
  document.addEventListener('mousemove', (e) => {
    const img = state.boundImg || getImage();
    if (!img) return;
    const mode = modeName();
    if (!(mode.startsWith('Rectangle') || mode.startsWith('Polygon'))) return;
    if (mode.startsWith('Rectangle') && state.pending.length !== 1) return;
    if (mode.startsWith('Polygon') && state.pending.length === 0) return;
    const p = naturalPoint(e, img);
    if (!p) return;
    state.hover = p;
    redraw();
  }, true);
  window.addEventListener('resize', syncImage);
  window.addEventListener('scroll', syncImage, true);
  setupToolbox();
  setInterval(() => {
    setupToolbox();
    syncImage();
  }, 150);
  syncImage();
}
"""


@dataclass(frozen=True)
class Det:
    xyxy: tuple[float, float, float, float]
    confidence: float
    kind: int


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve_weights(weights: Path) -> Path:
    weights = weights.expanduser()
    if weights.is_file():
        return weights.resolve()
    if FALLBACK_WEIGHTS.is_file():
        return FALLBACK_WEIGHTS
    raise FileNotFoundError(
        f"No checkpoint at {weights}. Put the tested E5·11 best.pt there or pass --weights."
    )


@lru_cache(maxsize=1)
def load_detector(weights: Path):
    if not weights.is_file():
        raise ValueError("E5·11 weights missing. Use --weights or put best.pt in prototype_calibrated/.")
    if sha256(weights) != E5_SHA256:
        raise ValueError("Checkpoint checksum differs from the tested E5·11 best.pt.")
    from ultralytics import YOLO
    detector = YOLO(str(weights), task="detect")
    if dict(detector.names) != CLASSES:
        raise ValueError("Checkpoint classes must be free_slot and occupied_slot in that order.")
    return detector


def enhance(rgb: np.ndarray) -> np.ndarray:
    """Match scripts/preprocess_clahe.py: LAB-L CLAHE, OpenCV BGR output for YOLO."""
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    light, a, b = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB))
    light = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(light)
    return cv2.cvtColor(cv2.merge((light, a, b)), cv2.COLOR_LAB2BGR)


def make_placeholder():
    """A neutral canvas so the calibration image is never an upload drop zone."""
    width, height = 1200, 900
    image = np.full((height, width, 3), 25, dtype=np.uint8)
    lines = [
        ("Upload an image to start", 1.05, (170, 185, 205), 2, height // 2 - 8),
        ("then auto-detect or draw slots", 0.85, (130, 145, 165), 2, height // 2 + 48),
    ]
    for text, scale, color, thickness, y in lines:
        (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
        cv2.putText(image, text, ((width - text_width) // 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)
    return image


PLACEHOLDER = make_placeholder()


def clamp_points(points, width, height):
    return [[float(max(0, min(width - 1, x))), float(max(0, min(height - 1, y)))]
            for x, y in points]


def polygon(points):
    return np.asarray(points, dtype=np.int32).reshape((-1, 1, 2))


def rect_points(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    left, right = sorted((float(x1), float(x2)))
    top, bottom = sorted((float(y1), float(y2)))
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def box_area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def intersection_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b):
    inter = intersection_area(a, b)
    union = box_area(a) + box_area(b) - inter
    return inter / union if union else 0.0


def contained_ratio(inner, outer):
    area = box_area(inner)
    return intersection_area(inner, outer) / area if area else 0.0


def is_duplicate(a, b):
    if iou(a, b) > 0.45:
        return True
    return contained_ratio(a, b) > 0.80 or contained_ratio(b, a) > 0.80


def box_center(box):
    x1, y1, x2, y2 = box
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def polygon_bbox(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs), max(ys))


def slot_at_point(slots, x, y):
    """Return the topmost slot containing (x, y), or None."""
    for index in range(len(slots) - 1, -1, -1):
        if cv2.pointPolygonTest(polygon(slots[index]["points"]), (float(x), float(y)), False) >= 0:
            return index
    return None


def dashed_line(image, p1, p2, color, thickness, dash=14, gap=9):
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length <= 0:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    position = 0.0
    while position < length:
        end = min(position + dash, length)
        start_point = (int(x1 + ux * position), int(y1 + uy * position))
        end_point = (int(x1 + ux * end), int(y1 + uy * end))
        cv2.line(image, start_point, end_point, color, thickness, cv2.LINE_AA)
        position += dash + gap


def dashed_polygon(image, points, color, thickness):
    for start, end in zip(points, points[1:] + points[:1]):
        dashed_line(image, start, end, color, thickness)


def provisional_rect(image, slots, x, y):
    """A visible default-size rectangle after the first click.

    The second click still defines the real opposite corner; this only makes the
    rectangle visible while editing instead of waiting until the second click.
    """
    height, width = image.shape[:2]
    if slots:
        boxes = [polygon_bbox(slot["points"]) for slot in slots]
        widths = sorted(max(1.0, b[2] - b[0]) for b in boxes)
        heights = sorted(max(1.0, b[3] - b[1]) for b in boxes)
        rect_width = widths[len(widths) // 2]
        rect_height = heights[len(heights) // 2]
    else:
        rect_width = width * 0.12
        rect_height = height * 0.08
    rect_width = max(40.0, min(rect_width, width * 0.45))
    rect_height = max(30.0, min(rect_height, height * 0.45))
    if x + rect_width > width - 1:
        x1, x2 = max(0.0, x - rect_width), float(x)
    else:
        x1, x2 = float(x), min(width - 1.0, x + rect_width)
    if y + rect_height > height - 1:
        y1, y2 = max(0.0, y - rect_height), float(y)
    else:
        y1, y2 = float(y), min(height - 1.0, y + rect_height)
    return rect_points((x1, y1), (x2, y2))


def slot_color(slot, index, occupied):
    if slot.get("excluded", False):
        return EXCLUDED, "OKU"
    if occupied is not None:
        flag = bool(occupied[index])
        return (OCCUPIED if flag else FREE), ("OCC" if flag else "FREE")
    source = slot.get("source", "manual")
    return (AUTO if source == "auto" else MANUAL), f"S{index + 1}"


def draw_slots(rgb, slots, pending=None, occupied=None, provisional=None):
    """Draw calibration colors, or green/red results when `occupied` is given."""
    image = rgb.copy()
    height, width = image.shape[:2]
    overlay = image.copy()
    thickness = max(2, round(width / 700))
    font_scale = max(0.50, width / 2200)
    font_thickness = max(1, round(width / 1600))
    radius = max(5, round(width / 300))

    for index, slot in enumerate(slots):
        color, _ = slot_color(slot, index, occupied)
        cv2.fillPoly(overlay, [polygon(slot["points"])], color)
    image = cv2.addWeighted(overlay, 0.30, image, 0.70, 0)

    if provisional:
        overlay = image.copy()
        cv2.fillPoly(overlay, [polygon(provisional)], MANUAL)
        image = cv2.addWeighted(overlay, 0.12, image, 0.88, 0)
        dashed_polygon(image, provisional, MANUAL, thickness + 1)

    for index, slot in enumerate(slots):
        color, label = slot_color(slot, index, occupied)
        poly = polygon(slot["points"])
        cv2.polylines(image, [poly], True, color, thickness + 1, cv2.LINE_AA)
        pts = poly.reshape(-1, 2)
        cx, cy = pts.mean(axis=0)
        (text_width, text_height), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
        )
        tx = int(cx - text_width / 2)
        ty = int(cy + text_height / 2)
        cv2.putText(image, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    BLACK, font_thickness + 3, cv2.LINE_AA)
        cv2.putText(image, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    color, font_thickness, cv2.LINE_AA)

    if pending:
        pts = [(int(x), int(y)) for x, y in pending]
        for point in pts:
            cv2.circle(image, point, radius, PENDING, -1, cv2.LINE_AA)
            cv2.circle(image, point, radius + 2, BLACK, 1, cv2.LINE_AA)
        for start, end in zip(pts, pts[1:]):
            cv2.line(image, start, end, PENDING, thickness, cv2.LINE_AA)
        if len(pts) >= 3:
            dashed_line(image, pts[-1], pts[0], PENDING, thickness)
        if len(pts) == 1:
            x, y = pts[0]
            cv2.line(image, (x - radius * 2, y), (x + radius * 2, y), PENDING, thickness, cv2.LINE_AA)
            cv2.line(image, (x, y - radius * 2), (x, y + radius * 2), PENDING, thickness, cv2.LINE_AA)
    return image


def cards(values=("—",) * 4):
    labels = ("Counted slots", "Free", "Occupied", "Occupancy")
    css = ("metric-0", "metric-1", "metric-2", "metric-3")
    return '<div class="metrics">' + "".join(
        f'<div class="metric {css[i]}"><span>{label}</span><strong>{value}</strong></div>'
        for i, (label, value) in enumerate(zip(labels, values, strict=True))
    ) + "</div>"


def slot_cards(slots):
    total = sum(1 for slot in slots if not slot.get("excluded", False))
    return cards((total, "—", "—", "—"))


def calibration_message(slots, pending, mode=MODE_RECT):
    active = sum(1 for s in slots if not s.get("excluded"))
    excluded = len(slots) - active
    msg = f"{active} counted slot(s)"
    if excluded:
        msg += f" + {excluded} OKU/excluded"
    if mode == MODE_RECT:
        msg += (" · first corner set — move and click the opposite corner (live preview)"
                if pending else " · click two opposite corners to add a manual slot")
    elif mode == MODE_POLY:
        msg += (f" · {len(pending)} corner(s) pending — click more, then Finish polygon"
                if pending else " · click corners, then Finish polygon")
    elif mode == MODE_REMOVE:
        msg += " · click inside a slot to remove it"
    elif mode == MODE_OKU:
        msg += " · click inside a slot to toggle OKU/excluded"
    return msg


def reset_on_change(image):
    if image is None:
        return PLACEHOLDER, [], cards(), "Upload an image to start."
    return (image, [], cards(),
            "Image loaded. Auto-detect or draw slots, then run occupancy.")


def handle_draw_commit(image, slots, payload_text):
    """Apply a committed client-side drawing action.

    Pending corners live entirely in the browser overlay, so corner clicks do not
    call the server or re-render the page. Only committed actions arrive here.
    """
    if image is None:
        return gr.skip(), gr.skip(), gr.skip(), "Upload an image first."
    height, width = image.shape[:2]
    try:
        payload = json.loads(payload_text or "{}")
    except (TypeError, ValueError):
        return gr.skip(), gr.skip(), gr.skip(), "Could not read drawing action."
    action = payload.get("action")

    if action == "add_rect":
        try:
            p1, p2 = payload.get("p1"), payload.get("p2")
            p1, p2 = clamp_points([[float(p1[0]), float(p1[1])],
                                   [float(p2[0]), float(p2[1])]], width, height)
        except (TypeError, ValueError, IndexError):
            return gr.skip(), gr.skip(), gr.skip(), "Could not read rectangle corners."
        points = rect_points(p1, p2)
        if box_area(polygon_bbox(points)) < 100:
            return gr.skip(), gr.skip(), gr.skip(), (
                "That rectangle is too small. Click farther from the first corner."
            )
        new_slots = slots + [{"points": points, "excluded": False, "source": "manual"}]
        return (draw_slots(image, new_slots, []), new_slots, slot_cards(new_slots),
                f"Added manual slot {len(new_slots)}. Run occupancy to refresh the counts.")

    if action == "add_poly":
        raw = payload.get("points") or []
        try:
            points = clamp_points([[float(p[0]), float(p[1])] for p in raw], width, height)
        except (TypeError, ValueError, IndexError):
            return gr.skip(), gr.skip(), gr.skip(), "Could not read polygon corners."
        if len(points) < 3:
            return gr.skip(), gr.skip(), gr.skip(), (
                "A polygon needs at least 3 corners. Click more points, then Finish polygon."
            )
        excluded = bool(payload.get("excluded", False))
        new_slots = slots + [{"points": points, "excluded": excluded, "source": "manual"}]
        label = "excluded/OKU" if excluded else "counted"
        return (draw_slots(image, new_slots, []), new_slots, slot_cards(new_slots),
                f"Added manual slot {len(new_slots)} ({label}). "
                "Run occupancy to refresh the counts.")

    if action == "remove":
        try:
            x, y = payload.get("x"), payload.get("y")
            x, y = clamp_points([[float(x), float(y)]], width, height)[0]
        except (TypeError, ValueError, IndexError):
            return gr.skip(), gr.skip(), gr.skip(), "Could not read click coordinates."
        index = slot_at_point(slots, int(round(x)), int(round(y)))
        if index is None:
            return gr.skip(), gr.skip(), gr.skip(), "Click inside a slot to remove it."
        new_slots = [dict(slot) for i, slot in enumerate(slots) if i != index]
        counted = sum(1 for slot in new_slots if not slot.get("excluded"))
        return (draw_slots(image, new_slots, []), new_slots, slot_cards(new_slots),
                f"Removed slot {index + 1}. {counted} counted slot(s).")

    if action == "toggle_oku":
        try:
            x, y = payload.get("x"), payload.get("y")
            x, y = clamp_points([[float(x), float(y)]], width, height)[0]
        except (TypeError, ValueError, IndexError):
            return gr.skip(), gr.skip(), gr.skip(), "Could not read click coordinates."
        index = slot_at_point(slots, int(round(x)), int(round(y)))
        if index is None:
            return gr.skip(), gr.skip(), gr.skip(), (
                "Click inside a slot to toggle OKU/excluded."
            )
        new_slots = [dict(slot) for slot in slots]
        new_slots[index]["excluded"] = not bool(new_slots[index].get("excluded", False))
        state = "excluded/OKU" if new_slots[index]["excluded"] else "counted"
        counted = sum(1 for slot in new_slots if not slot.get("excluded"))
        excluded = len(new_slots) - counted
        return (draw_slots(image, new_slots, []), new_slots, slot_cards(new_slots),
                f"Slot {index + 1} is now {state}. {counted} counted + {excluded} excluded.")

    return gr.skip(), gr.skip(), gr.skip(), "No drawing action."


def undo_slot(image, slots, mode):
    slots = slots[:-1] if slots else []
    preview = draw_slots(image, slots, []) if image is not None else None
    return preview, slots, slot_cards(slots), calibration_message(slots, [], mode)


def clear_slots(image, mode):
    preview = image if image is not None else None
    return (preview, [], cards((0, "—", "—", "—")),
            "Cleared all slots. " + calibration_message([], [], mode))


def auto_detect(image, weights, device):
    """Use E5·11's free + occupied boxes as a first slot layout."""
    if image is None:
        return gr.skip(), [], cards(), "Upload an image first."
    try:
        detector = load_detector(weights)
        result = detector.predict(
            enhance(image), imgsz=960, conf=DEFAULT_AUTO_CONFIDENCE, iou=0.70,
            max_det=300, device=device, verbose=False,
        )[0]
    except ValueError as error:
        return gr.skip(), [], cards(), str(error)
    except Exception:
        logging.exception("E5·11 auto-detect failed")
        return gr.skip(), [], cards(), (
            "Auto-detect failed. Check the terminal for details."
        )

    image_area = image.shape[0] * image.shape[1]
    detections = []
    for kind, conf, xyxy in zip(result.boxes.cls.cpu().tolist(),
                                result.boxes.conf.cpu().tolist(),
                                result.boxes.xyxy.cpu().tolist(),
                                strict=True):
        box = tuple(float(v) for v in xyxy)
        if box_area(box) < image_area * 0.0002:
            continue
        detections.append(Det(box, float(conf), int(kind)))

    kept = []
    for det in sorted(detections, key=lambda d: -d.confidence):
        if all(not is_duplicate(det.xyxy, other.xyxy) for other in kept):
            kept.append(det)
    kept.sort(key=lambda d: ((d.xyxy[0] + d.xyxy[2]) / 2, (d.xyxy[1] + d.xyxy[3]) / 2))

    if not kept:
        preview = draw_slots(image, [], [])
        status = ("E5·11 found no slots at the fixed auto-detect setting. "
                  "Draw slots with the Rectangle or Polygon tool.")
        return preview, [], cards((0, "—", "—", "—")), status

    slots = [
        {"points": rect_points(det.xyxy[:2], det.xyxy[2:]), "excluded": False,
         "source": "auto"}
        for det in kept
    ]
    preview = draw_slots(image, slots, [])
    status = (
        f"E5·11 proposed **{len(slots)} auto-detected slots** as rectangles "
        f"({len(detections)} raw → {len(kept)} kept). "
        "Adjust the layout if needed, then run occupancy."
    )
    return preview, slots, slot_cards(slots), status


def sync_upload(image):
    """Keep the left preview and the calibration canvas in sync if a file is
    dropped directly on the calibration image (upload controls are hidden, but
    drag-and-drop can still fire the upload event)."""
    if image is None:
        return PLACEHOLDER, PLACEHOLDER, [], cards(), "Upload an image to start."
    return (image, image, [], cards(),
            "Image loaded. Auto-detect or draw slots, then run occupancy.")


def detect(image, slots, weights, device):
    if image is None:
        return gr.skip(), cards(), "Upload an image first."
    active = [slot for slot in slots if not slot.get("excluded")]
    if not active:
        return draw_slots(image, slots), slot_cards(slots), (
            "Define at least one counted slot first."
        )
    try:
        detector = load_detector(weights)
        result = detector.predict(
            enhance(image), imgsz=960, conf=DEFAULT_CONFIDENCE, iou=0.70, max_det=300,
            device=device, verbose=False,
        )[0]
    except ValueError as error:
        return gr.skip(), cards(), str(error)
    except Exception:
        logging.exception("E5·11 inference failed")
        return gr.skip(), cards(), "Inference failed. Check the terminal for details."

    occupied_boxes = []
    for kind, conf, xyxy in zip(result.boxes.cls.cpu().tolist(),
                                result.boxes.conf.cpu().tolist(),
                                result.boxes.xyxy.cpu().tolist(),
                                strict=True):
        if int(kind) == 1:
            occupied_boxes.append(Det(tuple(float(v) for v in xyxy), float(conf), int(kind)))

    occupied_flags = [False] * len(slots)
    assigned = 0
    for det in occupied_boxes:
        cx, cy = box_center(det.xyxy)
        index = slot_at_point(slots, cx, cy)
        if index is not None:
            if slots[index].get("excluded"):
                continue
        else:
            det_area = box_area(det.xyxy)
            best_index, best_ratio = None, 0.0
            for candidate, slot in enumerate(slots):
                if slot.get("excluded"):
                    continue
                ratio = intersection_area(det.xyxy, polygon_bbox(slot["points"])) / det_area
                if ratio > best_ratio:
                    best_ratio, best_index = ratio, candidate
            if best_index is None or best_ratio < 0.35:
                continue
            index = best_index
        if not occupied_flags[index]:
            occupied_flags[index] = True
            assigned += 1

    total = sum(1 for slot in slots if not slot.get("excluded"))
    occupied = sum(1 for flag in occupied_flags if flag)
    free = total - occupied
    occupancy = f"{occupied / total:.1%}" if total else "—"
    preview = draw_slots(image, slots, [], occupied_flags)
    status = (
        f"E5·11 · {len(occupied_boxes)} occupied detections · "
        f"{assigned} assigned to slots · {free} free · {occupied} occupied · "
        f"{total} counted slots · {len(slots) - total} excluded · "
        f"inference {result.speed['inference']:.1f} ms"
    )
    if not occupied_boxes:
        status += " · no cars detected at this threshold"
    elif assigned < len(occupied_boxes):
        status += f" · {len(occupied_boxes) - assigned} outside calibrated slots"
    return preview, cards((total, free, occupied, occupancy)), status


def build_app(weights: Path, device):
    with gr.Blocks(title="Calibrated Parking Monitor — demo", analytics_enabled=False) as app:
        gr.Markdown(
            "# Calibrated Parking Monitor\n"
            "E5·11 · model proposes slots, you correct them, model decides occupancy",
            elem_id="header",
        )
        metrics = gr.HTML(cards())
        with gr.Row(elem_id="views"):
            with gr.Column(scale=1, min_width=280, elem_id="upload_col"):
                upload = gr.Image(
                    label="Upload image",
                    type="numpy", sources=["upload"], interactive=True,
                    height=600, format="png", buttons=["fullscreen"],
                    elem_id="upload_image",
                )

            with gr.Column(scale=2, min_width=560, elem_id="workspace_col"):
                auto_btn = gr.Button("Auto-detect slots with E5·11", variant="primary",
                                     elem_id="auto_btn")
                with gr.Row(elem_id="edit_row"):
                    with gr.Column(scale=4, min_width=420, elem_id="canvas_col"):
                        calibration = gr.Image(
                            label="Calibration / occupancy",
                            type="numpy", sources=["upload"], value=PLACEHOLDER,
                            interactive=True, height=600, format="png",
                            elem_id="calibration_image", buttons=["fullscreen"],
                        )
                        gr.HTML(
                            '<div class="legend">'
                            '<span class="auto">■ Auto-detected</span>'
                            '<span class="manual">■ Manual</span>'
                            '<span class="excluded">■ OKU / excluded</span>'
                            '</div>'
                            '<div class="legend secondary">'
                            '<span class="free">■ Free after run</span>'
                            '<span class="occupied">■ Occupied after run</span>'
                            '</div>'
                        )
                        status = gr.Markdown("Upload an image to start.",
                                             elem_id="calibration_status")
                    with gr.Column(scale=1, min_width=126, elem_id="toolbox_col"):
                        with gr.Group(elem_id="toolbox"):
                            gr.Markdown("Tools", elem_id="toolbox_title")
                            mode = gr.Radio(choices=MODES, value=MODE_RECT, label="Edit mode",
                                            elem_id="edit_mode")
                            finish = gr.Button("Finish polygon", elem_id="finish_poly_btn")
                            finish_oku = gr.Button("Finish polygon as OKU",
                                                   elem_id="finish_oku_btn")
                            undo_pt = gr.Button("Undo point", elem_id="undo_point_btn")
                            undo_slot_btn = gr.Button("Undo last slot",
                                                      elem_id="undo_slot_btn")
                            clear = gr.Button("Clear slots", elem_id="clear_slots_btn")
                run = gr.Button("Run occupancy", variant="primary", elem_id="run_btn")

        # Hidden transport used only when the client overlay commits a finished
        # rectangle/polygon/remove/toggle. Pending corner clicks never reach the server.
        draw_payload = gr.Textbox(value="", elem_id="draw_payload", container=False,
                                  show_label=False)
        draw_commit_btn = gr.Button("commit", elem_id="draw_commit_btn")

        slots_state = gr.State([])

        upload.change(
            reset_on_change, inputs=[upload],
            outputs=[calibration, slots_state, metrics, status],
        )
        calibration.upload(
            sync_upload, inputs=[calibration],
            outputs=[upload, calibration, slots_state, metrics, status],
        )
        auto_btn.click(
            lambda im: auto_detect(im, weights, device),
            inputs=[upload],
            outputs=[calibration, slots_state, metrics, status],
        )
        draw_commit_btn.click(
            handle_draw_commit, inputs=[upload, slots_state, draw_payload],
            outputs=[calibration, slots_state, metrics, status],
        )
        undo_slot_btn.click(
            undo_slot, inputs=[upload, slots_state, mode],
            outputs=[calibration, slots_state, metrics, status],
        )
        clear.click(
            clear_slots, inputs=[upload, mode],
            outputs=[calibration, slots_state, metrics, status],
        )
        run.click(
            lambda im, sl: detect(im, sl, weights, device),
            inputs=[upload, slots_state],
            outputs=[calibration, metrics, status], api_name="detect",
        )
        app.load(fn=lambda: None, js=DRAW_OVERLAY_JS, queue=False)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. cpu or 0")
    parser.add_argument("--port", type=int, default=7862)
    args = parser.parse_args()
    weights = resolve_weights(args.weights)
    build_app(weights, args.device).launch(
        server_name="127.0.0.1", server_port=args.port, share=False,
        css=CSS, theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
    )


if __name__ == "__main__":
    main()
