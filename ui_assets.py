from __future__ import annotations

import html
import streamlit as st
import streamlit.components.v1 as components


BRAND_SVG = (
    '<svg width="40" height="40" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="sgGrad" x1="4" y1="4" x2="36" y2="36" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#2dd4bf"/><stop offset="100%" stop-color="#60a5fa"/>'
    '</linearGradient></defs>'
    '<rect x="2" y="2" width="36" height="36" rx="11" fill="rgba(14,22,40,0.95)" stroke="url(#sgGrad)" stroke-width="1.5"/>'
    '<path d="M20 7.5L30 11.8V19.6C30 25.8 25.7 30.8 20 32.5C14.3 30.8 10 25.8 10 19.6V11.8L20 7.5Z" stroke="url(#sgGrad)" stroke-width="1.7" fill="rgba(45,212,191,0.08)"/>'
    '<path d="M12.5 20H16L18.2 15.5L21.3 24.5L23.7 20H27.5" stroke="#7ef0cf" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)

CUSTOM_ICONS = {
    "scan": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><line x1="3" y1="12" x2="21" y2="12"/></svg>',
    "batch": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><rect x="3" y="4" width="18" height="5" rx="1.5"/><rect x="3" y="11" width="18" height="5" rx="1.5"/><path d="M7 19h10"/></svg>',
    "formula": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 19h16M7 5h10l-4 7 4 7H7"/></svg>',
    "report": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M3 3v18h18"/><path d="M7 14l4-4 4 3 5-6"/></svg>',
    "feedback": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    "layers": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 12 12 17 22 12"/><polyline points="2 17 12 22 22 17"/></svg>',
    "download": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
    "xai": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="3"/><path d="M12 2v3M12 19v3M4.93 4.93l2.12 2.12M16.95 16.95l2.12 2.12M2 12h3M19 12h3M4.93 19.07l2.12-2.12M16.95 7.05l2.12-2.12"/></svg>',
}


def render_html(raw_html: str) -> None:
    """Render HTML cleanly in Streamlit without CommonMark 4-space code-block issues."""
    compact = "\n".join(line.strip() for line in raw_html.splitlines() if line.strip())
    st.markdown(compact, unsafe_allow_html=True)


def inject_global_styles() -> None:
    """Inject sleek Linear-inspired industrial metrology CSS and animations."""
    render_html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap');

        :root {
          --bg: #070b14;
          --surface: rgba(15, 23, 40, 0.72);
          --surface-2: rgba(22, 33, 56, 0.75);
          --ink: #eef3fc;
          --muted: #8ea2c0;
          --hairline: rgba(180, 204, 240, 0.12);
          --teal: #2dd4bf;
          --blue: #60a5fa;
        }

        .stApp {
          background:
            radial-gradient(ellipse 85% 50% at 80% -10%, rgba(45, 95, 170, 0.28), transparent 60%),
            radial-gradient(ellipse 60% 45% at 8% 8%, rgba(25, 130, 115, 0.15), transparent 55%),
            linear-gradient(180deg, #070b14 0%, #05080f 100%);
          color: var(--ink);
        }

        html, body, [class*="css"] {
          font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        h1, h2, h3, h4 {
          font-family: 'Space Grotesk', sans-serif !important;
          letter-spacing: -0.025em;
        }
        code, pre, .mono {
          font-family: 'JetBrains Mono', monospace !important;
        }

        @keyframes fadeUp {
          from { opacity: 0; transform: translateY(8px); }
          to   { opacity: 1; transform: translateY(0); }
        }
        @keyframes scanBeam {
          0%   { transform: translateX(-120%); opacity: 0; }
          20%  { opacity: 0.8; }
          80%  { opacity: 0.8; }
          100% { transform: translateX(240%); opacity: 0; }
        }
        @keyframes livePulse {
          0%, 100% { box-shadow: 0 0 0 0 rgba(45, 212, 191, 0.55); }
          50%      { box-shadow: 0 0 0 6px rgba(45, 212, 191, 0); }
        }

        /* Sidebar polish */
        [data-testid="stSidebar"] {
          background: linear-gradient(180deg, #090f1d 0%, #060a13 100%);
          border-right: 1px solid var(--hairline);
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] {
          background: rgba(17, 26, 46, 0.55);
          border: 1px solid var(--hairline);
          border-radius: 12px;
        }

        /* Segmented Control Pill Bar */
        [data-testid="stSegmentedControl"] [data-baseweb="button-group"] {
          background: rgba(13, 20, 36, 0.88);
          border: 1px solid rgba(180, 204, 240, 0.14);
          border-radius: 14px;
          padding: 4px;
          gap: 4px;
          box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
        }
        [data-testid="stSegmentedControl"] button {
          border-radius: 10px !important;
          border: 0 !important;
          font-weight: 600 !important;
          font-size: 0.84rem !important;
          padding: 7px 14px !important;
          transition: all 0.18s ease !important;
        }
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[aria-selected="true"] {
          background: linear-gradient(135deg, rgba(45, 212, 191, 0.2), rgba(96, 165, 250, 0.2)) !important;
          color: #8af3d5 !important;
          box-shadow: inset 0 0 0 1px rgba(45, 212, 191, 0.42) !important;
        }

        /* Hero Command Header */
        .sg-hero {
          position: relative;
          overflow: hidden;
          background: linear-gradient(140deg, rgba(16, 25, 46, 0.9), rgba(9, 15, 28, 0.94));
          border: 1px solid rgba(180, 204, 240, 0.15);
          border-radius: 18px;
          padding: 20px 24px;
          margin-bottom: 14px;
          animation: fadeUp 0.4s ease-out both;
          box-shadow: 0 18px 42px rgba(0, 0, 0, 0.35);
        }
        .sg-hero::after {
          content: "";
          position: absolute;
          top: 0;
          left: 0;
          width: 34%;
          height: 2px;
          background: linear-gradient(90deg, transparent, #2dd4bf, #60a5fa, transparent);
          animation: scanBeam 5.5s ease-in-out infinite;
        }
        .sg-brand-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          flex-wrap: wrap;
          gap: 12px;
        }
        .sg-brand-left {
          display: flex;
          align-items: center;
          gap: 14px;
        }
        .sg-kicker {
          color: #6ee7d2;
          font-size: 0.70rem;
          font-weight: 700;
          letter-spacing: 0.18em;
          text-transform: uppercase;
        }
        .sg-title {
          font-family: 'Space Grotesk', sans-serif;
          font-size: clamp(1.55rem, 2.8vw, 2.25rem);
          font-weight: 700;
          line-height: 1.08;
          margin: 2px 0 0 0;
          background: linear-gradient(95deg, #f8fbff 0%, #bad4fc 55%, #7bf0d0 100%);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
        }
        .sg-status-pill {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 7px 14px;
          border-radius: 999px;
          background: rgba(45, 212, 191, 0.09);
          border: 1px solid rgba(45, 212, 191, 0.3);
          color: #9bf3da;
          font-size: 0.78rem;
          font-weight: 600;
        }
        .sg-live-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          background: #2dd4bf;
          animation: livePulse 2.2s infinite;
        }

        /* Section headers & cards */
        .sg-section-head {
          display: flex;
          align-items: center;
          gap: 8px;
          color: #82edd0;
          font-size: 0.74rem;
          font-weight: 700;
          letter-spacing: 0.15em;
          text-transform: uppercase;
          margin: 6px 0 10px 0;
        }
        .sg-card {
          background: var(--surface);
          backdrop-filter: blur(12px);
          border: 1px solid var(--hairline);
          border-radius: 16px;
          padding: 16px 18px;
          animation: fadeUp 0.35s ease-out both;
          transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .sg-card:hover {
          border-color: rgba(45, 212, 191, 0.32);
        }
        .sg-metric-card {
          background: linear-gradient(165deg, rgba(19, 29, 51, 0.88), rgba(11, 17, 31, 0.92));
          border: 1px solid var(--hairline);
          border-radius: 15px;
          padding: 14px 16px;
          animation: fadeUp 0.38s ease-out both;
          transition: transform 0.18s ease, border-color 0.18s ease;
        }
        .sg-metric-card:hover {
          transform: translateY(-2px);
          border-color: rgba(180, 204, 240, 0.28);
        }
        .sg-metric-top {
          display: flex;
          justify-content: space-between;
          align-items: center;
          margin-bottom: 6px;
        }
        .sg-metric-name {
          font-size: 0.82rem;
          font-weight: 600;
          color: #d6e1f2;
          display: flex;
          align-items: center;
          gap: 7px;
        }
        .sg-dot {
          width: 9px;
          height: 9px;
          border-radius: 50%;
          display: inline-block;
        }
        .sg-metric-val {
          font-family: 'Space Grotesk', sans-serif;
          font-size: 1.5rem;
          font-weight: 700;
          color: #f4f7ff;
          line-height: 1.1;
        }
        .sg-metric-sub {
          font-size: 0.76rem;
          color: var(--muted);
          margin-top: 4px;
        }
        .sg-bar-track {
          width: 100%;
          height: 5px;
          background: rgba(255, 255, 255, 0.07);
          border-radius: 999px;
          overflow: hidden;
          margin-top: 10px;
        }
        .sg-bar-fill {
          height: 100%;
          border-radius: 999px;
          transition: width 0.5s cubic-bezier(0.22, 1, 0.36, 1);
        }
        .sg-formula-box {
          background: rgba(13, 20, 36, 0.9);
          border: 1px solid rgba(96, 165, 250, 0.22);
          border-left: 3px solid #2dd4bf;
          border-radius: 14px;
          padding: 15px 18px;
          margin-bottom: 10px;
          animation: fadeUp 0.35s ease-out both;
        }
        .sg-formula-title {
          font-family: 'Space Grotesk', sans-serif;
          font-size: 0.96rem;
          font-weight: 600;
          color: #e8effd;
          margin-bottom: 3px;
        }
        .sg-formula-desc {
          font-size: 0.84rem;
          color: #9cb0cc;
        }

        /* Sleek modern buttons, uploader, tabs, inputs */
        .stButton > button {
          border-radius: 11px !important;
          border: 1px solid rgba(180, 204, 240, 0.16) !important;
          background: rgba(19, 29, 50, 0.82) !important;
          color: #e6eefc !important;
          font-weight: 600 !important;
          padding: 0.52rem 1.05rem !important;
          transition: all 0.18s ease !important;
          box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06) !important;
        }
        .stButton > button:hover {
          border-color: rgba(45, 212, 191, 0.55) !important;
          background: rgba(24, 37, 63, 0.95) !important;
          transform: translateY(-1px);
        }
        .stButton > button[kind="primary"] {
          border: 0 !important;
          background: linear-gradient(105deg, #2dd4bf 0%, #60a5fa 100%) !important;
          color: #06111f !important;
          font-weight: 700 !important;
          box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.35), 0 8px 22px rgba(45, 212, 191, 0.22) !important;
        }
        .stButton > button[kind="primary"]:hover {
          box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.45), 0 10px 28px rgba(45, 212, 191, 0.34) !important;
          transform: translateY(-1px);
        }

        .stDownloadButton > button {
          border-radius: 11px !important;
          border: 1px solid rgba(180, 204, 240, 0.18) !important;
          background: rgba(17, 26, 46, 0.86) !important;
          font-weight: 600 !important;
          transition: all 0.18s ease !important;
        }
        .stDownloadButton > button[kind="primary"] {
          border: 0 !important;
          background: linear-gradient(105deg, #2dd4bf 0%, #60a5fa 100%) !important;
          color: #06111f !important;
          font-weight: 700 !important;
        }
        .stDownloadButton > button:hover {
          border-color: rgba(45, 212, 191, 0.55) !important;
          transform: translateY(-1px);
        }

        div[data-testid="stFileUploader"] {
          background: linear-gradient(180deg, rgba(16, 25, 44, 0.78), rgba(11, 17, 31, 0.85));
          border: 1.5px dashed rgba(45, 212, 191, 0.38);
          border-radius: 16px;
          padding: 14px;
          transition: border-color 0.2s ease, box-shadow 0.2s ease;
        }
        div[data-testid="stFileUploader"]:hover {
          border-color: rgba(45, 212, 191, 0.75);
          box-shadow: 0 0 0 4px rgba(45, 212, 191, 0.08);
        }

        [data-testid="stMetric"] {
          background: rgba(15, 23, 40, 0.82);
          border: 1px solid var(--hairline);
          padding: 13px 16px;
          border-radius: 14px;
        }
        [data-testid="stMetricLabel"] { color: var(--muted) !important; }
        [data-testid="stMetricValue"] { font-size: 1.25rem !important; line-height: 1.2 !important; }

        [data-testid="stTabs"] [role="tablist"] {
          gap: 6px;
          border-bottom: 1px solid var(--hairline);
          padding-bottom: 6px;
        }
        [data-testid="stTabs"] button[role="tab"] {
          border-radius: 9px;
          padding: 7px 14px;
          font-weight: 600;
          font-size: 0.86rem;
          color: #9cb0cc;
          transition: all 0.16s ease;
        }
        [data-testid="stTabs"] button[role="tab"]:hover {
          background: rgba(255, 255, 255, 0.04);
          color: #e6eefc;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
          background: rgba(45, 212, 191, 0.14);
          color: #82edd0;
          box-shadow: inset 0 0 0 1px rgba(45, 212, 191, 0.35);
        }
        </style>
        """
    )


def render_hero(device_label: str, model_status: str) -> None:
    render_html(
        f"""
        <div class="sg-hero">
          <div class="sg-brand-row">
            <div class="sg-brand-left">
              {BRAND_SVG}
              <div>
                <div class="sg-kicker">Industrial Optical Inspection · ResNet-34 U-Net</div>
                <h1 class="sg-title">SurfaceGuard AI Studio</h1>
              </div>
            </div>
            <div class="sg-status-pill">
              <span class="sg-live-dot"></span>
              <span>{html.escape(model_status)} · {html.escape(device_label)}</span>
            </div>
          </div>
        </div>
        """
    )


def render_section_header(icon_key: str, title: str) -> None:
    icon_svg = CUSTOM_ICONS.get(icon_key, "")
    render_html(f'<div class="sg-section-head">{icon_svg}<span>{html.escape(title)}</span></div>')


def render_class_metric_card(
    name: str,
    color_hex: str,
    presence_prob: float,
    pixel_count: int,
    threshold: float,
    gate: float,
    passed: bool,
) -> None:
    status_tag = "ACTIVE" if passed else ("GATED" if presence_prob <= gate else "EMPTY")
    bar_pct = int(round(min(max(presence_prob * 100.0, 0.0), 100.0)))
    render_html(
        f"""
        <div class="sg-metric-card">
          <div class="sg-metric-top">
            <span class="sg-metric-name">
              <span class="sg-dot" style="background:{color_hex};"></span>
              {html.escape(name)}
            </span>
            <span style="font-size:0.70rem;font-weight:700;letter-spacing:0.08em;color:{color_hex};">{status_tag}</span>
          </div>
          <div class="sg-metric-val">{presence_prob:.1%}</div>
          <div class="sg-metric-sub">{pixel_count:,} px · thr {threshold:.2f} · gate {gate:.2f}</div>
          <div class="sg-bar-track">
            <div class="sg-bar-fill" style="width:{bar_pct}%;background:{color_hex};"></div>
          </div>
        </div>
        """
    )


def render_interactive_curtain(gray_b64: str, overlay_b64: str) -> None:
    """Interactive HTML5 Canvas split-curtain comparison + 4x optical magnifier loupe."""
    widget_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
    <style>
      * {{ box-sizing: border-box; font-family: Inter, -apple-system, sans-serif; }}
      body {{ margin: 0; padding: 0; background: transparent; color: #e8eefb; }}
      .bar {{
        display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap;
        gap: 8px; margin-bottom: 10px;
      }}
      .btn-group {{ display: flex; gap: 6px; flex-wrap: wrap; }}
      button {{
        background: rgba(20, 30, 52, 0.9); color: #d6e2f5; border: 1px solid rgba(180,204,240,0.2);
        border-radius: 8px; padding: 5px 11px; font-size: 12px; font-weight: 600; cursor: pointer;
        transition: all 0.15s ease;
      }}
      button:hover {{ border-color: #2dd4bf; color: #8af3d5; }}
      button.active {{
        background: rgba(45, 212, 191, 0.18); border-color: #2dd4bf; color: #8af3d5;
      }}
      .readout {{
        font-family: ui-monospace, SFMono-Regular, monospace; font-size: 12px; color: #95abc8;
        background: rgba(12, 19, 34, 0.88); border: 1px solid rgba(180,204,240,0.14);
        border-radius: 8px; padding: 5px 10px;
      }}
      .stage {{
        position: relative; width: 100%; border-radius: 12px; overflow: hidden;
        border: 1px solid rgba(180, 204, 240, 0.18); background: #05080f; cursor: crosshair;
      }}
      canvas {{ display: block; width: 100%; height: auto; }}
      .hint {{ font-size: 11px; color: #7f94b2; margin-top: 6px; }}
    </style>
    </head>
    <body>
      <div class="bar">
        <div class="btn-group">
          <button id="btn50" onclick="setSplit(0.5)">50 / 50 Split</button>
          <button id="btn0" onclick="setSplit(0.0)">Full Overlay</button>
          <button id="btn1" onclick="setSplit(1.0)">Full Original</button>
          <button id="btnLoupe" class="active" onclick="toggleLoupe()">4x Optical Loupe: ON</button>
        </div>
        <div class="readout" id="readout">Hover strip to inspect coordinates & intensity</div>
      </div>
      <div class="stage">
        <canvas id="cv" width="800" height="128"></canvas>
      </div>
      <div class="hint">Drag horizontally to move the Original vs. Overlay split curtain. Move cursor across the strip to activate the 4x magnifier lens.</div>

      <script>
        const cv = document.getElementById('cv');
        const ctx = cv.getContext('2d');
        const readout = document.getElementById('readout');
        const imgGray = new Image();
        const imgOver = new Image();
        let splitRatio = 0.5;
        let dragging = false;
        let loupeOn = true;
        let mouseX = -1, mouseY = -1;
        let grayData = null;

        function setSplit(r) {{
          splitRatio = r;
          draw();
        }}
        function toggleLoupe() {{
          loupeOn = !loupeOn;
          const b = document.getElementById('btnLoupe');
          b.textContent = loupeOn ? '4x Optical Loupe: ON' : '4x Optical Loupe: OFF';
          b.classList.toggle('active', loupeOn);
          draw();
        }}

        function draw() {{
          if (!imgGray.complete || !imgOver.complete) return;
          const w = cv.width, h = cv.height;
          const sx = Math.round(splitRatio * w);
          ctx.clearRect(0, 0, w, h);

          // Left: original grayscale
          if (sx > 0) {{
            ctx.save();
            ctx.beginPath();
            ctx.rect(0, 0, sx, h);
            ctx.clip();
            ctx.drawImage(imgGray, 0, 0, w, h);
            ctx.restore();
          }}
          // Right: defect overlay
          if (sx < w) {{
            ctx.save();
            ctx.beginPath();
            ctx.rect(sx, 0, w - sx, h);
            ctx.clip();
            ctx.drawImage(imgOver, 0, 0, w, h);
            ctx.restore();
          }}

          // Split divider line + handle
          if (sx > 0 && sx < w) {{
            ctx.strokeStyle = '#2dd4bf';
            ctx.lineWidth = 1.5;
            ctx.beginPath();
            ctx.moveTo(sx, 0);
            ctx.lineTo(sx, h);
            ctx.stroke();

            ctx.fillStyle = '#07111e';
            ctx.strokeStyle = '#2dd4bf';
            ctx.beginPath();
            ctx.arc(sx, h / 2, 7, 0, Math.PI * 2);
            ctx.fill();
            ctx.stroke();
          }}

          // Labels
          ctx.font = '600 10px Inter, sans-serif';
          if (sx > 75) {{
            ctx.fillStyle = 'rgba(7,11,20,0.72)';
            ctx.fillRect(6, 6, 58, 16);
            ctx.fillStyle = '#d6e4f8';
            ctx.fillText('ORIGINAL', 11, 17);
          }}
          if (w - sx > 75) {{
            ctx.fillStyle = 'rgba(7,11,20,0.72)';
            ctx.fillRect(w - 64, 6, 58, 16);
            ctx.fillStyle = '#7ef0cf';
            ctx.fillText('OVERLAY', w - 57, 17);
          }}

          // 4x circular optical magnifier loupe
          if (loupeOn && mouseX >= 0 && mouseY >= 0) {{
            const radius = 34;
            const zoom = 3.5;
            const srcSize = (radius * 2) / zoom;
            const srcImg = mouseX < sx ? imgGray : imgOver;
            ctx.save();
            ctx.beginPath();
            ctx.arc(mouseX, mouseY, radius, 0, Math.PI * 2);
            ctx.clip();
            ctx.fillStyle = '#05080f';
            ctx.fillRect(mouseX - radius, mouseY - radius, radius * 2, radius * 2);
            ctx.imageSmoothingEnabled = false;
            ctx.drawImage(
              srcImg,
              mouseX - srcSize / 2, mouseY - srcSize / 2, srcSize, srcSize,
              mouseX - radius, mouseY - radius, radius * 2, radius * 2
            );
            // Crosshair inside loupe
            ctx.strokeStyle = 'rgba(45,212,191,0.55)';
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.moveTo(mouseX - 8, mouseY); ctx.lineTo(mouseX + 8, mouseY);
            ctx.moveTo(mouseX, mouseY - 8); ctx.lineTo(mouseX, mouseY + 8);
            ctx.stroke();
            ctx.restore();

            ctx.strokeStyle = '#2dd4bf';
            ctx.lineWidth = 1.6;
            ctx.beginPath();
            ctx.arc(mouseX, mouseY, radius, 0, Math.PI * 2);
            ctx.stroke();
          }}
        }}

        function getCoords(e) {{
          const rect = cv.getBoundingClientRect();
          const x = Math.max(0, Math.min(cv.width - 1, ((e.clientX - rect.left) / rect.width) * cv.width));
          const y = Math.max(0, Math.min(cv.height - 1, ((e.clientY - rect.top) / rect.height) * cv.height));
          return [x, y];
        }}

        cv.addEventListener('mousedown', (e) => {{
          dragging = true;
          const [x, _] = getCoords(e);
          splitRatio = x / cv.width;
          draw();
        }});
        window.addEventListener('mouseup', () => {{ dragging = false; }});
        cv.addEventListener('mousemove', (e) => {{
          const [x, y] = getCoords(e);
          mouseX = x; mouseY = y;
          if (dragging) splitRatio = x / cv.width;
          const ix = Math.floor(x), iy = Math.floor(y);
          let lum = '-';
          if (grayData) {{
            const idx = (iy * cv.width + ix) * 4;
            lum = grayData[idx];
          }}
          readout.textContent = `x=${{ix}} px · y=${{iy}} px · gray=${{lum}}/255 · split=${{Math.round(splitRatio*100)}}%`;
          draw();
        }});
        cv.addEventListener('mouseleave', () => {{
          mouseX = -1; mouseY = -1;
          draw();
        }});

        let loaded = 0;
        function onLoad() {{
          loaded += 1;
          if (loaded === 2) {{
            const off = document.createElement('canvas');
            off.width = 800; off.height = 128;
            const octx = off.getContext('2d');
            octx.drawImage(imgGray, 0, 0);
            grayData = octx.getImageData(0, 0, 800, 128).data;
            draw();
          }}
        }}
        imgGray.onload = onLoad;
        imgOver.onload = onLoad;
        imgGray.src = 'data:image/png;base64,{gray_b64}';
        imgOver.src = 'data:image/png;base64,{overlay_b64}';
      </script>
    </body>
    </html>
    """
    components.html(widget_html, height=235)
