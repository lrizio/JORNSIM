#!/usr/bin/env python3
"""Generates build/JORNSIM User Guide.pdf -- the end-user guide for JORNSIM.

Same structure and styling as the other HamProjects guides (ShackDash, Rig
Deck). Pictures come from docs/guide/, produced by scripts/guide_screens.py.

Usage (from this project's root):
    python scripts/guide_screens.py      (optional: refresh the pictures)
    python build_user_guide.py

Requires: pip install reportlab pillow (build-time only).
"""
from __future__ import annotations

import os
import re

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (CondPageBreak, Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph,
                                Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(ROOT, "build", "JORNSIM User Guide.pdf")
SHOTS = os.path.join(ROOT, "docs", "guide")
# read the version without importing server.py (which loads the whole engine)
with open(os.path.join(ROOT, "server.py"), encoding="utf-8") as _fh:
    VERSION = re.search(r'^VERSION = "(.+)"', _fh.read(), re.M).group(1)

ACCENT = colors.HexColor("#1565c0")
CALLOUT_BG = colors.HexColor("#fff3e0")
CALLOUT_BORDER = colors.HexColor("#e0a030")
NOTE_BG = colors.HexColor("#e8f0fe")
NOTE_BORDER = colors.HexColor("#8ab4f8")
TABLE_HEADER_BG = colors.HexColor("#eeeeee")
MUTED = colors.HexColor("#555555")
CONTENT_W = 7.2 * inch

styles = getSampleStyleSheet()
style_title = ParagraphStyle("GuideTitle", parent=styles["Title"], fontSize=26, leading=30, spaceAfter=2)
style_subtitle = ParagraphStyle("GuideSubtitle", parent=styles["Normal"], fontSize=11, leading=14,
                                textColor=MUTED, alignment=TA_CENTER, spaceAfter=14)
style_body = ParagraphStyle("GuideBody", parent=styles["Normal"], fontSize=10, leading=13, spaceAfter=5)
style_h2 = ParagraphStyle("GuideH2", parent=styles["Heading2"], fontSize=12.5, leading=14, textColor=ACCENT,
                          spaceBefore=8, spaceAfter=3)
style_h3 = ParagraphStyle("GuideH3", parent=styles["Heading3"], fontSize=10.5, leading=13,
                          textColor=colors.HexColor("#333333"), spaceBefore=5, spaceAfter=2)
style_bullet = ParagraphStyle("GuideBullet", parent=styles["Normal"], fontSize=9.5, leading=12)
style_note = ParagraphStyle("GuideNote", parent=styles["Normal"], fontSize=9.5, leading=13)
style_cell = ParagraphStyle("GuideCell", parent=styles["Normal"], fontSize=9, leading=11.5)
style_head = ParagraphStyle("GuideHead", parent=style_cell, fontName="Helvetica-Bold")
style_caption = ParagraphStyle("GuideCaption", parent=styles["Normal"], fontSize=8.5, leading=11,
                               textColor=MUTED, alignment=TA_CENTER, spaceBefore=2, spaceAfter=8)
style_code = ParagraphStyle("GuideCode", parent=styles["Code"], fontSize=8.5, leading=11,
                            backColor=colors.HexColor("#f4f4f4"), borderPadding=5, spaceBefore=4,
                            spaceAfter=8, leftIndent=5)


def P(text, style=style_body):
    return Paragraph(text, style)


def code(text):
    return Preformatted(text, style_code)


def bullets(items):
    return ListFlowable([ListItem(Paragraph(i, style_bullet), spaceAfter=2.5) for i in items],
                        bulletType="bullet", bulletFontSize=7, leftIndent=14, bulletOffsetY=1)


def numbered(items):
    return ListFlowable([ListItem(Paragraph(i, style_bullet), spaceAfter=4) for i in items],
                        bulletType="1", leftIndent=18)


def box(text, bg=NOTE_BG, border=NOTE_BORDER):
    return Table([[Paragraph(text, style_note)]], colWidths=[CONTENT_W],
                 style=TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("BOX", (0, 0), (-1, -1), 1, border),
                                   ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                                   ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))


def warn(text):
    return box(text, CALLOUT_BG, CALLOUT_BORDER)


def table(rows, widths):
    data = [[Paragraph(c, style_head) for c in rows[0]]] + \
           [[Paragraph(c, style_cell) for c in r] for r in rows[1:]]
    return Table(data, colWidths=[w * inch for w in widths], repeatRows=1,
                 style=TableStyle([("BACKGROUND", (0, 0), (-1, 0), TABLE_HEADER_BG),
                                   ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#bbbbbb")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"),
                                   ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))


def shot(name, width=CONTENT_W, caption=None):
    path = os.path.join(SHOTS, name)
    w, h = PILImage.open(path).size
    parts = [Image(path, width=width, height=width * h / w)]
    if caption:
        parts.append(Paragraph(caption, style_caption))
    return KeepTogether(parts)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.65 * inch, 0.3 * inch, f"JORNSIM v{VERSION} - User Guide")
    canvas.drawRightString(LETTER[0] - 0.65 * inch, 0.3 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    doc = SimpleDocTemplate(OUT_PATH, pagesize=LETTER, title="JORNSIM - User Guide", author="JORNSIM",
                            topMargin=0.45 * inch, bottomMargin=0.55 * inch,
                            leftMargin=0.65 * inch, rightMargin=0.65 * inch)
    f = []
    f.append(P(f"JORNSIM v{VERSION}", style_title))
    f.append(P("User Guide | A physics-based HF over-the-horizon radar simulator", style_subtitle))
    f.append(Table([[""]], colWidths=[CONTENT_W], rowHeights=[1],
                   style=TableStyle([("LINEBELOW", (0, 0), (-1, -1), 1, colors.HexColor("#cccccc"))])))
    f.append(Spacer(1, 8))
    f.append(P(
        "JORNSIM shows how a skywave over-the-horizon radar, of the kind used in Australia's Jindalee "
        "Operational Radar Network (JORN), sees the world. HF radio leaves the transmitter, is bent back "
        "to the ground by the ionosphere one to three thousand kilometres away, and lights up a patch of "
        "sea or land far beyond the horizon. JORNSIM traces those rays through a model ionosphere for any "
        "date and time, and shows where they land, where they cannot reach, and which frequency works best."))
    f.append(P(
        "It has two parts: a browser screen with a 3-D globe for exploring, and four command-line scripts "
        "that produce detailed plots. Both use the same simulation engine."))
    f.append(shot("ui_link.png", caption="The JORNSIM screen: controls (left), legend (top right), "
                                         "link budget (bottom right) and the radar's footprint on the globe."))
    f.append(warn(
        "<b>What this is and is not.</b> The physics is real, but the radar is not JORN's. The transmitter "
        "position is approximate, and the boresight, power, antenna gains and integration time are "
        "nominal placeholders. The ionosphere is the IRI monthly-average model, not today's measured "
        "ionosphere. Read the results as realistic behaviour, not as a prediction of the actual system. "
        "See <i>Accuracy and limits</i>."))

    # ------------------------------------------------------------------ start
    f.append(PageBreak())
    f.append(P("1. Starting JORNSIM", style_h2))
    f.append(numbered([
        "Double-click the <b>JORNSIM</b> shortcut on the Desktop.",
        "A small control window appears saying <i>Starting the simulator</i>. After a few seconds it "
        "changes to <i>Running at http://127.0.0.1:8040</i> and your web browser opens on the JORNSIM screen.",
        "The first scan starts by itself and takes about 15 seconds, while JORNSIM starts a worker "
        "process on each processor core. Later scans take 3 to 6 seconds.",
        "When you have finished, close the browser tab and then close the control window (or press "
        "<b>Quit</b>). Closing the control window is what stops the simulator and all its worker processes.",
    ]))
    f.append(Spacer(1, 4))
    f.append(bullets([
        "<b>Open in browser</b> in the control window reopens the screen if you closed the tab.",
        "Starting the shortcut a second time while JORNSIM is running just opens the browser again.",
        "The screen needs an internet connection the first time it loads, because the 3-D drawing "
        "library (Three.js) is fetched from a public server. The simulation itself runs entirely on your PC.",
        "The version number is shown beside the title on the screen, followed by <b>exe</b> or <b>Python</b> to say which copy is running, and in the control window.",
    ]))
    f.append(P("Without the shortcut, start it from a command prompt in the JORNSIM folder with "
               "<b>python server.py</b> and browse to <b>http://127.0.0.1:8040</b>."))
    f.append(P("JORNSIM.exe", style_h3))
    f.append(P("<b>JORNSIM.exe</b>, in the build folder, is the whole program in one file: double-click it and it behaves "
               "exactly like the shortcut, with the same control window. It needs no Python installation, "
               "so it can be copied to another Windows PC. It takes about 10 seconds longer to start, "
               "because it unpacks itself first. The command-line tools are not part of it. "
               "<b>python build_exe.py</b> rebuilds it after a change."))

    # ----------------------------------------------------------------- screen
    f.append(P("2. The screen", style_h2))
    f.append(P("Drag the globe to rotate it and use the mouse wheel to zoom. The white dot is the "
               "transmitter. Changing any control re-runs the scan."))
    f.append(table([
        ["Control", "What it does"],
        ["Frequency", "Radar frequency, 5 to 30 MHz in 0.5 MHz steps."],
        ["Time (UT)", "Time of day in UT, in half-hour steps. Local time at the transmitter is roughly "
                      "UT + 9.6 hours, so 03:00 UT is early afternoon and 14:00 UT is about midnight."],
        ["Boresight", "Compass direction of the centre of the radar's 90-degree sector."],
        ["Date", "Sets the season. The ionosphere model is a monthly average, so nearby days look alike."],
        ["Solar flux F10.7", "Solar activity. About 70 at solar minimum and 150 to 200 near maximum. "
                             "Higher values give a denser ionosphere and higher usable frequencies."],
        ["Propagation mode", "The Earth's magnetic field splits each ray into two. <b>O</b> (ordinary) "
                             "is the default. <b>X</b> (extraordinary) reflects a little lower, is absorbed "
                             "more, and works to a slightly higher frequency. <b>No magnetic field</b> "
                             "is the simpler model and a little quicker."],
        ["Hops", "With <b>2</b>, rays that come down are bounced off the surface and followed to a "
                 "second landing, roughly twice as far out. The second-hop footprint appears beyond the "
                 "first, and the link budget chart widens from 4000 to 7000 km. Scans take about twice as long."],
        ["Target", "What the radar is looking for. <b>Airliner</b>: 100 square metres, 220 m/s, a strong "
                   "echo well clear of the sea clutter. <b>Small jet</b>: 2 square metres, 300 m/s, the same "
                   "but 17 dB weaker. <b>Ship</b>: 1000 square metres, 8 m/s, 30-second dwell: a big echo, "
                   "but slow enough to sit in the sea clutter at most frequencies."],
        ["Place target", "Jumps the target to a named place and sets its type to match. <b>Airports</b> "
                         "(airliner): Darwin, Port Moresby, Bali, Jakarta, Singapore Changi and Manila. "
                         "<b>Sea lanes</b> (ship): the Timor Sea, Torres, Lombok, Sunda, Makassar and Malacca "
                         "Straits. Positions are approximate, and the farther ones lie beyond the radar's "
                         "real coverage, so they usually show red."],
        ["Reset target to boresight", "Puts the target back 1500 km out along the boresight, where it "
                                      "follows the boresight again when you turn it."],
        ["Colour footprint by", "Colours the landing points by <b>reflection height</b> (which layer "
                                "returned the ray) or by <b>target detectability</b>: the target's echo "
                                "relative to noise plus sea clutter, in dB."],
        ["foF2 overlay", "Shows or hides the coloured wash over the globe. It is the F2-layer critical "
                         "frequency: bright yellow-green where the ionosphere is densest, dark where it is thin."],
        ["rays", "Shows or hides the 3-D ray paths of the current beam."],
    ], [1.65, 5.55]))
    f.append(Spacer(1, 6))
    f.append(CondPageBreak(1.2 * inch))
    f.append(P("The status lines", style_h3))
    f.append(P("Under the controls, the status shows the scan progress and the beam currently drawn, how "
               "many rays returned to the ground, the <b>skip distance</b> (nearest point the radar can "
               "illuminate) and the <b>far edge</b> of the footprint."))
    f.append(P("The target", style_h3))
    f.append(P("One target sits in the scan area, marked by a small pulsing circle. It starts 1500 km out "
               "along the boresight; <b>click anywhere on the globe to move it</b> (drag still rotates the "
               "globe), or pick a named airport or sea lane from <b>Place target</b>. <b>Reset target to boresight</b> "
               "undoes either. The lines under the status give its range and bearing from the transmitter and "
               "say how well the radar sees it at the current settings, from the strongest ray landing "
               "within 120 km of it:"))
    f.append(table([
        ["Circle", "Meaning"],
        ["Green", "Detectable: the echo is at least 10 dB above noise plus clutter."],
        ["Red", "Too weak (under 10 dB), or not illuminated at all: the target is in the skip zone, "
                "beyond the footprint, or outside the sector."],
    ], [1.65, 5.55]))
    f.append(Spacer(1, 4))
    f.append(P("Try clicking just inside the skip zone and then raising or lowering the frequency until "
               "the circle turns green, or switch the target to Ship and watch it turn red at 15 MHz."))

    # ------------------------------------------------------------ reading it
    f.append(PageBreak())
    f.append(P("3. Reading the scan", style_h2))
    f.append(P("The radar steps a beam across its sector in 2-degree steps. In each beam JORNSIM launches "
               "rays at every elevation from 1 to 60 degrees. The whole sector is computed at once, using every "
               "processor core; the footprint then appears and the beam keeps sweeping across it."))
    f.append(table([
        ["What you see", "What it means"],
        ["Dots on the ground", "Each dot is where one ray came back to Earth. Together they are the area "
                               "the radar illuminates at this frequency and time."],
        ["The empty gap near the transmitter", "The <b>skip zone</b>. Rays steep enough to land there go "
                                               "straight through the ionosphere instead."],
        ["Red rays", "Reflected by the F layer, 200 to 350 km up. These give the long ranges."],
        ["Blue rays", "Reflected by the E layer, about 100 km up. Daytime only, shorter ranges."],
        ["Grey rays", "Penetrate the ionosphere and are lost to space."],
        ["Purple and blue dots", "Low reflection height (E layer)."],
        ["Orange and yellow dots", "High reflection height (F layer)."],
    ], [2.3, 4.9]))
    f.append(Spacer(1, 4))
    f.append(box("Ray heights are drawn three times taller than true scale so the paths are visible. "
                 "Landing points are at their true positions."))
    f.append(P("Things to try", style_h3))
    f.append(bullets([
        "<b>Raise the frequency.</b> The skip zone grows and the footprint moves outward. Eventually every "
        "ray penetrates and the status reports no returns: you are above the maximum usable frequency.",
        "<b>Lower the frequency.</b> The skip zone closes, and by day the E layer takes over the nearer ranges.",
        "<b>Move the time to night</b> (around 14:00 UT). The E layer vanishes, the ionosphere thins, and a "
        "frequency that worked at midday may now pass straight through.",
        "<b>Move the time to dusk</b> (around 08:00 UT). The ionosphere differs east to west, and the "
        "footprint is no longer symmetrical.",
        "<b>Change the solar flux</b> from 150 to 70 to see solar minimum: everything shifts to lower frequencies.",
    ]))
    f.append(shot("ui_dusk_snr.png", width=5.9 * inch,
                  caption="Dusk (08:00 UT) at 15 MHz, coloured by target detectability. No E layer, a 900 km skip zone, "
                          "and a footprint reaching past 3000 km."))

    # ------------------------------------------------------------ link budget
    f.append(PageBreak())
    f.append(P("4. The link budget panel", style_h2))
    f.append(P("Press <b>Run frequency sweep</b>. JORNSIM sweeps 5 to 30 MHz along the boresight and works "
               "out, for every ground range and frequency, how far the selected target's echo stands above "
               "noise plus sea clutter, in the selected propagation mode. This takes 3 to 5 seconds; "
               "asking again for settings already computed in this session is instant."))
    f.append(table([
        ["On the chart", "Meaning"],
        ["Colour", "Signal / (noise + clutter) in dB. Red is strong, blue is weak. Dark background means no ray reaches that "
                   "range at that frequency."],
        ["White line", "MUF, the maximum usable frequency at each range. Above it the radar sees nothing."],
        ["Magenta line", "The best frequency at each range: the one where the target stands out most."],
    ], [1.65, 5.55]))
    f.append(Spacer(1, 4))
    f.append(P("By day the best frequency sits at or just below the MUF. Lower frequencies are absorbed "
               "heavily in the lower ionosphere, which is why the bottom of the chart turns blue, and "
               "ray focusing is strongest along the edge of the skip zone, which is the bright rim "
               "just under the MUF line. A real operator stays a little below that rim, because the MUF "
               "moves from hour to hour and a frequency above it sees nothing."))
    f.append(P("The three targets give very different charts. The <b>small jet</b> looks like the "
               "airliner but 17 dB weaker everywhere. For the <b>ship</b> the chart splits into two bands: "
               "below about 23 MHz its small Doppler shift leaves it sitting in the sea clutter and it is "
               "barely detectable (around 3 dB), while above 23 MHz it moves clear and stands 50 to 60 dB "
               "above the background. For a slow target a higher frequency can be far better even though "
               "the echo itself is no stronger."))
    f.append(shot("ui_ship.png", width=5.9 * inch,
                  caption="Ship target at 15 MHz. The footprint is coloured by detectability and is dark, "
                          "and the target circle is red, because at this frequency the ship is lost in sea "
                          "clutter. The chart shows it standing clear only above 23 MHz."))
    f.append(P("With <b>Hops</b> set to 2 the chart extends to 7000 km. Beyond the reach of a single hop, "
               "and sometimes inside it, the two-hop path is the stronger one: its rays leave at a higher "
               "angle where the antennas work better, which can outweigh the extra absorption and the "
               "bounce off the sea."))
    f.append(shot("ui_hops.png", width=5.9 * inch,
                  caption="Two hops: the second footprint lies beyond the first, and the chart runs to 7000 km."))
    f.append(warn("The chart does not update by itself. After moving a slider it still shows the previous "
                  "sweep; the line under the chart says which direction and time it was computed for. Press "
                  "the button again to refresh it."))

    # ------------------------------------------------------------------- CLI
    f.append(P("5. The command-line tools", style_h2))
    f.append(P("Four scripts in the JORNSIM folder produce detailed plots and printed tables. Run them from "
               "a command prompt in that folder. Each opens a plot window, or writes a picture if you add "
               "<b>--save name.png</b>. Add <b>--help</b> to any of them for the full list of options."))
    f.append(table([
        ["Options common to all four", "Meaning (default)"],
        ["--date YYYY-MM-DD", "Date (2026-10-04)"],
        ["--ut hours", "Time in UT (3)"],
        ["--f107 value", "Solar flux F10.7 (150)"],
        ["--mode O | X | none", "Propagation mode: ordinary, extraordinary, or no magnetic field (O)"],
        ["--hops n", "Landings to follow each ray through, bouncing off the ground between them (1). "
                     "More than one hop uses a wider ionosphere grid."],
        ["--workers n", "Processor cores to use, for all but jorn_raytrace.py (all of them). "
                        "1 runs without worker processes."],
        ["--lat, --lon", "Transmitter position (Longreach, approximate)"],
        ["--save file", "Write the plot to a file instead of opening a window"],
    ], [2.3, 4.9]))

    f.append(P("jorn_raytrace.py: one ray", style_h3))
    f.append(code("python jorn_raytrace.py --freq 14 --elev 20 --az 330 --ut 8"))
    f.append(P("Traces a single ray and prints where it lands, its range, peak height, group path and how "
               "far it was pushed off its launch direction. It prints the same ray traced through a "
               "uniform ionosphere for comparison (<b>--stratified</b> plots that version). The plot shows "
               "the ray among a fan of other elevations, and its track over the foF2 map."))
    f.append(shot("cli_ray.png", width=6.3 * inch,
                  caption="jorn_raytrace.py: a 14 MHz ray at 20 degrees elevation, at dusk."))

    f.append(CondPageBreak(4.8 * inch))
    f.append(P("jorn_scan.py: sector footprint", style_h3))
    f.append(code("python jorn_scan.py --freq 15\n"
                  "python jorn_scan.py --freq 15 --save scan.gif"))
    f.append(P("The same scan as the browser screen. It prints the skip distance and far edge for beams "
               "across the sector. Options: <b>--boresight</b>, <b>--sector</b>, <b>--beam-step</b>, "
               "<b>--elev-max</b>, <b>--elev-step</b>. Without --save it shows an animated scan; saving "
               "to a .gif file writes the animation."))
    f.append(shot("cli_scan.png", width=6.3 * inch,
                  caption="jorn_scan.py. Left: range against elevation for the centre beam. The lowest "
                          "point of the curve is the skip distance. Right: the footprint."))

    f.append(CondPageBreak(4.8 * inch))
    f.append(P("jorn_sweep.py: ionogram and MUF", style_h3))
    f.append(code("python jorn_sweep.py --az 330 --range 1500 --fmax 45 --mode both"))
    f.append(P("Sweeps frequency along one direction. The left plot is a synthetic <b>oblique ionogram</b>: "
               "the group path of every ray that lands at the chosen range, against frequency. The E-layer "
               "trace is flat; the F-layer trace has a low ray and a high ray that meet at a nose, and the "
               "nose is the MUF for that range. The right plot shows which ranges each frequency reaches. "
               "It also prints a table of MUF by range and compares its 3000 km MUF with the IRI model's "
               "own figure. Options: <b>--range</b>, <b>--fmin</b>, <b>--fmax</b>, <b>--fstep</b>, "
               "<b>--max-range</b>. <b>--mode both</b> adds the X-mode trace to the ionogram (green "
               "crosses) and takes twice as long; the X trace sits to the right of the O trace, and its "
               "nose is about half a megahertz higher."))
    f.append(shot("cli_sweep.png", width=6.3 * inch, caption="jorn_sweep.py at midday, swept to 45 MHz, with both modes."))
    f.append(box("The default sweep stops at 30 MHz. By day the MUF beyond about 2000 km is higher than "
                 "that, and the table marks such values. Use <b>--fmax 45</b> to see the true MUF."))

    f.append(CondPageBreak(5.6 * inch))
    f.append(P("jorn_link.py: link budget", style_h3))
    f.append(code("python jorn_link.py --az 330 --range 1500 --noise rural"))
    f.append(P("The full version of the link budget panel. It prints the best frequency at each range with "
               "signal / (noise + clutter), plain SNR, clutter-to-noise ratio, whether the target is limited by noise or "
               "clutter, take-off angle, path, path loss, antenna pattern loss, focusing gain and noise level, with a letter for the "
               "strongest noise source (A atmospheric, M man-made, G galactic). The right plot shows these, "
               "two-way absorption and the noise level against frequency at one range."))
    f.append(P("<b>python jorn_noise.py</b> prints the noise level by time of day and frequency on its own."))
    f.append(table([
        ["Radar option", "Meaning (default)"],
        ["--pt-kw", "Transmitter power in kW (560)"],
        ["--gt, --gr", "Transmit and receive antenna gain in dBi (21 and 30)"],
        ["--rcs", "Target radar cross-section in square metres (100)"],
        ["--cit", "Coherent integration time (dwell) in seconds (2)"],
        ["--speed", "Target radial speed in m/s, which sets its Doppler shift (200)"],
        ["--bandwidth", "Waveform bandwidth in kHz, which sets the range cell: 10 kHz is 15 km (10)"],
        ["--aperture", "Receive array length in km, which sets the azimuth beamwidth (3)"],
        ["--sigma0", "Sea clutter strength per Bragg line, in dB (-23)"],
        ["--second-order, --doppler-floor", "Clutter away from the Bragg lines, in dB below them (-30, -90)"],
        ["--no-focusing", "Leave out ray focusing and use plain inverse-square spreading"],
        ["--bounce", "Surface the rays bounce off between hops: sea, wet, average, dry, or flat for a "
                     "perfect mirror (sea)"],
        ["--noise", "Man-made noise at the receiver: quiet, rural, residential or city (quiet)"],
        ["--ground", "Ground in front of the antennas: sea, wet, average, dry, or flat for no elevation "
                     "pattern (average). The browser screen always uses average."],
    ], [2.3, 4.9]))
    f.append(shot("cli_link.png", width=6.3 * inch, caption="jorn_link.py at midday, aircraft target."))
    f.append(P("For a ship, give it a large cross-section, a low speed and a long dwell:"))
    f.append(code("python jorn_link.py --rcs 1000 --speed 8 --cit 30"))
    f.append(shot("cli_link_ship.png", width=6.3 * inch,
                  caption="The same sweep for a ship. Below about 23 MHz it is hidden in sea clutter."))
    f.append(P("With two hops the table's <i>path</i> column shows which route is strongest at each "
               "range, for example 1F for one hop off the F layer or 2F for two:"))
    f.append(code("python jorn_link.py --hops 2"))
    f.append(shot("cli_link_hops.png", width=6.3 * inch, caption="Two hops: coverage out to 6000 km."))

    # ------------------------------------------------------------- the model
    f.append(PageBreak())
    f.append(P("6. How the model works", style_h2))
    f.append(table([
        ["Part", "What JORNSIM does"],
        ["Ionosphere", "The International Reference Ionosphere (PyIRI) gives electron density on a grid "
                       "50 degrees either side of the transmitter, every 2 degrees and every 1 km in height "
                       "from 60 to 700 km. It is rebuilt for each date, time and solar flux."],
        ["Ray tracing", "Each ray is stepped through that grid in three dimensions. Without the "
                        "magnetic field the refractive index is n<super>2</super> = 1 - 80.6 N / "
                        "f<super>2</super> (N electrons per cubic metre, f in Hz), and the ray bends toward "
                        "higher n. Sideways tilts in the ionosphere push rays off their launch direction."],
        ["Magnetic field", "The Earth's field comes from the IGRF model (about 1.25 MHz electron "
                           "gyrofrequency over Longreach). In O or X mode the refractive index is the "
                           "Appleton-Hartree formula, which depends on the angle between the ray and the "
                           "field. O-mode rays turn back where the plasma frequency equals the radar "
                           "frequency; X-mode rays turn back lower down. X is absorbed more than O."],
        ["Group path", "The radar measures delay, not ground distance. Group path is that delay expressed "
                       "as a distance, and is always longer than the ground range."],
        ["Absorption", "Collisions between electrons and air molecules, mostly below 100 km, remove energy. "
                       "The loss is added up along each ray and is roughly proportional to 1 / f<super>2</super>."],
        ["Noise", "External noise from ITU-R P.372, at the transmitter site: atmospheric noise from "
                  "lightning (from the ITU world maps, by month and local time), man-made noise for the "
                  "chosen environment, and galactic noise. The three are added as powers. Atmospheric "
                  "noise dominates at lower frequencies and in the evening; galactic noise at the top of "
                  "the band."],
        ["Antennas", "The gains are peak values. Both antennas are treated as vertically polarised "
                     "elements at ground level, which lose gain toward the horizon because the ground "
                     "reflection cancels the direct wave there. Over average ground the loss each way is "
                     "about 1 dB at 15 degrees elevation, 3 dB at 10 degrees, 7 dB at 5 degrees and 13 dB "
                     "at 2 degrees, so the longest ranges, which need the lowest angles, are weakened most."],
        ["Sea clutter", "The sea in the radar's resolution cell (about 15 km deep and 10 to 20 km wide "
                        "at 1500 km) reflects strongly from waves half a radio wavelength long. That echo "
                        "appears as two sharp Bragg lines at Doppler shifts of plus and minus 0.102 x "
                        "sqrt(f MHz) Hz (0.4 Hz at 15 MHz), 60 to 95 dB above noise in this model, with a weaker "
                        "continuum around them and a faint floor at all Dopplers. A target competes with "
                        "the clutter at its own Doppler shift: an aircraft is far from the lines and is "
                        "limited by noise, while a ship is close to them."],
        ["Ray focusing", "Radio power normally thins out as the square of the distance travelled. The "
                         "ionosphere and the curve of the Earth change that: where neighbouring rays land "
                         "close together the power is concentrated, and where they fan out it is diluted. "
                         "JORNSIM works this out from how far apart rays one elevation step apart come down. "
                         "The gain is largest at the edge of the skip zone and at low angles (3 to 6 dB each "
                         "way), about 1 dB at middle ranges, and negative where rays spread, such as between "
                         "the E and F layers. It applies on the way out and again on the way back."],
        ["Multiple hops", "A ray that reaches the ground is reflected like a mirror and carries on, so "
                          "it can come down again roughly twice as far away. Each bounce costs a little "
                          "power: about 0.3 to 1.7 dB off the sea, 2 to 8 dB off land, taken from the "
                          "surface's reflection coefficients. Absorption is paid again on every pass "
                          "through the lower ionosphere."],
        ["Radar equation", "Echo power = Pt Gt Gr F<super>4</super> &lambda;<super>2</super> &sigma; / "
                           "((4&pi;)<super>3</super> R<super>4</super> L<super>2</super>), with R the group "
                           "path, L the one-way absorption and F the antenna elevation pattern. Noise "
                           "bandwidth is 1 / integration time."],
    ], [1.3, 5.9]))

    f.append(P("7. Accuracy and limits", style_h2))
    f.append(P("Checked", style_h3))
    f.append(bullets([
        "Vertical rays reflect within 1 km of the height where the plasma frequency equals the wave frequency.",
        "The fast scan tracer agrees with a slower high-accuracy tracer to within 40 metres of ground range.",
        "The ray-traced 3000 km MUF agrees with the IRI model's own value to within 1 MHz in five test cases.",
        "The absorption sum matches a direct integral of the same profile to 0.001 dB.",
        "The focusing calculation gives 0 dB for a flat Earth with a flat reflecting layer, and matches "
        "the exact formula for a curved Earth with a curved layer to 0.01 dB (3.4 dB at 10 degrees "
        "elevation, 8.1 dB at 3 degrees).",
        "In a uniform ionosphere the second and third landings fall at exactly two and three times "
        "the first range, with two and three times the absorption.",
        "With the magnetic field, vertical O and X rays reflect within 1 to 2 km of the heights theory "
        "predicts, and shrinking the field to nearly zero reproduces the no-field results to within 5 metres.",
    ]))
    f.append(P("Not modelled, most important first", style_h3))
    f.append(bullets([
        "<b>Noise is the median only.</b> Real atmospheric noise varies by 10 dB or more from day to "
        "day; the ITU decile spreads are not used. The atmospheric-noise code is a port of the ITU "
        "reference program and gives sensible values, but has not been compared with that program's output.",
        "<b>Absorption may be low.</b> It comes out at 40 to 95 percent of an older empirical formula, "
        "with the largest gap at low frequency and low elevation.",
        "<b>One mode at a time.</b> A real radar receives O and X together; JORNSIM traces whichever "
        "one is selected, and does not model how transmitter power divides between them. Absorption with "
        "the field uses a standard approximation.",
        "<b>The real antenna arrays.</b> The elevation pattern is that of a simple vertical element "
        "over uniform ground. JORN's tall arrays and ground screens hold up their low-angle gain better "
        "than this, so long-range SNR here is probably pessimistic.",
        "<b>Clutter is simplified.</b> Three fixed levels (Bragg line, continuum, floor) stand in for "
        "the real Doppler spectrum, which is why the ship chart has sharp bands. Sea state, wind direction "
        "and ionospheric smearing of the lines are not modelled, the whole footprint is treated as open "
        "sea (no land clutter), and the clutter strengths are typical values, not measurements.",
        "<b>Focusing is capped.</b> Ray theory gives unlimited gain exactly at the skip-zone edge; "
        "JORNSIM limits it to 6 dB each way, a figure chosen for this model. Much of the best-frequency "
        "line therefore sits at that cap, and sideways focusing from ionospheric tilts is not included.",
        "<b>The bounce between hops</b> is off a smooth mirror of one surface type everywhere, and "
        "clutter arriving by other hops at the same delay is not counted.",
        "<b>Day-to-day ionosphere.</b> IRI is a monthly average. Storms, sporadic E and travelling "
        "disturbances are absent.",
        "<b>Very long rays.</b> A few low rays travel beyond the 50-degree grid; their landing points are "
        "unreliable. The browser screen drops rays still airborne after 6000 km of path.",
    ]))

    # -------------------------------------------------------- troubleshooting
    f.append(CondPageBreak(4.0 * inch))
    f.append(P("8. Troubleshooting", style_h2))
    f.append(table([
        ["Problem", "What to do"],
        ["The browser shows a blank dark page", "The 3-D library could not be downloaded. Check the "
                                                "internet connection and reload the page."],
        ["The browser says it cannot connect", "The simulator is not running. Start it from the Desktop "
                                               "shortcut and wait for <i>Running at</i> in the control window."],
        ["Control window shows <i>Could not start</i>", "The message names the cause, and the full "
                                                        "details are written to <b>jornsim_error.txt</b> "
                                                        "in the Windows temp folder. A missing package "
                                                        "is fixed with <b>pip install -r requirements.txt</b> "
                                                        "in the JORNSIM folder."],
        ["Status says <i>No returns</i>", "The frequency is above the MUF for this time. Lower the "
                                          "frequency, or move the time toward midday."],
        ["The scan restarts while I drag a slider", "Normal. Each change starts a new scan; release the "
                                                    "slider and wait a few seconds."],
        ["The link budget chart looks out of date", "Press <b>Run frequency sweep</b> again."],
        ["A command-line plot has no map", "The first run downloads coastline data and needs internet "
                                           "access. Without the cartopy package a plain grid is drawn."],
        ["Everything is slow", "Each scan traces 2760 rays, shared between one worker process per "
                               "processor core. A scan or sweep right after changing the date, time or "
                               "solar flux takes a few seconds longer, because every worker rebuilds the "
                               "ionosphere. Close other heavy programs: the workers use all the cores and "
                               "roughly 2 GB of memory between them."],
        ["Two browser tabs give different answers", "Every JORNSIM tab talks to whichever copy of JORNSIM "
                                                    "is running at the time, the exe or the Python "
                                                    "version, and both compute exactly the same thing. "
                                                    "The tabs differ only in their own settings: compare "
                                                    "the target type, where the target circle is, the "
                                                    "time and the hops. The word after the version number "
                                                    "(exe or Python) shows which copy a tab reached when "
                                                    "it loaded."],
        ["Task Manager shows many pythonw processes", "Normal: one per processor core, plus the control "
                                                      "window. They all stop when the control window is closed."],
    ], [2.4, 4.8]))
    f.append(Spacer(1, 6))
    f.append(P("JORNSIM needs Python with the packages in <b>requirements.txt</b> (numpy, scipy, matplotlib, "
               "PyIRI, cartopy, fastapi, uvicorn, websockets). It stores no settings: every start begins "
               "from the same defaults."))
    f.append(Spacer(1, 6))
    f.append(box("Ionosphere model: PyIRI (Forsythe et al., 2023), an implementation of the International "
                 "Reference Ionosphere. Noise: ITU-R Recommendation P.372, with the coefficient data and method of the ITU-R "
                 "Study Group 3 reference software. Coastlines: Natural Earth. "
                 "3-D drawing: Three.js."))

    doc.build(f, onFirstPage=footer, onLaterPages=footer)
    print("wrote", OUT_PATH)


if __name__ == "__main__":
    build()
