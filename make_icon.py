"""Draw icon.ico: an HF ray leaving the ground, bending in the ionosphere
and coming back down beyond the horizon."""

import math

from PIL import Image, ImageDraw

S = 1024                                    # drawn large, then scaled down


def arc_points(cx, cy, r, a0, a1, n=80):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)),
             cy - r * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
            for i in range(n + 1)]


def main():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, S - 1, S - 1], radius=190, fill=(9, 18, 32))

    # Earth: a big circle whose top shows along the bottom of the icon
    cx, cy, r = S / 2, S * 1.72, S * 1.0
    earth = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    ImageDraw.Draw(earth).ellipse([cx - r, cy - r, cx + r, cy + r],
                                  fill=(24, 84, 150))
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=190,
                                           fill=255)
    img.paste(earth, (0, 0), Image.composite(earth.split()[3], mask.point(
        lambda v: 0), mask))
    d.line(arc_points(cx, cy, r, 60, 120), fill=(120, 190, 255), width=16)

    # ionosphere layers
    d.line(arc_points(cx, cy, r + 470, 62, 118), fill=(255, 179, 71),
           width=30)
    d.line(arc_points(cx, cy, r + 400, 63, 117), fill=(150, 100, 40),
           width=14)

    # rays: a fan from the transmitter, turning over at the layer
    tx = arc_points(cx, cy, r, 108, 108, 1)[0]
    for land, top, colour, width in ((80, 455, (255, 90, 60), 26),
                                     (89, 425, (255, 140, 110), 16),
                                     (72, 462, (255, 140, 110), 16)):
        end = arc_points(cx, cy, r, land, land, 1)[0]
        mid = arc_points(cx, cy, r + top * 1.45, (108 + land) / 2,
                         (108 + land) / 2, 1)[0]
        pts = []
        for i in range(61):                 # quadratic Bezier
            t = i / 60
            pts.append(((1 - t) ** 2 * tx[0] + 2 * t * (1 - t) * mid[0]
                        + t * t * end[0],
                        (1 - t) ** 2 * tx[1] + 2 * t * (1 - t) * mid[1]
                        + t * t * end[1]))
        d.line(pts, fill=colour, width=width, joint="curve")
    d.ellipse([tx[0] - 34, tx[1] - 34, tx[0] + 34, tx[1] + 34],
              fill=(255, 255, 255))

    img.save("icon.ico", sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128,
                                                 256)])


if __name__ == "__main__":
    main()
