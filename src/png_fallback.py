"""Tiny standard-library PNG line chart, used only if matplotlib is missing.

Part of a toy illustration on synthetic data. It draws a grayscale line chart
with a log y axis, a 3x5 pixel font, dashed lines and simple markers, then
writes the image with zlib and struct. No third-party packages are needed.
"""

import math
import struct
import zlib

W, H = 900, 600

# 3x5 bitmap glyphs, rows top to bottom, "1" means an ink pixel.
FONT = {
    "A": "010101111101101", "B": "110101110101110", "C": "011100100100011",
    "D": "110101101101110", "E": "111100110100111", "F": "111100110100100",
    "G": "011100101101011", "H": "101101111101101", "I": "111010010010111",
    "J": "001001001101010", "K": "101101110101101", "L": "100100100100111",
    "M": "101111111101101", "N": "110101101101101", "O": "010101101101010",
    "P": "110101110100100", "Q": "010101101110011", "R": "110101110101101",
    "S": "011100010001110", "T": "111010010010010", "U": "101101101101111",
    "V": "101101101101010", "W": "101101111111101", "X": "101101010101101",
    "Y": "101101010010010", "Z": "111001010100111",
    "0": "111101101101111", "1": "010110010010111", "2": "110001010100111",
    "3": "110001010001110", "4": "101101111001001", "5": "111100110001110",
    "6": "011100111101111", "7": "111001010010010", "8": "111101111101111",
    "9": "111101111001110", " ": "000000000000000", ".": "000000000000010",
    ",": "000000000010100", "(": "001010010010001", ")": "100010010010100",
    "-": "000000111000000", "/": "001001010100100", ":": "000010000010000",
    "=": "000111000111000", "%": "101001010100101", "+": "000010111010000",
    "?": "111001010000010",
}


class Canvas:
    """A grayscale pixel buffer (0 is black, 255 is white)."""

    def __init__(self, w=W, h=H):
        self.w = w
        self.h = h
        self.px = bytearray([255]) * (w * h)

    def set(self, x, y, gray=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = gray

    def line(self, x0, y0, x1, y1, gray=0, width=1, dash=None, phase=0):
        """Bresenham line. dash is (on, off) in pixels. Returns the dash phase."""
        x0, y0, x1, y1 = (int(round(v)) for v in (x0, y0, x1, y1))
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx + dy
        while True:
            if dash is None or phase % (dash[0] + dash[1]) < dash[0]:
                for ox in range(width):
                    for oy in range(width):
                        self.set(x0 + ox, y0 + oy, gray)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 >= dy:
                err += dy
                x0 += sx
            if e2 <= dx:
                err += dx
                y0 += sy
            phase += 1
        return phase

    def marker(self, x, y, kind, gray=0, r=4):
        """Hollow square (o), filled square (s) or filled triangle (^)."""
        x, y = int(round(x)), int(round(y))
        if kind == "^":
            for row in range(2 * r + 1):
                half = row // 2
                for d in range(-half, half + 1):
                    self.set(x + d, y - r + row, gray)
            return
        for d in range(-r, r + 1):
            for e in range(-r, r + 1):
                edge = abs(d) == r or abs(e) == r
                if kind == "s" or edge:
                    self.set(x + d, y + e, gray)
                else:
                    self.set(x + d, y + e, 255)

    def text(self, x, y, s, scale=2, gray=0):
        """Draw upper-case text with the 3x5 font. Each char is 4*scale wide."""
        x, y = int(round(x)), int(round(y))
        for ch in s.upper():
            glyph = FONT.get(ch, FONT["?"])
            for r in range(5):
                for c in range(3):
                    if glyph[r * 3 + c] == "1":
                        for ddy in range(scale):
                            for ddx in range(scale):
                                self.set(x + c * scale + ddx, y + r * scale + ddy, gray)
            x += 4 * scale

    def save(self, path):
        """Write an 8-bit grayscale PNG."""
        rows = [b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w]) for y in range(self.h)]
        raw = b"".join(rows)

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n")
            f.write(chunk(b"IHDR", ihdr))
            f.write(chunk(b"IDAT", zlib.compress(raw, 9)))
            f.write(chunk(b"IEND", b""))


def line_chart(path, xs, series, title, xlabel, ylabel, xlim, ylim,
               xticks, yticks, note=""):
    """Draw a log-y line chart.

    series is a list of dicts with keys: label, ys, gray (0-255),
    dash (None or (on, off)), marker (o, s or ^), vline (x value or None).
    """
    c = Canvas()
    left, right, top, bottom = 110, 870, 70, 510
    ly0, ly1 = math.log10(ylim[0]), math.log10(ylim[1])

    def px(x):
        return left + (x - xlim[0]) / (xlim[1] - xlim[0]) * (right - left)

    def py(y):
        y = min(max(y, ylim[0]), ylim[1])
        return bottom - (math.log10(y) - ly0) / (ly1 - ly0) * (bottom - top)

    for yt in yticks:  # light gridlines and y tick labels
        c.line(left, py(yt), right, py(yt), gray=215, dash=(3, 5))
        c.line(left - 6, py(yt), left, py(yt))
        lab = f"{yt:g}"
        c.text(left - 12 - len(lab) * 8, py(yt) - 5, lab)
    for xt in xticks:
        c.line(px(xt), bottom, px(xt), bottom + 6)
        lab = f"{xt:g}"
        c.text(px(xt) - len(lab) * 4, bottom + 12, lab)
    for s in series:  # thin vertical marks at analytic bottleneck rates
        if s.get("vline") is not None and xlim[0] <= s["vline"] <= xlim[1]:
            c.line(px(s["vline"]), top, px(s["vline"]), bottom, gray=s["gray"], dash=(2, 4))
    c.line(left, top, right, top)
    c.line(left, bottom, right, bottom)
    c.line(left, top, left, bottom)
    c.line(right, top, right, bottom)

    for s in series:  # curves, then markers on top
        phase = 0
        pts = [(px(x), py(y)) for x, y in zip(xs, s["ys"])]
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            phase = c.line(xa, ya, xb, yb, gray=s["gray"], width=2, dash=s["dash"], phase=phase)
        for xa, ya in pts:
            c.marker(xa, ya, s["marker"], gray=s["gray"])

    for i, s in enumerate(series):  # legend in the upper left of the plot area
        ly = top + 18 + i * 22
        c.line(left + 15, ly, left + 55, ly, gray=s["gray"], width=2, dash=s["dash"])
        c.marker(left + 35, ly, s["marker"], gray=s["gray"])
        c.text(left + 65, ly - 5, s["label"])

    c.text(W / 2 - len(title) * 4, 16, title)
    c.text(left, top - 22, ylabel)
    c.text((left + right) / 2 - len(xlabel) * 4, bottom + 38, xlabel)
    if note:
        c.text(left, bottom + 64, note)
    c.save(path)
