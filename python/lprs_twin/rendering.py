"""Rendered plate crops: a synthetic plate is drawn, projected through the simulated pinhole camera,
degraded (occlusion, motion blur, defocus, noise, JPEG) and rectified with imperfect corners.
This is image synthesis with a simple sensor model. It is not photorealistic and not field data."""
from dataclasses import dataclass
from pathlib import Path
import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SYMBOLS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
LENGTH = 7
NET_W, NET_H = 140, 32          # recogniser input
FONT = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSansMono-Bold.ttf"   # shipped with matplotlib
SS = 3                          # supersampling factor of the sensor image


@dataclass(frozen=True)
class PlateLook:
    """Appearance shared by every camera and frame that sees the same plate."""
    text: np.ndarray
    paper: float
    ink: float
    gradient: float
    dirt: tuple                 # (x, y, rx, ry, angle, opacity, grey), x and y in plate units


def sample_look(rng, text=None, dirt_mean=1.5):
    text = rng.integers(0, 36, LENGTH) if text is None else text
    dirt = tuple((rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(.01, .07), rng.uniform(.05, .35),
                  rng.uniform(0, 180), rng.uniform(.3, .95), rng.uniform(.1, .6)) for _ in range(rng.poisson(dirt_mean)))
    return PlateLook(np.asarray(text), rng.uniform(.55, .95), rng.uniform(.03, .22), rng.uniform(-.25, .25), dirt)


class Renderer:
    def __init__(self, plate, px_per_mm=1.0, font_path=None, out=(NET_W, NET_H)):
        font_file = str(font_path or FONT)
        self.plate, self.out = plate, out
        self.W, self.H = int(round(plate["width"] * 1000 * px_per_mm)), int(round(plate["height"] * 1000 * px_per_mm))
        self.margin = 0.042                                  # fraction of the width on each side
        cell = self.W * (1 - 2 * self.margin) / LENGTH
        cap = plate["char_height"] * 1000 * px_per_mm
        size = 100
        box = ImageFont.truetype(font_file, size).getbbox("H")
        font = ImageFont.truetype(font_file, int(round(size * cap / (box[3] - box[1]))))
        self.glyphs = []
        for ch in SYMBOLS:
            im = Image.new("L", (int(cell * 2), self.H), 0)
            b = font.getbbox(ch)
            ImageDraw.Draw(im).text((cell - (b[0] + b[2]) / 2, (self.H - cap) / 2 - font.getbbox("H")[1]), ch, font=font, fill=255)
            g = np.asarray(im, np.float32) / 255
            w = (b[2] - b[0])
            if w > .92 * cell:                               # condense glyphs that would touch their neighbours
                k = .92 * cell / w
                M = np.float32([[k, 0, cell * (1 - k)], [0, 1, 0]])
                g = cv2.warpAffine(g, M, (g.shape[1], g.shape[0]), flags=cv2.INTER_AREA)
            c = g.shape[1] // 2
            h = int(cell // 2)
            self.glyphs.append(g[:, c - h:c + h])
        self.cell = cell

    def texture(self, look):
        a = np.zeros((self.H, self.W), np.float32)
        for k, s in enumerate(look.text):
            g = self.glyphs[int(s)]
            x = int(round(self.W * self.margin + (k + .5) * self.cell - g.shape[1] / 2))
            a[:, x:x + g.shape[1]] = np.maximum(a[:, x:x + g.shape[1]], g)
        t = look.paper * (1 - a) + look.ink * a
        t = t * (1 + look.gradient * np.linspace(-.5, .5, self.W, dtype=np.float32))[None]
        for x, y, rx, ry, ang, op, grey in look.dirt:
            m = np.zeros_like(t)
            cv2.ellipse(m, (int(x * self.W), int(y * self.H)), (max(int(rx * self.W), 1), max(int(ry * self.H), 1)),
                        ang, 0, 360, float(op), -1)
            m = cv2.GaussianBlur(m, (0, 0), 3)
            t = t * (1 - m) + grey * m
        return t

    def crop(self, tex, corners_px, blur_vec_px, rng, hidden=None, defocus=0.6, gain=1.0, noise=1.0):
        """corners_px (4,2): image positions of the top-left, top-right, bottom-right and bottom-left corner
        as the camera sees them. Returns the rectified recogniser input, float32 in [0,1]."""
        if hidden is not None and hidden.any():
            tex = tex.copy()
            for j in range(3):                               # sample rows run from the bottom of the plate upwards
                for i in range(7):
                    if hidden[j * 7 + i]:
                        y0, y1 = int((2 - j) * self.H / 3), int(np.ceil((3 - j) * self.H / 3))
                        c = 6 - i                            # samples run along world +x, which is image-left
                        x0, x1 = int(c * self.W / 7), int(np.ceil((c + 1) * self.W / 7))
                        tex[y0:y1, x0:x1] = .12
        q = np.asarray(corners_px, np.float64)
        pad = 5
        o = np.floor(q.min(0)) - pad
        w, h = (np.ceil(q.max(0)) + pad - o).astype(int)
        src = np.float32([[0, 0], [self.W, 0], [self.W, self.H], [0, self.H]])
        dst = np.float32((q - o) * SS)
        shrink = self.H / max(np.linalg.norm(dst[3] - dst[0]), 1e-3)
        if shrink > 1:
            tex = cv2.GaussianBlur(tex, (0, 0), .5 * shrink)
        P = cv2.getPerspectiveTransform(src, dst)
        im = cv2.warpPerspective(tex, P, (int(w * SS), int(h * SS)), flags=cv2.INTER_LINEAR, borderValue=.25)
        n = float(np.hypot(*blur_vec_px)) * SS
        if n > 1:                                            # linear motion blur along the image motion
            k = int(np.ceil(n)) | 1
            ker = np.zeros((k, k), np.float32)
            d = np.asarray(blur_vec_px) / np.hypot(*blur_vec_px) * (n / 2)
            c = np.array([k // 2, k // 2])
            cv2.line(ker, tuple(int(v) for v in np.round(c - d)), tuple(int(v) for v in np.round(c + d)), 1.0, 1)
            im = cv2.filter2D(im, -1, ker / ker.sum())
        im = cv2.GaussianBlur(im, (0, 0), defocus * SS)
        im = cv2.resize(im, (int(w), int(h)), interpolation=cv2.INTER_AREA)
        im = np.clip(im * gain, 0, 1)
        im = im + noise * rng.normal(0, 1, im.shape) * np.sqrt(.0004 + .0012 * im)   # read noise and shot noise
        im8 = np.clip(im * 255, 0, 255).astype(np.uint8)
        im8 = cv2.imdecode(cv2.imencode(".jpg", im8, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(70, 96))])[1], 0)
        # plate localiser: true corners plus error of 0.3 px and 2 % of the plate height
        ph = np.linalg.norm(q[3] - q[0])
        got = (q - o + rng.normal(0, .3 + .02 * ph, (4, 2))).astype(np.float32)
        ow, oh = self.out
        tgt = np.float32([[0, 0], [ow, 0], [ow, oh], [0, oh]])
        out = cv2.warpPerspective(im8, cv2.getPerspectiveTransform(got, tgt), (ow, oh), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
        return out.astype(np.float32) / 255


class PhotoRenderer(Renderer):
    """Uses the photograph of a real plate as the texture instead of drawn characters. The photograph is stretched to
    the nominal plate rectangle, so only its own (small) perspective is carried over."""
    def __init__(self, plate, photo_grey, out=(192, 64)):
        self.plate, self.out = plate, out
        self.H, self.W = photo_grey.shape
        self.tex = photo_grey.astype(np.float32) / 255


def plate_corners(cam, x, y, z, plate):
    """Image corners (TL, TR, BR, BL in reading order) of a plate facing -z.
    Seen from the camera, image-right is world -x, so the reader's left edge is at +width/2."""
    w, h = plate["width"] / 2, plate["height"] / 2
    pts = np.array([[x + w, y + h, z], [x - w, y + h, z], [x - w, y - h, z], [x + w, y - h, z]])
    return cam.project(pts)[0]
