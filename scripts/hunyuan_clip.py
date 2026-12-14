"""Short README clip of the Hunyuan 3D studio, cut from the screen recording of the author:
  .venv/bin/python scripts/hunyuan_clip.py [input/hunyuan_3d_studio.mov]
  -> docs/media/hunyuan_3d_studio.webp (README) + .mp4 (full quality). Needs ffmpeg.
The recording itself is 125 MB, above the 100 MB limit of GitHub, so it is not in the repository (see .gitignore).
Three scenes, cropped to what matters and captioned in English; the dark 3D view is brightened and its colour noise removed."""
import os, shutil, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw
from render import MEDIA, _encode, font, save_webp

SRC = sys.argv[1] if len(sys.argv) > 1 else "input/hunyuan_3d_studio.mov"
W, H, BAR, FPS, FADE = 1280, 1130, 78, 24, 8
SCENES = [                                  # caption, start s, end s, speed, crop (x, y, width), gamma
    ("8 photos of the gear cap, one per point of view", 3.0, 4.9, 0.55, (165, 290, 1740), 1.0),
    ("Hunyuan 3D turns them into a 3D model", 7.2, 12.4, 2.1, (940, 420, 1280), 0.70),
    ("The result for the knob body, wear included", 15.6, 24.3, 1.05, (900, 420, 1360), 0.70),
]


def frames(start, end, speed, crop, gamma):
    x, y, w = crop; h = round(w * H / W)
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", str(start), "-t", str(end - start), "-i", SRC, "-vf",
                          f"crop={w}:{h}:{x}:{y},hqdn3d=3:3:6:6,setpts=(PTS-STARTPTS)/{speed},fps={FPS},scale={W}:{H}:flags=lanczos", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    lut = (255 * (np.arange(256) / 255) ** gamma + 0.5).astype(np.uint8)
    while len(b := p.stdout.read(W * H * 3)) == W * H * 3: 
        f = np.frombuffer(b, np.uint8).reshape(H, W, 3)
        if gamma != 1:                      # the black knob hides colour blotches of the recording: neutral grey where it is dark
            g = f @ np.array([0.30, 0.59, 0.11]); c = np.clip((g - 90) / 60, 0, 1)[..., None]
            f = (f * c + g[..., None] * np.array([0.985, 0.99, 1.03]) * (1 - c)).clip(0, 255).astype(np.uint8)
        yield lut[f]
    p.wait()


def page(img, k):
    im = Image.new("RGB", (W, H + BAR), (22, 24, 29)); im.paste(Image.fromarray(img), (0, BAR)); d = ImageDraw.Draw(im)
    d.ellipse([22, 15, 70, 63], fill=(37, 125, 224)); d.text((46, 39), str(k + 1), font=font(30, True), fill="white", anchor="mm")
    d.text((90, 39), SCENES[k][0], font=font(32), fill=(238, 240, 244), anchor="lm")
    for j in range(len(SCENES)): d.ellipse([W - 110 + 32 * j, 32, W - 96 + 32 * j, 46], fill=(37, 125, 224) if j <= k else (70, 74, 82))
    return im


if __name__ == "__main__":
    tmp = tempfile.mkdtemp(prefix="hunyuan_"); n = 0; last = None
    for k, (_, *cut) in enumerate(SCENES):
        for i, f in enumerate(frames(*cut)):
            im = page(f, k)
            if last is not None and i < FADE: im = Image.blend(last, im, (i + 1) / (FADE + 1))
            im.save(os.path.join(tmp, f"f{n:04d}.png"), compress_level=1); n += 1
        last = im
    os.makedirs(MEDIA, exist_ok=True); base = os.path.join(MEDIA, "hunyuan_3d_studio")
    _encode(tmp, FPS, base + ".mp4"); save_webp(tmp, FPS, base + ".webp", 1000, 12, 82); shutil.rmtree(tmp)
