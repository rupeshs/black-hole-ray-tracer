# Black Hole Ray Tracer

A physics-based black hole renderer in C and Python. It follows light rays through the curved spacetime around a non-spinning (Schwarzschild) black hole.

All of the code was written by Claude Opus 5.6 from short prompts. No AI image or video generator was used.

![Black hole render](blackhole-render.jpg)

[YouTube video Link](https://www.youtube.com/watch?v=4dJ-KPX-tgU)

## What you are seeing

- **Dark centre:** the black hole's shadow.
- **Arch above and band below:** the far side of the same flat disc, bent into view by gravity.
- **Thin inner ring:** light that looped around the black hole before escaping.
- **Brighter left side:** gas moving towards the camera at up to half the speed of light.

## Requirements

- Linux, or Windows with WSL. On a Mac, use GCC from Homebrew, because Apple's default compiler does not accept `-fopenmp`.
- GCC with OpenMP
- Python 3 with `numpy` and `opencv-python`
- FFmpeg and about 4 GB of free memory (video only)

No graphics card is needed.

```bash
pip install numpy opencv-python
```

## Render an image

Quick preview:

```bash
gcc -O3 -march=native -ffast-math -fopenmp black_hole.c -o black_hole -lm
./black_hole 1280 720 1 8 -11 40 40 0 -0.02 image.raw
python3 finish_image.py image.raw 1280 720 black-hole.png 0.62
```

Full 4K:

```bash
./black_hole 3840 2160 3 8 -11 40 40 0 -0.02 image.raw
python3 finish_image.py image.raw 3840 2160 black-hole.png 0.62
```

The 4K image took about 4 minutes on 2 CPU cores.

### Settings

`./black_hole` takes these values, in this order:

| Setting | Example | Meaning |
|---|---|---|
| Width | `3840` | Image width in pixels |
| Height | `2160` | Image height in pixels |
| Samples | `3` | Rays per pixel, squared (3 means 9 rays) |
| Tilt | `8` | Camera height above the disc, in degrees |
| Roll | `-11` | Sideways camera tilt, in degrees |
| Field of view | `40` | Horizontal, in degrees |
| Distance | `40` | Camera distance, in event horizon radii |
| Offset X | `0` | Shifts the view sideways |
| Offset Y | `-0.02` | Shifts the view up or down |
| Output | `image.raw` | Raw file for `finish_image.py` |

The last value given to `finish_image.py` (`0.62`) is the exposure. Higher is brighter.

To change the gas colour, edit `TP` in `black_hole.c`. Higher is bluer, lower is redder.

## Render the video

```bash
gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC black_hole_video.c -o black_hole_video.so -lm
python3 make_video.py test 0
python3 make_video.py full
```

`test 0` saves the first frame as `t0.png`, so you can check it first. `full` makes `black-hole-loop.mp4`: 1920 × 1080, 30 fps, 10 seconds. It took about 17 minutes on 2 CPU cores.

## How it works

1. Rays are sent backwards from the camera through each pixel.
2. Each ray moves in small steps (RK4 integration), and gravity bends it at every step.
3. Rays that fall in stay black, rays that cross the disc pick up light, and rays that escape show the stars.
4. Doppler shift and gravitational redshift change the colour and brightness of the gas.
5. Python adds the glow and adjusts the brightness.

For the video, the camera does not move, so the ray paths are calculated once and only the gas is updated for each frame.

## Accuracy

The light bending was compared with the exact formulas:

| Check | This code | Exact |
|---|---|---|
| Closest a ray can pass without being captured (event horizon radii) | 2.598 | 2.598 |
| Bending of a ray aimed 5 horizon radii from the centre | 33.827° | 33.827° |
| Bending of a ray aimed 20 horizon radii from the centre | 6.194° | 6.194° |

Some parts are simplified or artistic:

- The gas is set to about 5,000 °C to give a warm colour. Real inner discs are usually much hotter and bluer.
- The gas swirls are generated texture, not a fluid simulation.
- The brightness range is compressed so both sides of the disc are visible.
- The black hole does not spin, and the extra travel time of light from the far side is ignored.
- The shadow is about 1% too large, because a small correction for the camera's position is left out.
- The stars are invented, although their light is bent correctly.

## Files

| File | Purpose |
|---|---|
| `black_hole.c` | Traces the rays for the image |
| `finish_image.py` | Adds the glow and saves the PNG |
| `black_hole_video.c` | Traces the rays once, then draws each video frame |
| `make_video.py` | Runs the video code and saves the MP4 |
