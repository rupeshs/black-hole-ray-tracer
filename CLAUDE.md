# Black hole ray tracer

C ray tracer for a non-spinning (Schwarzschild) black hole, with Python for the glow and video. See README.md for all build and run commands.

## Quick check after any change

```bash
gcc -O3 -march=native -ffast-math -fopenmp black_hole.c -o black_hole -lm
./black_hole 1280 720 1 8 -11 40 40 0 -0.02 image.raw
python3 finish_image.py image.raw 1280 720 black-hole.png 0.62
```

Look at the preview before starting a 4K render (about 4 minutes on 2 cores) or a full video (about 17 minutes). For video changes, rebuild the library and run `python3 make_video.py test 0` first.

## Rules

- Units: 1 = event horizon radius. The disc's inner edge belongs near 3.
- `black_hole.c` and `black_hole_video.c` share the noise, gas texture, colour, star and gravity code. Make changes to those parts in both files.
- The ray step sizes inside the disc differ between the two files on purpose. The video uses larger steps for speed.
- Do not change `acc()` for looks. It is the exact light-bending formula. A ray should be captured below 2.598 horizon radii.
- Keep the README's accuracy section honest: say which parts are physics and which are artistic.
- Do not commit `.raw`, `.so` or compiled files.
