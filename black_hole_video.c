// Black hole video renderer. Code written by Claude Opus 5.6.
// Used as a library by make_video.py. Needs about 4 GB of free memory at 1080p.
//
// Build:  gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC black_hole_video.c -o
// black_hole_video.so -lm Run:    python3 make_video.py full

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>
typedef struct {
  float x, y, z;
} V;
// ---------- small vector helpers ----------
static inline V v3(float x, float y, float z) {
  V a = {x, y, z};
  return a;
}
static inline V add(V a, V b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline V mul(V a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) {
  return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline V norm(V a) { return mul(a, 1 / sqrtf(dot(a, a))); }
static inline float cl(float x, float a, float b) { return x < a ? a : x > b ? b : x; }
static inline float ss(float a, float b, float x) {
  x = cl((x - a) / (b - a), 0, 1);
  return x * x * (3 - 2 * x);
}
// ---------- procedural noise ----------
static inline uint32_t H(int x, int y, int z) {
  uint32_t h = x * 374761393u + y * 668265263u + z * 2147483647u;
  h = (h ^ (h >> 13)) * 1274126177u;
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  return h ^ (h >> 13);
}
static inline float hf(int x, int y, int z) { return (H(x, y, z) >> 8) * (1.f / 16777216.f); }
// value noise, x periodic with period P (0=none)
static float ns(float x, float y, float z, int P) {
  int i = floorf(x), j = floorf(y), k = floorf(z);
  float u = x - i, v = y - j, w = z - k;
  u = u * u * u * (u * (u * 6 - 15) + 10);
  v = v * v * v * (v * (v * 6 - 15) + 10);
  w = w * w * (3 - 2 * w);
  int i1 = i + 1;
  if (P) {
    i = ((i % P) + P) % P;
    i1 = ((i1 % P) + P) % P;
  }
#define L(a, b, t) ((a) + ((b) - (a)) * (t))
  float a = L(L(hf(i, j, k), hf(i1, j, k), u), L(hf(i, j + 1, k), hf(i1, j + 1, k), u), v);
  float b = L(L(hf(i, j, k + 1), hf(i1, j, k + 1), u),
              L(hf(i, j + 1, k + 1), hf(i1, j + 1, k + 1), u), v);
  return L(a, b, w);
}
static float fbm(float x, float y, float z, int P, int o) {
  float s = 0, a = .5, n = 0;
  for (; o--;) {
    s += a * ns(x, y, z, P);
    n += a;
    a *= .55;
    x *= 2;
    y *= 2;
    z = z * 2 + 7.3;
    P *= 2;
  }
  return s / n;
}
#define NR 1400
#define NP 6144
#define NZ 5
#define RI 2.7f
#define RO 16.f
// ---------- gas texture: swirls sheared by orbital motion, stored by (height, radius, angle)
// ----------
static float *T3;
static void mktex() {
  T3 = malloc(sizeof(float) * NR * NP * NZ);
#pragma omp parallel for collapse(2) schedule(dynamic, 8)
  for (int k = 0; k < NZ; k++)
    for (int i = 0; i < NR; i++) {
      float r = RI * powf(RO / RI, (float)i / (NR - 1)), lr = logf(r);
      for (int j = 0; j < NP; j++) {
        float p = (float)j / NP;
        float zz = k * .35f;
        float s1 = p - 2.2f * powf(r / 3, -1.5f), s2 = p - 7.f * powf(r / 3, -1.5f);
        float warp = fbm(s1 * 6, lr * 5, zz + 3, 6, 3) - .5f;
        float big = fbm(s1 * 5, lr * 5 + warp * 1.2f, zz, 5, 4);
        float fil = fbm(s2 * 10, lr * 34 + warp * 5, zz + 11, 10, 5);
        float fine = fbm(s2 * 26, lr * 130 + warp * 14, zz + 23, 26, 4);
        float ridge = 1 - fabsf(2 * fbm(s1 * 9, lr * 17 + warp * 4, zz + 41, 9, 5) - 1);
        ridge = powf(ridge, 5);
        float d = .025f + 1.9f * ss(.30f, .74f, big) * ss(.28f, .74f, fil) * (.45f + 1.1f * fine) +
                  .6f * ridge * fil + .5f * ss(.5f, .8f, fil) * fine;
        T3[(k * (size_t)NR + i) * NP + j] = d;
      }
    }
}
static inline float tex(float r, float ph, float zn) { // zn in [0,1]
  float a = logf(r / RI) / logf(RO / RI) * (NR - 1);
  if (a < 0)
    a = 0;
  if (a > NR - 1.001f)
    a = NR - 1.001f;
  float b = ph * (1 / (2 * M_PI));
  b = (b - floorf(b)) * NP;
  float c = cl(zn, 0, .9999f) * (NZ - 1);
  int i = a, j = b, k = c;
  a -= i;
  b -= j;
  c -= k;
  j %= NP;
  int j1 = (j + 1) % NP;
  float o[2];
  for (int q = 0; q < 2; q++) {
    float *t = T3 + ((k + q) * (size_t)NR + i) * NP;
    o[q] = L(L(t[j], t[j1], b), L(t[NP + j], t[NP + j1], b), a);
  }
  return L(o[0], o[1], c);
}
// ---------- colour of glowing gas at a given temperature ----------
// blackbody -> linear sRGB, luminance normalised
static float BB[1024][3];
static float g2(float x, float m, float a, float b) {
  float t = (x - m) / (x < m ? a : b);
  return expf(-.5f * t * t);
}
static void mkbb() {
  for (int i = 0; i < 1024; i++) {
    float T = 800 + i * 24.f, X = 0, Y = 0, Z = 0;
    for (float l = 380; l < 780; l += 5) {
      float um = l * 1e-3f, B = powf(um, -5) / (expf(14388.f / (um * T)) - 1);
      X += B * (1.056f * g2(l, 599.8, 37.9, 31) + .362f * g2(l, 442, 16, 26.7) -
                .065f * g2(l, 501.1, 20.4, 26.2));
      Y += B * (.821f * g2(l, 568.8, 46.9, 40.5) + .286f * g2(l, 530.9, 16.3, 31.1));
      Z += B * (1.217f * g2(l, 437, 11.8, 36) + .681f * g2(l, 459, 26, 13.8));
    }
    X /= Y;
    Z /= Y;
    float c[3] = {3.2406f * X - 1.5372f - .4986f * Z, -.9689f * X + 1.8758f + .0415f * Z,
                  .0557f * X - .204f + 1.057f * Z};
    for (int k = 0; k < 3; k++)
      BB[i][k] = c[k] < 0 ? 0 : c[k];
  }
}
static inline float *bb(float T) {
  int i = (T - 800) / 24;
  return BB[i < 0 ? 0 : i > 1023 ? 1023 : i];
}
static float PX, PSF;
// ---------- faint background haze ----------
static void sky(V d, float *o) {
  V n = norm(v3(.35, .55, .76));
  float b = dot(d, n);
  float f = fbm(d.x * 3 + 9, d.y * 3 + 5, d.z * 3 + 2, 0, 6),
        f2 = fbm(d.x * 7 + 1, d.y * 7 + 3, d.z * 7 + 8, 0, 6);
  float band = expf(-b * b * 9) * ss(.3f, .75f, f) * (.25f + 1.2f * ss(.35f, .65f, f2));
  o[0] = .0012f + .034f * band;
  o[1] = .0014f + .027f * band;
  o[2] = .0022f + .027f * band;
}
// ---------- stars: each one stays a sharp point, brightened or dimmed by the lensing ----------
static void stars(V d, V dx, V dy, float *o) {
  float ax = fabsf(d.x), ay = fabsf(d.y), az = fabsf(d.z);
  int face;
  V U, Vv, Wv;
  if (ax > ay && ax > az) {
    face = d.x > 0;
    Wv = v3(d.x > 0 ? 1 : -1, 0, 0);
    U = v3(0, 1, 0);
    Vv = v3(0, 0, 1);
  } else if (ay > az) {
    face = 2 + (d.y > 0);
    Wv = v3(0, d.y > 0 ? 1 : -1, 0);
    U = v3(1, 0, 0);
    Vv = v3(0, 0, 1);
  } else {
    face = 4 + (d.z > 0);
    Wv = v3(0, 0, d.z > 0 ? 1 : -1);
    U = v3(1, 0, 0);
    Vv = v3(0, 1, 0);
  }
  float w = dot(d, Wv), u = dot(d, U) / w, v = dot(d, Vv) / w;
  float a = (dot(dx, U) - u * dot(dx, Wv)) / w, b = (dot(dy, U) - u * dot(dy, Wv)) / w,
        c = (dot(dx, Vv) - v * dot(dx, Wv)) / w, e = (dot(dy, Vv) - v * dot(dy, Wv)) / w;
  float det = a * e - b * c;
  if (fabsf(det) < 1e-14f)
    return;
  float mag = PX * PX / fabsf(det);
  if (mag > 5)
    mag = 5;
  if (mag < .02f)
    return;
  static const float N[3] = {150, 62, 20}, A[3] = {.13f, .5f, 2.6f}, D[3] = {.42f, .36f, .26f};
  for (int l = 0; l < 3; l++) {
    float x = u * N[l], y = v * N[l];
    int i0 = floorf(x), j0 = floorf(y), s = face + l * 10;
    for (int j = j0 - 1; j <= j0 + 1; j++)
      for (int i = i0 - 1; i <= i0 + 1; i++) {
        if (hf(i, j, s + 100) > D[l])
          continue;
        float du = (i + hf(i, j, s + 200) - x) / N[l], dv = (j + hf(i, j, s + 300) - y) / N[l];
        float X = (e * du - b * dv) / det, Y = (a * dv - c * du) / det, q = hf(i, j, s + 400),
              sg = PSF * (l == 2 ? 1.25f : 1), d2 = (X * X + Y * Y) / (sg * sg);
        if (d2 > 18)
          continue;
        float I = A[l] * (.15f + .5f * powf(1.02f - q, -.8f)) * mag * expf(-.5f * d2);
        float t = hf(i, j, s + 500), *cc = bb(3300 + t * t * 9000);
        for (int k = 0; k < 3; k++)
          o[k] += I * cc[k];
      }
  }
}
// ---------- gravity: bends a light ray at position p. h2 = squared angular momentum.
// This reproduces exact light paths around a non-spinning (Schwarzschild) black hole ----------
static inline V acc(V p, float h2) {
  float r2 = dot(p, p), r = sqrtf(r2);
  return mul(p, -1.5f * h2 / (r2 * r2 * r));
}
#define KAP 9.f
#define TP 5200.f

typedef struct {
  float a, ph;
  float g;
  int16_t z;
  uint16_t ds;
} Smp; // one disc sample along a ray
typedef struct {
  Smp *s;
  uint16_t *n;
  int c, m;
  uint8_t *e, *sp;
} Row;
static Row *rows;
static int W_, H_, S_;
static float *bg;
static uint8_t *esc;
static float MU[NZ][NR];
#define TQ 4096
static float tR[TQ], tw[TQ], te[TQ], to[TQ], tp[TQ];
static float LR;
// ---------- follow one ray and remember every point where it crosses the disc ----------
static int rec(V p, V v, float jit, Row *rw, V *od) {
  V hv = cross(p, v);
  float h2 = dot(hv, hv), r0 = sqrtf(dot(p, p));
  float E = sqrtf(1 - h2 / (r0 * r0 * r0));
  int cnt = 0;
  for (int n = 0; n < 1500; n++) {
    float r = sqrtf(dot(p, p));
    if (r < 1.01f) {
      rw->n[-1] = cnt;
      return 0;
    }
    if (r > 60 && dot(p, v) > 0)
      break;
    float sp = sqrtf(dot(v, v)), dt = .07f * r;
    if (r < 6)
      dt = .05f * r * cl((r - .6f) / 2, .25f, 1);
    float R = sqrtf(p.x * p.x + p.y * p.y), hh = .0085f * R + .006f, az = fabsf(p.z);
    int in = 0;
    if (R > RI - .6f && R < RO + 1) {
      float lim = az - 3 * hh;
      if (lim > 0) {
        float m = lim * .8f + .25f * hh;
        if (m < dt)
          dt = m;
      } else {
        dt = fminf(dt, .75f * hh + .022f * R * (1 - fminf(1, fabsf(v.z) / sp * 6)));
        in = R > RI && R < RO;
      }
    } else if (az < 1 && R < RO + 4 && R >= RO + 1)
      dt = fminf(dt, .25f);
    dt /= sp;
    if (in && n)
      dt *= .7f + .6f * jit;
    if (in) {
      float zz = p.z / hh;
      if (fabsf(zz) < 2.7f && cnt < 400) {
        if (rw->c == rw->m) {
          rw->m = rw->m * 2 + 4096;
          rw->s = realloc(rw->s, rw->m * sizeof(Smp));
        }
        float ph = atan2f(p.y, p.x) * (1 / (2 * M_PI));
        Smp *q = rw->s + rw->c++;
        cnt++;
        q->a = logf(R / RI) / LR;
        q->ph = ph - floorf(ph);
        q->g = sqrtf(1 - 1.5f / R) / (1 + sqrtf(.5f / (R * R * R)) * hv.z / E);
        q->z = zz * 10000;
        q->ds = fminf(dt * sp * 60000, 65535);
      }
    }
    // RK4 integration step
    V k1 = acc(p, h2), p2 = add(p, mul(v, dt * .5f)), v2 = add(v, mul(k1, dt * .5f)),
      k2 = acc(p2, h2);
    V p3 = add(p, mul(v2, dt * .5f)), v3_ = add(v, mul(k2, dt * .5f)), k3 = acc(p3, h2),
      p4 = add(p, mul(v3_, dt)), v4 = add(v, mul(k3, dt)), k4 = acc(p4, h2);
    p = add(p, mul(add(add(v, mul(add(v2, v3_), 2)), v4), dt / 6));
    v = add(v, mul(add(add(k1, mul(add(k2, k3), 2)), k4), dt / 6));
  }
  rw->n[-1] = cnt;
  *od = norm(v);
  return sqrtf(dot(p, p)) > 5;
}
static inline float tx(const float *T, float b, float c, float a) {
  b = (b - floorf(b)) * NP;
  int j = b;
  b -= j;
  if (j >= NP)
    j = 0;
  int j1 = j + 1 == NP ? 0 : j + 1;
  const float *u = T, *w = T + NP, *x = T + (size_t)NR * NP, *y = x + NP;
  return L(L(L(u[j], u[j1], b), L(w[j], w[j1], b), a), L(L(x[j], x[j1], b), L(y[j], y[j1], b), a),
           c);
}
// ---------- camera setup and ray tracing, done once because the camera never moves ----------
double setup(int W, int Ht, int S, float inc, float roll, float fov, float dist, float ox,
             float oy) {
  LR = logf(RO / RI);
  mktex();
  mkbb();
  W_ = W;
  H_ = Ht;
  S_ = S;
  for (int k = 0; k < NZ; k++)
    for (int i = 0; i < NR; i++) {
      double m = 0;
      for (int j = 0; j < NP; j++)
        m += T3[(k * (size_t)NR + i) * NP + j];
      MU[k][i] = m / NP;
    }
  for (int i = 0; i < TQ; i++) {
    float R = RI * expf(LR * i / (TQ - 1)), x = 3 / R;
    tR[i] = R;
    tw[i] = powf(R / 3, -1.5f);
    te[i] = ss(RI, 3.35f, R);
    to[i] = 2.5f * ss(RO, RO - 4, R);
    tp[i] = powf(x, .75f) * powf(fmaxf(1 - sqrtf(x * .93f), .01f), .25f) / .488f;
  }
  float rd = M_PI / 180;
  inc *= rd;
  roll *= rd;
  float az = .6f;
  V cam = mul(v3(cosf(inc) * cosf(az), cosf(inc) * sinf(az), sinf(inc)), dist),
    f = norm(mul(cam, -1)), rt = norm(cross(f, v3(0, 0, 1))), up = cross(rt, f);
  V R2 = add(mul(rt, cosf(roll)), mul(up, sinf(roll))),
    U2 = add(mul(up, cosf(roll)), mul(rt, -sinf(roll)));
  float tf = tanf(fov * rd / 2);
  PX = 2 * tf / W;
  PSF = .7f;
  size_t N = (size_t)W * Ht;
  V *dir = calloc(N, sizeof(V));
  bg = calloc(N * 3, 4);
  rows = calloc(Ht, sizeof(Row));
#pragma omp parallel for schedule(dynamic, 2)
  for (int y = 0; y < Ht; y++) {
    Row *w = rows + y, d = {0};
    uint16_t *n0 = malloc(2 * W * 64), dn;
    w->n = n0;
    w->e = calloc(W, 64);
    w->sp = malloc(W);
    int ei = 0;
    for (int x = 0; x < W; x++) {
      float sk[3] = {0};
      int ne = 0;
      int S = S_;
      {
        float u = (2 * (x + .5f) / W - 1 + ox) * tf,
              v = (1 - 2 * (y + .5f) / Ht + oy) * tf * Ht / W;
        V h = cross(cam, norm(add(f, add(mul(R2, u), mul(U2, v)))));
        if (fabsf(sqrtf(dot(h, h)) - 2.60f) < .09f)
          S = 7;
      }
      w->sp[x] = S * S;
      for (int q = 0; q < S * S; q++) {
        float jx = (q % S + hf(x, y, q)) / S, jy = (q / S + hf(x, y, q + 50)) / S;
        int eq = ei++;
        float u = (2 * (x + jx) / W - 1 + ox) * tf, v = (1 - 2 * (y + jy) / Ht + oy) * tf * Ht / W,
              o[3];
        V od;
        w->n++;
        if (rec(cam, norm(add(f, add(mul(R2, u), mul(U2, v)))), hf(x, y, q + 99), w, &od)) {
          w->e[eq] = 1;
          ne++;
          sky(od, o);
          for (int k = 0; k < 3; k++)
            sk[k] += o[k];
        }
      }
      if (ne) {
        for (int k = 0; k < 3; k++)
          bg[((size_t)y * W + x) * 3 + k] = sk[k] / ne;
        float u = (2 * (x + .5f) / W - 1 + ox) * tf,
              v = (1 - 2 * (y + .5f) / Ht + oy) * tf * Ht / W;
        V od;
        d.c = 0;
        d.n = &dn + 1;
        if (rec(cam, norm(add(f, add(mul(R2, u), mul(U2, v)))), .5f, &d, &od))
          dir[(size_t)y * W + x] = od;
      }
    }
    w->n = n0;
    w->s = realloc(w->s, (w->c + 1) * sizeof(Smp));
    w->m = w->c;
    free(d.s);
  }
#pragma omp parallel for schedule(dynamic, 8)
  for (int y = 1; y < Ht - 1; y++)
    for (int x = 1; x < W - 1; x++) {
      size_t i = (size_t)y * W + x;
      V d = dir[i], l = dir[i - 1], r = dir[i + 1], t = dir[i - W], b = dir[i + W];
      if (!dot(d, d) || !dot(l, l) || !dot(r, r) || !dot(t, t) || !dot(b, b))
        continue;
      float o[3] = {0};
      stars(d, mul(add(r, mul(l, -1)), .5f), mul(add(b, mul(t, -1)), .5f), o);
      for (int k = 0; k < 3; k++)
        bg[i * 3 + k] += o[k];
    }
  double c = 0;
  for (int y = 0; y < Ht; y++)
    c += rows[y].c;
  return c;
}
// phase in [0,1): two copies of the gas, each sheared by Keplerian orbits, cross-faded so the loop
// closes.
void frame(float phase, float turns, float *out) {
  float aA = phase + .5f;
  aA -= floorf(aA);
  float aB = phase;
  float wA = sinf(M_PI * aA);
  wA *= wA;
  float wB = 1 - wA, nm = 1 / sqrtf(wA * wA + wB * wB);
  wA *= nm;
  wB *= nm;
  float oA = turns * (aA - .5f), oB = turns * (aB - .5f);
  int W = W_;
#pragma omp parallel for schedule(dynamic, 4)
  for (int y = 0; y < H_; y++) {
    Smp *q = rows[y].s;
    uint16_t *n = rows[y].n;
    uint8_t *es = rows[y].e;
    for (int x = 0; x < W; x++) {
      float c[3] = {0}, tb = 0;
      size_t i = (size_t)y * W + x;
      int S2 = rows[y].sp[x];
      for (int s = 0; s < S2; s++) {
        int m = *n++;
        float tr = 1;
        Smp *e = q + m;
        for (Smp *p = q; p < e; p++) {
          int t = p->a * (TQ - 1);
          float R = tR[t], w = tw[t], a = p->a * (NR - 1);
          int ia = a;
          if (ia > NR - 2)
            ia = NR - 2;
          a -= ia;
          float zz = p->z * 1e-4f, cz = (zz + 3) * ((NZ - 1) / 6.f);
          int k = cz;
          cz -= k;
          const float *T = T3 + (k * (size_t)NR + ia) * NP;
          float d, mu = MU[k][ia] * (1 - cz) + MU[k + 1][ia] * cz;
          d = mu;
          if (wA > .002f)
            d += wA * (tx(T, p->ph - oA * w, cz, a) - mu);
          if (wB > .002f)
            d += wB * (tx(T, p->ph - oB * w + .37f, cz, a) - mu);
          if (d < .004f)
            d = .004f;
          float ed = 1 - ss(5.f, RO - .2f, R - to[t] * (d - .5f));
          ed = te[t] * ed * sqrtf(ed);
          float rho = expf(-.5f * zz * zz) * d * ed;
          if (rho < 1e-4f)
            continue;
          float u = tp[t] * (.93f + .14f * fminf(d, 1.4f)) * p->g, u2 = u * u,
                Sx = u2 * u2 * (.10f + 1.25f * d * sqrtf(d)) * 1.6f * (.12f + .88f * sqrtf(ed));
          float al = 1 - expf(-KAP * rho * p->ds * (1 / 60000.f)), *bc = bb(u * TP);
          float f = tr * al * Sx;
          c[0] += f * bc[0];
          c[1] += f * bc[1];
          c[2] += f * bc[2];
          tr *= 1 - al;
          if (tr < .004f)
            break;
        }
        q = e;
        if (*es++)
          tb += tr;
      }
      for (int k = 0; k < 3; k++)
        out[i * 3 + k] = (c[k] + tb * bg[i * 3 + k]) / S2;
    }
  }
}
// ---------- film-style brightness curve and conversion to 8-bit colour ----------
void tone(const float *im, const float *bl, float ex, uint32_t seed, uint8_t *o) {
  static uint8_t dummy;
  static float lut[4097];
  if (!lut[4096])
    for (int i = 0; i <= 4096; i++) {
      float v = i / 4096.f;
      lut[i] = v < .0031308f ? 12.92f * v : 1.055f * powf(v, 1 / 2.4f) - .055f;
    }
#pragma omp parallel for
  for (int y = 0; y < H_; y++) {
    uint32_t r = seed * 2654435761u ^ (y * 2246822519u + 1);
    for (int x = 0; x < W_; x++) {
      size_t i = ((size_t)y * W_ + x) * 3;
      float a[3], v[3];
      for (int k = 0; k < 3; k++)
        a[k] = im[i + k] * ex * .86f + bl[i + k] * ex;
      v[0] = .59719f * a[0] + .35458f * a[1] + .04823f * a[2];
      v[1] = .076f * a[0] + .90834f * a[1] + .01566f * a[2];
      v[2] = .0284f * a[0] + .13383f * a[1] + .83777f * a[2];
      for (int k = 0; k < 3; k++)
        v[k] = (v[k] * (v[k] + .0245786f) - .000090537f) /
               (v[k] * (.983729f * v[k] + .432951f) + .238081f);
      a[0] = 1.60475f * v[0] - .53108f * v[1] - .07367f * v[2];
      a[1] = -.10208f * v[0] + 1.10813f * v[1] - .00605f * v[2];
      a[2] = -.00327f * v[0] - .07276f * v[1] + 1.07602f * v[2];
      r ^= r << 13;
      r ^= r >> 17;
      r ^= r << 5;
      float g = ((r & 0xffff) + (r >> 16)) * (1.f / 65536) - 1;
      for (int k = 0; k < 3; k++) {
        float t = cl(a[k], 0, 1) * 4096;
        int j = t;
        if (j > 4095)
          j = 4095;
        t -= j;
        float z = (lut[j] * (1 - t) + lut[j + 1] * t) * 255 + .5f + g * 1.3f;
        o[i + k] = z < 0 ? 0 : z > 255 ? 255 : z;
      }
    }
  }
}
