/* Use three chords per cell. Compile without fast math or contraction. */
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
API void trace(int n, const int *nb, const double *f, int first, int last,
               int parts, double *length) {
  for (int start = first; start < last; start++)
    for (int j = 0; j < 2; j++) {
      int cur = start, sign = j ? -1 : 1, goal = j ? -2 : -1;
      double pos[3] = {.5, .5, .5}, dist = 0;
      length[2 * start + j] = NAN;
      for (int step = 0; step < 1000; step++) {
        double v[3], b[3], time = INFINITY;
        int axis = -1, inc = 0;
        for (int d = 0; d < 3; d++) {
          double lo = sign * f[3 * cur + d], hi = sign * f[3 * (n + cur) + d];
          b[d] = hi - lo;
          v[d] = (1 - pos[d]) * lo + pos[d] * hi;
          int up = v[d] > 0;
          double vf = up ? hi : lo;
          if (v[d] * vf <= 0)
            continue;
          double dt = fabs(b[d]) < 1.e-8 * fabs(v[d]) ? (up - pos[d]) / v[d]
                                                      : log(vf / v[d]) / b[d];
          if (dt < time) {
            time = dt;
            axis = d;
            inc = up;
          }
        }
        if (axis < 0 || time < -1.e-10 || !isfinite(time))
          break;
        if (time < 0)
          time = 0;
        double prev[3] = {pos[0], pos[1], pos[2]};
        for (int r = 1; r <= parts; r++) {
          double s = (double)r / parts, sum = 0;
          for (int d = 0; d < 3; d++) {
            double z = b[d] * time * s;
            double p =
                (r == parts && d == axis)
                    ? inc
                    : pos[d] + v[d] * (s * time) * (z == 0 ? 1 : expm1(z) / z);
            if (p < 0)
              p = 0;
            if (p > 1)
              p = 1;
            sum += (p - prev[d]) * (p - prev[d]);
            prev[d] = p;
          }
          dist += sqrt(sum);
        }
        int dest = nb[6 * cur + 2 * axis + inc];
        if (dest == goal) {
          length[2 * start + j] = dist;
          break;
        }
        if (dest < 0)
          break;
        cur = dest;
        for (int d = 0; d < 3; d++)
          pos[d] = prev[d];
        pos[axis] = 1 - inc;
      }
    }
}
/* Sparse subgrid map. Each nonzero belongs to a (functional cell,native WM
   index) pair. Local counts retain every WM sample, including WM outside the
   two-ended domain. Counts of other tissue labels are accumulated over the same
   subgrid. */
API int project(int n, const int *xyz, const double *w, const int *sh, double h,
                const int16_t *lab, const uint8_t *tissue, const double *depth,
                const double *arclen, int cap, int *ptr, int *native,
                uint16_t *multiplicity, uint16_t *counts, double *stats) {
  int total = 0;
  int keys[1024], loc[1024];
  for (int j = 0; j < 1024; j++)
    keys[j] = -1;
  ptr[0] = 0;
  for (int i = 0; i < n; i++) {
    int x = xyz[3 * i], y = xyz[3 * i + 1], z = xyz[3 * i + 2];
    if (x < 1 || x >= 90 || y < 1 || y >= 108 || z < 1 || z >= 90)
      return -1;
    uint16_t *c = counts + 14 * i;
    double sum = 0, sum2 = 0, sl = 0;
    for (int a = 0; a < 8; a++) {
      double dx = (a - 3.5) / 8;
      int u = x - (a < 4);
      double ax = dx + (a < 4);
      for (int b = 0; b < 8; b++) {
        double dy = (b - 3.5) / 8;
        int v = y - (b < 4);
        double ay = dy + (b < 4);
        double shift[3][3];
        for (int k = 0; k < 3; k++) {
          const double *p = w + 3 * ((u * 109 + v) * 91 + z - 1 + k);
          for (int d = 0; d < 3; d++)
            shift[k][d] = (1 - ax) * ((1 - ay) * p[d] + ay * p[273 + d]) +
                          ax * ((1 - ay) * p[29757 + d] + ay * p[30030 + d]);
        }
        for (int k = 0; k < 8; k++) {
          double dz = (k - 3.5) / 8;
          int l = k >= 4;
          double az = dz + (k < 4);
          double q[3] = {2 * (x + dx), 2 * (y + dy), 2 * (z + dz)};
          int index = 0;
          for (int d = 0; d < 3; d++) {
            double disp = (1 - az) * shift[l][d] + az * shift[l + 1][d];
            int t = (int)floor((q[d] + disp) / h + .5);
            if (t < 0 || t >= sh[d])
              return -2;
            index = index * sh[d] + t;
          }
          int label = lab[index], kind = tissue[label];
          if (!kind)
            continue;
          c[kind - 1]++;
          if (kind != 1)
            continue;
          if (label == 77)
            c[5]++;
          unsigned slot = ((uint32_t)index * 2654435761u) >> 22;
          while (keys[slot] != -1 && keys[slot] != index)
            slot = (slot + 1) & 1023;
          if (keys[slot] == -1) {
            if (total == cap)
              return -3;
            keys[slot] = index;
            loc[slot] = total;
            native[total] = index;
            multiplicity[total++] = 1;
          } else
            multiplicity[loc[slot]]++;
          double p = depth[index];
          if (!isfinite(p))
            continue;
          c[6]++;
          if (label == 77)
            c[7]++;
          int b6 = (int)(p * 6);

          c[8 + (b6 < 6 ? b6 : 5)]++;
          sum += p;
          sum2 += p * p;
          sl += arclen[index];
        }
      }
    }
    ptr[i + 1] = total;
    if (c[6]) {
      stats[3 * i] = sum / c[6];
      stats[3 * i + 1] =
          sqrt(fmax(0, sum2 / c[6] - stats[3 * i] * stats[3 * i]));
      stats[3 * i + 2] = sl / c[6];
    } else
      stats[3 * i] = stats[3 * i + 1] = stats[3 * i + 2] = NAN;
    memset(keys, 255, sizeof(keys));
  }
  return total;
}
