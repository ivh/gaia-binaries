// Fixed-width Gaia AF windows. Keep the arithmetic order of joint_fit.py,
// including NumPy's contiguous sum of 18 doubles. Compile without contraction.
#include <math.h>
#include <stddef.h>

enum { N = 18 };

static inline double accumulate(double a, double b, double c) {
#ifdef EINSUM_FMA
    return fma(a, b, c);
#else
    return a * b + c;
#endif
}

static inline double sum18(const double *v) {
    double a = (v[0]+v[8]) + (v[1]+v[9]);
    double b = (v[2]+v[10]) + (v[3]+v[11]);
    double c = (v[4]+v[12]) + (v[5]+v[13]);
    double d = (v[6]+v[14]) + (v[7]+v[15]);
    return (((a+b) + (c+d)) + v[16]) + v[17];
}

typedef struct {
    const double *x, *p, *wt, *tab, *deriv;
    double sep, f, origin, scale, last;
} Window;

static inline double index_of(const Window *w, double x) {
    double u = (x - w->origin) * w->scale;
    return !(u > 0) ? 0 : (u > w->last ? w->last : u);
}

static inline double interp(const double *t, double u) {
    int k = (int)u;
    return t[k] + (t[k+1] - t[k]) * (u - k);
}

static inline double model(const Window *w, double x0, double *m, double *dm) {
    double num[N], den[N];
    for (int j = 0; j < N; ++j) {
        double x = w->x[j] - x0;
        double a = index_of(w, x), b = index_of(w, x - w->sep);
        m[j] = (interp(w->tab, a) + w->f * interp(w->tab, b)) / (1 + w->f);
        if (dm)
            dm[j] = (interp(w->deriv, a) + w->f * interp(w->deriv, b)) / (1 + w->f);
        num[j] = m[j] * w->p[j] * w->wt[j];
        den[j] = m[j] * m[j] * w->wt[j];
    }
    return sum18(num) / sum18(den);
}

static double grid(const Window *w, double pk, const double *fraction, int count) {
    if (isnan(w->sep)) return NAN;
    double lo = fmin(pk, pk - w->sep) - 40, hi = fmax(pk, pk - w->sep) + 40;
    double best = 0, pos = 0;
    for (int k = 0; k < count; ++k) {
        double x0 = lo + (hi - lo) * fraction[k];
        double m[N], chi[N];
        double flux = model(w, x0, m, NULL);
        for (int j = 0; j < N; ++j) {
            double r = flux * m[j] - w->p[j];
            chi[j] = r * r * w->wt[j];
        }
        double cost = sum18(chi);
        if (isnan(cost)) return x0;  // np.argmin picks the first NaN
        if (!k || cost < best) {
            best = cost;
            pos = x0;
        }
    }
    return pos;
}

static double step(const Window *w, double x0) {
    double m[N], dm[N], num[N], den[N];
    double flux = model(w, x0, m, dm);
    for (int j = 0; j < N; ++j) {
        double J = flux * dm[j];
        num[j] = J * (flux * m[j] - w->p[j]) * w->wt[j];
        den[j] = J * J * w->wt[j];
    }
    double dx = sum18(num) / sum18(den);
    return dx < -20 ? -20 : (dx > 20 ? 20 : dx);
}

void profile(int nw, int ng, double origin, double scale, const double *x, const double *p,
             const double *wt, const double *tab, const double *deriv, const double *pk,
             const double *sep, double f, const double *fraction, int count, const unsigned char *search,
             int iterations, int converge, double *x0, double *flux, double *res) {
    // Cold profiles take a fixed number of steps. For warm starts, the
    // convergence test is global: even settled windows must keep stepping.
    for (int it = 0; it <= iterations; ++it) {
        int done = 1;
        for (int i = 0; i < nw; ++i) {
            size_t k = (size_t)i * N, t = (size_t)i * ng;
            Window w = {x+k, p+k, wt+k, tab+t, deriv+t, sep[i], f, origin, scale, ng - 1.000001};
            if (it == 0 && search[i]) x0[i] = grid(&w, pk[i], fraction, count);
            if (converge && it < iterations) {
                double dx = step(&w, x0[i]);
                x0[i] += dx;
                if (!(fabs(dx) < 1e-3)) done = 0;
            } else {
                if (!converge)
                    for (int s = 0; s < iterations; ++s) x0[i] += step(&w, x0[i]);
                double m[N];
                flux[i] = model(&w, x0[i], m, NULL);
                for (int j = 0; j < N; ++j) res[k+j] = flux[i] * m[j] - p[k+j];
            }
        }
        if (!converge || it == iterations) break;
        if (done) iterations = it + 1;
    }
}

// Accumulate G'G and G'J in sample order. Leave the regularised 2x2 solves to
// the same LAPACK as the reference code, including its singular-matrix handling.
void normal(int nw, int ng, double origin, double scale, const double *tab, const double *deriv,
            const double *u, const double *sep, double f, double df, double norm2,
            const double *flux, const double *sw, int npar, const double *geom,
            double *G, double *J, double *gg, double *gj) {
    for (int i = 0; i < nw; ++i) {
        size_t t = (size_t)i * ng;
        Window w = {.origin=origin, .scale=scale, .last=ng - 1.000001};
        for (int j = 0; j < N; ++j) {
            size_t k = (size_t)i * N + j;
            double a = index_of(&w, u[k]), b = index_of(&w, u[k] - sep[i]);
            double l0 = interp(tab+t, a), l1 = interp(tab+t, b);
            double d0 = interp(deriv+t, a), d1 = interp(deriv+t, b);
            double wf = sw[k] * flux[i];
            double A = sw[k] * ((l0 + f*l1) / (1+f));
            double B = wf * (d0 + f*d1) / (1+f);
            G[2*k] = A;
            G[2*k+1] = B;
            gg[0] = accumulate(A, A, gg[0]);
            gg[1] = accumulate(A, B, gg[1]);
            gg[3] = accumulate(B, B, gg[3]);
            double dw = wf * (-f*d1 / (1+f));
            double ds = wf * (df * (l1-l0) / norm2);
            for (int p = 0; p < npar; ++p) {
                double v = p == 4 ? ds : dw * geom[p];
                J[k*npar+p] = v;
                gj[p] = accumulate(A, v, gj[p]);
                gj[npar+p] = accumulate(B, v, gj[npar+p]);
            }
        }
        gg[2] = gg[1];
        gg[0] += 1e-12;
        gg[3] += 1e-12;
        gg += 4;
        gj += 2*npar;
        geom += npar;
    }
}

void project(int nw, int npar, const double *G, const double *coeff, double *J) {
    for (int i = 0; i < nw; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int p = 0; p < npar; ++p)
                J[p] -= accumulate(G[1], coeff[npar+p], G[0] * coeff[p]);
            J += npar;
            G += 2;
        }
        coeff += 2*npar;
    }
}
