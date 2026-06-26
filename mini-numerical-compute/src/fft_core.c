#include "fft_core.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int bit_reverse(int i, int log2n) {
    int n = 1 << log2n;
    int rev = 0;
    for (int j = 0; j < log2n; j++) {
        rev = (rev << 1) | (i & 1);
        i >>= 1;
    }
    return rev;
}

void bit_reverse_order(complex_t* data, int n) {
    int log2n = (int)(log2((double)n) + 0.5);
    for (int i = 0; i < n; i++) {
        int j = bit_reverse(i, log2n);
        if (i < j) {
            complex_t tmp = data[i];
            data[i] = data[j];
            data[j] = tmp;
        }
    }
}

void fft_c2c(complex_t* data, int n, int inverse) {
    int log2n = (int)(log2((double)n) + 0.5);
    bit_reverse_order(data, n);
    for (int s = 1; s <= log2n; s++) {
        int m = 1 << s;
        double theta = (inverse ? 2.0 : -2.0) * M_PI / m;
        complex_t wm = {cos(theta), sin(theta)};
        for (int k = 0; k < n; k += m) {
            complex_t w = {1, 0};
            for (int j = 0; j < m/2; j++) {
                complex_t t, u;
                t.re = w.re*data[k+j+m/2].re - w.im*data[k+j+m/2].im;
                t.im = w.re*data[k+j+m/2].im + w.im*data[k+j+m/2].re;
                u = data[k+j];
                data[k+j].re     = u.re + t.re;
                data[k+j].im     = u.im + t.im;
                data[k+j+m/2].re = u.re - t.re;
                data[k+j+m/2].im = u.im - t.im;
                double w_re = w.re*wm.re - w.im*wm.im;
                double w_im = w.re*wm.im + w.im*wm.re;
                w.re = w_re; w.im = w_im;
            }
        }
    }
    if (inverse) {
        double inv_n = 1.0 / n;
        for (int i = 0; i < n; i++) { data[i].re *= inv_n; data[i].im *= inv_n; }
    }
}

complex_t* fft_1d(complex_t* x, int n, int inverse) {
    complex_t* out = (complex_t*)malloc(n * sizeof(complex_t));
    memcpy(out, x, n * sizeof(complex_t));
    fft_c2c(out, n, inverse);
    return out;
}

void fft_1d_inplace(complex_t* data, int n, int inverse) {
    fft_c2c(data, n, inverse);
}

void fft_real(complex_t* data, int n, int inverse) {
    if (inverse) {
        for (int i = n/2; i < n; i++) {
            data[i].re =  data[n-i].re;
            data[i].im = -data[n-i].im;
        }
        fft_c2c(data, n, inverse);
    } else {
        fft_c2c(data, n, inverse);
    }
}

void fft_2d(complex_t** data, int nx, int ny, int inverse) {
    for (int i = 0; i < nx; i++) {
        fft_c2c(data[i], ny, inverse);
    }
    for (int j = 0; j < ny; j++) {
        complex_t* col = (complex_t*)malloc(nx * sizeof(complex_t));
        for (int i = 0; i < nx; i++) col[i] = data[i][j];
        fft_c2c(col, nx, inverse);
        for (int i = 0; i < nx; i++) data[i][j] = col[i];
        free(col);
    }
}

complex_t* fft_convolve(complex_t* sig, complex_t* kern, int n) {
    complex_t* sig_fft = fft_1d(sig, n, 0);
    complex_t* kern_fft = fft_1d(kern, n, 0);
    complex_t* prod = (complex_t*)malloc(n * sizeof(complex_t));
    for (int i = 0; i < n; i++) {
        prod[i].re = sig_fft[i].re*kern_fft[i].re - sig_fft[i].im*kern_fft[i].im;
        prod[i].im = sig_fft[i].re*kern_fft[i].im + sig_fft[i].im*kern_fft[i].re;
    }
    complex_t* result = fft_1d(prod, n, 1);
    free(sig_fft); free(kern_fft); free(prod);
    return result;
}

double* fft_derivative(double* f, int n, double L, int order) {
    complex_t* fk = (complex_t*)malloc(n * sizeof(complex_t));
    for (int i = 0; i < n/2; i++) {
        fk[i].re = f[2*i];
        fk[i].im = f[2*i+1];
    }
    fft_c2c(fk, n/2, 0);
    for (int i = 0; i < n/2; i++) {
        double sign = 1.0;
        if (i >= n/4) sign = -1.0;
        double k = (i <= n/4) ? 2.0*M_PI*i/L : 2.0*M_PI*(i - n/2)/L;
        double factor = pow(k, order);
        if (i == 0) factor = 0;
        double tmp = fk[i].re;
        if (order % 2 == 1) { fk[i].re = -sign*fk[i].im*factor; fk[i].im = sign*tmp*factor; }
        else { fk[i].re = sign*tmp*factor; fk[i].im = sign*fk[i].im*factor; }
    }
    fft_c2c(fk, n/2, 1);
    double* df = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n/2; i++) { df[2*i] = fk[i].re; df[2*i+1] = fk[i].im; }
    free(fk);
    return df;
}

double* fft_power_spectrum(complex_t* data, int n) {
    double* ps = (double*)malloc((n/2+1) * sizeof(double));
    for (int i = 0; i <= n/2; i++) {
        ps[i] = data[i].re*data[i].re + data[i].im*data[i].im;
    }
    ps[0] *= 0.5;
    if (n%2 == 0) ps[n/2] *= 0.5;
    return ps;
}

double* fft_spectral_derivative_1d(double* f, int n, double L) {
    complex_t* fk = (complex_t*)malloc(n * sizeof(complex_t));
    for (int i = 0; i < n; i++) { fk[i].re = f[i]; fk[i].im = 0; }
    fft_c2c(fk, n, 0);
    for (int i = 0; i < n; i++) {
        double k;
        if (i <= n/2) k = 2.0*M_PI*i/L;
        else          k = 2.0*M_PI*(i-n)/L;
        double tmp = fk[i].re;
        fk[i].re = -k * fk[i].im;
        fk[i].im =  k * tmp;
    }
    fft_c2c(fk, n, 1);
    double* df = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) df[i] = fk[i].re;
    free(fk);
    return df;
}

double* fft_spectral_derivative_2d(double* f, int n, double Lx, double Ly,
                                   const char* axis) {
    int is_x = (axis && axis[0] == 'x');
    complex_t** fk = (complex_t**)malloc(n * sizeof(complex_t*));
    for (int i = 0; i < n; i++) {
        fk[i] = (complex_t*)malloc(n * sizeof(complex_t));
        for (int j = 0; j < n; j++) {
            fk[i][j].re = f[i*n+j];
            fk[i][j].im = 0;
        }
    }
    fft_2d(fk, n, n, 0);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double kx = (i <= n/2) ? 2.0*M_PI*i/Lx : 2.0*M_PI*(i-n)/Lx;
            double ky = (j <= n/2) ? 2.0*M_PI*j/Ly : 2.0*M_PI*(j-n)/Ly;
            double k = is_x ? kx : ky;
            double tmp = fk[i][j].re;
            fk[i][j].re = -k * fk[i][j].im;
            fk[i][j].im =  k * tmp;
        }
    }
    fft_2d(fk, n, n, 1);
    double* df = (double*)malloc(n*n * sizeof(double));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) df[i*n+j] = fk[i][j].re;
        free(fk[i]);
    }
    free(fk);
    return df;
}

int next_pow2(int n) {
    int p = 1;
    while (p < n) p <<= 1;
    return p;
}
