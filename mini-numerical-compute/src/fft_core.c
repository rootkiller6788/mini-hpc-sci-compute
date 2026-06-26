#include "fft_core.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

int bit_reverse(int i, int log2n) {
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

/* =========================================================================
 *  L5: Goertzel Algorithm — single-bin DFT
 *
 *  Computes a single frequency component of the DFT in O(n) time,
 *  useful for DTMF tone detection (phone keypad).
 *
 *  Recurrence (second-order IIR filter):
 *    y_k[n] = 2*cos(2*pi*k/N) * y_k[n-1] - y_k[n-2] + x[n]
 *    X[k]  = y_k[N] - exp(-2*pi*i*k/N) * y_k[N-1]
 *
 *  |X[k]|^2 = y_k[N]^2 + y_k[N-1]^2 - 2*cos(2*pi*k/N)*y_k[N]*y_k[N-1]
 *
 *  Reference: Goertzel, G. (1958). American Mathematical Monthly.
 * ========================================================================= */

double goertzel_magnitude_squared(const double* x, int n, int k) {
    double omega = 2.0 * M_PI * k / n;
    double coeff = 2.0 * cos(omega);
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;

    for (int i = 0; i < n; i++) {
        s0 = x[i] + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    /* |X[k]|^2 */
    return s1*s1 + s2*s2 - coeff * s1 * s2;
}

/**
 * DTMF tone detection: given 8 frequencies (697,770,852,941,1209,1336,1477,1633 Hz),
 * determine which row (0-3) and column (0-3) are pressed.
 * fs = sample rate, n = sample count. Returns 16*row + col, or -1.
 */
static const double dtmf_rows[] = {697, 770, 852, 941};
static const double dtmf_cols[] = {1209, 1336, 1477, 1633};
static const char dtmf_keys[4][4] = {
    {'1','2','3','A'},{'4','5','6','B'},{'7','8','9','C'},{'*','0','#','D'}
};

int goertzel_dtmf_decode(const double* x, int n, double fs) {
    double row_mag[4], col_mag[4];
    double max_row = 0, max_col = 0;
    int br = 0, bc = 0;

    for (int i = 0; i < 4; i++) {
        int k_r = (int)(dtmf_rows[i] * n / fs + 0.5);
        int k_c = (int)(dtmf_cols[i] * n / fs + 0.5);
        row_mag[i] = goertzel_magnitude_squared(x, n, k_r);
        col_mag[i] = goertzel_magnitude_squared(x, n, k_c);
        if (row_mag[i] > max_row) { max_row = row_mag[i]; br = i; }
        if (col_mag[i] > max_col) { max_col = col_mag[i]; bc = i; }
    }

    /* Threshold check: secondary peaks must be much smaller */
    double row_second = 0, col_second = 0;
    for (int i = 0; i < 4; i++) {
        if (i != br && row_mag[i] > row_second) row_second = row_mag[i];
        if (i != bc && col_mag[i] > col_second) col_second = col_mag[i];
    }
    if (row_second > 0.4 * max_row || col_second > 0.4 * max_col) return -1;

    return dtmf_keys[br][bc];
}

/* =========================================================================
 *  L8: Discrete Cosine Transform (DCT-II)
 *
 *  X_k = sum_{n=0}^{N-1} x_n * cos[pi/N * (n+1/2) * k],  k=0..N-1
 *
 *  Properties:
 *   - Real input -> real output (unlike DFT)
 *   - Energy compaction near DC (k=0) — basis of JPEG/MPEG
 *   - Equivalent to DFT of 4N-point even extension
 *
 *  Implementation via FFT of size 2N (Narasimha & Peterson, 1978):
 *    y[n] = x[2n], y[N-1-n] = x[2n+1], then compute DFT of y,
 *    X[k] = 2*Re[ W_{4N}^k * Y[k] ]
 *
 *  L7 Application: JPEG blocks, MFCC in speech recognition.
 * ========================================================================= */

void dct_ii(double* x, int n) {
    /* Use FFT-based DCT: reorder, FFT, post-process */
    int N2 = n;
    complex_t* y = (complex_t*)malloc(N2 * sizeof(complex_t));

    for (int i = 0; i < N2/2; i++) {
        y[i].re = x[2*i];
        y[N2-1-i].re = x[2*i+1];
        y[i].im = y[N2-1-i].im = 0.0;
    }
    if (N2 % 2) { y[N2/2].re = x[N2-1]; y[N2/2].im = 0.0; }

    fft_c2c(y, N2, 0);

    for (int k = 0; k < N2; k++) {
        double theta = -M_PI * k / (2.0 * N2);
        double wr = cos(theta), wi = sin(theta);
        x[k] = 2.0 * (wr * y[k].re - wi * y[k].im);
    }
    free(y);
}

/**
 * DCT-III (inverse DCT-II, up to scale factor).
 * Converts frequency domain back to time domain.
 */
void dct_iii(double* x, int n) {
    int N2 = n;
    complex_t* y = (complex_t*)malloc(N2 * sizeof(complex_t));

    for (int k = 0; k < N2; k++) {
        double theta = M_PI * k / (2.0 * N2);
        double wr = cos(theta), wi = sin(theta);
        double scaled = x[k] / 2.0;
        y[k].re = wr * scaled;
        y[k].im = wi * scaled;
    }
    y[0].re = x[0] / 2.0; y[0].im = 0.0;

    fft_c2c(y, N2, 1);

    for (int i = 0; i < N2/2; i++) {
        x[2*i]   = y[i].re * N2;
        if (2*i+1 < N2)
            x[2*i+1] = y[N2-1-i].re * N2;
    }
    if (N2 % 2) x[N2-1] = y[N2/2].re * N2;

    free(y);
}

/* =========================================================================
 *  L8: Real-to-complex FFT (packed format)
 *
 *  For real input x[0..n-1], X[k] = conj(X[n-k]).
 *  Packed output: [Re(X[0]), Re(X[1]), Im(X[1]), ..., Re(X[n/2])].
 *  Memory reduced by ~50% vs complex FFT.
 *
 *  Algorithm: pack real array as half-length complex, FFT, unpack.
 * ========================================================================= */

void fft_real_packed(const double* x, int n, double* packed_out) {
    int nh = n / 2;
    complex_t* z = (complex_t*)malloc(nh * sizeof(complex_t));

    for (int i = 0; i < nh; i++) {
        z[i].re = x[2*i];
        z[i].im = x[2*i+1];
    }

    fft_c2c(z, nh, 0);

    packed_out[0] = z[0].re + z[0].im;     /* Re(X[0]) */
    packed_out[1] = z[0].re - z[0].im;     /* Re(X[nh]) */
    for (int k = 1; k < nh; k++) {
        double theta = -M_PI * k / n;
        double wr = cos(theta), wi = sin(theta);

        double z1r = z[k].re, z1i = z[k].im;
        double z2r = z[nh-k].re, z2i = z[nh-k].im;

        double tw_r = (z1r + z2r) * 0.5;
        double tw_i = (z1i - z2i) * 0.5;
        double ta_r = (z1r - z2r) * 0.5;
        double ta_i = (z1i + z2i) * 0.5;

        packed_out[2*k]   = tw_r + wr * ta_r - wi * ta_i;
        packed_out[2*k+1] = tw_i + wr * ta_i + wi * ta_r;
    }
    free(z);
}

/* =========================================================================
 *  L7: Audio spectrogram via FFT (Short-Time Fourier Transform)
 *
 *  Divide signal into overlapping frames, window each, compute FFT.
 *  Output: spectrogram[frame][freq] = |STFT|^2 (power spectral density).
 *
 *  Application: speech/music analysis, MFCC, source separation.
 * ========================================================================= */

double** fft_spectrogram(const double* signal, int sig_len,
                          int frame_size, int hop_size, int* n_frames) {
    *n_frames = (sig_len - frame_size) / hop_size + 1;
    if (*n_frames <= 0) return NULL;

    double** spec = (double**)malloc(*n_frames * sizeof(double*));
    complex_t* frame = (complex_t*)malloc(frame_size * sizeof(complex_t));

    for (int f = 0; f < *n_frames; f++) {
        spec[f] = (double*)malloc((frame_size/2 + 1) * sizeof(double));
        /* Hann window and copy */
        for (int i = 0; i < frame_size; i++) {
            double w = 0.5 * (1.0 - cos(2.0 * M_PI * i / (frame_size - 1)));
            frame[i].re = signal[f * hop_size + i] * w;
            frame[i].im = 0.0;
        }
        fft_c2c(frame, frame_size, 0);
        for (int k = 0; k <= frame_size/2; k++)
            spec[f][k] = frame[k].re * frame[k].re + frame[k].im * frame[k].im;
    }
    free(frame);
    return spec;
}

void fft_spectrogram_free(double** spec, int n_frames) {
    for (int i = 0; i < n_frames; i++) free(spec[i]);
    free(spec);
}
