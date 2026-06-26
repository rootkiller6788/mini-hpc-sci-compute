#include <stdlib.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#include <stdio.h>
#include <math.h>
#include "fft_core.h"

int main(void) {
    printf("=== FFT Core Examples ===\n\n");

    printf("1. Complex FFT: sum of sines\n   Signal: sin(2pi*3*t) + 0.5*sin(2pi*10*t)\n");
    int N = 64;
    complex_t* x = (complex_t*)malloc(N * sizeof(complex_t));
    for (int i = 0; i < N; i++) {
        double t = (double)i / N;
        x[i].re = sin(2 * M_PI * 3 * t) + 0.5 * sin(2 * M_PI * 10 * t);
        x[i].im = 0;
    }
    fft_c2c(x, N, 0);
    printf("   Frequency peaks:\n");
    for (int i = 0; i <= N/2; i++) {
        double mag = sqrt(x[i].re*x[i].re + x[i].im*x[i].im);
        if (mag > 0.5) printf("      f=%d  magnitude=%f\n", i, mag);
    }
    printf("\n");

    free(x);

    printf("2. IFFT recovers original signal\n   Error after FFT->IFFT:\n");
    N = 32;
    x = (complex_t*)malloc(N * sizeof(complex_t));
    complex_t* orig = (complex_t*)malloc(N * sizeof(complex_t));
    for (int i = 0; i < N; i++) {
        double t = (double)i / N;
        orig[i].re = sin(2 * M_PI * 5 * t) + cos(2 * M_PI * 7 * t);
        orig[i].im = 0;
        x[i] = orig[i];
    }
    fft_c2c(x, N, 0);
    fft_c2c(x, N, 1);
    double err = 0;
    for (int i = 0; i < N; i++) err += fabs(x[i].re - orig[i].re);
    printf("   Total error = %e\n\n", err);
    free(x); free(orig);

    printf("3. Convolution via FFT: step * step -> ramp\n");
    N = 16;
    complex_t* sig = (complex_t*)malloc(N * sizeof(complex_t));
    complex_t* kern = (complex_t*)malloc(N * sizeof(complex_t));
    for (int i = 0; i < N; i++) {
        sig[i].re = (i < N/2) ? 1.0 : 0.0;
        sig[i].im = 0;
        kern[i].re = (i < N/2) ? 1.0 : 0.0;
        kern[i].im = 0;
    }
    complex_t* conv = fft_convolve(sig, kern, N);
    printf("   Convolution result (first 8):\n   [");
    for (int i = 0; i < 8; i++) printf(" %.2f", conv[i].re);
    printf(" ]\n\n");
    free(sig); free(kern); free(conv);

    printf("4. Spectral derivative: sin(x) -> cos(x)\n");
    int n = 64;
    double L = 2 * M_PI;
    double dx = L / n;
    double* f = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) f[i] = sin(i * dx);
    double* df = fft_spectral_derivative_1d(f, n, L);
    printf("   Max error = %f\n",
           fabs(df[n/4] - cos((n/4)*dx)));
    free(f); free(df);

    printf("\n5. Power spectrum: white noise\n");
    n = 128;
    x = (complex_t*)malloc(n * sizeof(complex_t));
    for (int i = 0; i < n; i++) { x[i].re = (double)(rand())/RAND_MAX - 0.5; x[i].im = 0; }
    fft_c2c(x, n, 0);
    double* ps = fft_power_spectrum(x, n);
    printf("   PS[1..5]:");
    for (int i = 1; i <= 5; i++) printf(" %.4f", ps[i]);
    printf("\n");
    free(x); free(ps);

    return 0;
}
