#ifndef FFT_CORE_H
#define FFT_CORE_H

typedef struct { double re, im; } complex_t;

int  bit_reverse(int i, int log2n);
void bit_reverse_order(complex_t* data, int n);

void fft_c2c(complex_t* data, int n, int inverse);

complex_t* fft_1d(complex_t* x, int n, int inverse);
void       fft_1d_inplace(complex_t* data, int n, int inverse);

void fft_real(complex_t* data, int n, int inverse);

void fft_2d(complex_t** data, int nx, int ny, int inverse);

complex_t* fft_convolve(complex_t* sig, complex_t* kern, int n);

double* fft_derivative(double* f, int n, double L, int order);
double* fft_power_spectrum(complex_t* data, int n);

double* fft_spectral_derivative_1d(double* f, int n, double L);
double* fft_spectral_derivative_2d(double* f, int n, double Lx, double Ly,
                                   const char* axis);

int next_pow2(int n);

/* L5: Goertzel algorithm — single-bin DFT magnitude (DTMF detection) */
double goertzel_magnitude_squared(const double* x, int n, int k);
int    goertzel_dtmf_decode(const double* x, int n, double fs);

/* L8: DCT-II (forward) and DCT-III (inverse) */
void dct_ii(double* x, int n);
void dct_iii(double* x, int n);

/* L8: Real-to-complex packed FFT (memory-efficient) */
void fft_real_packed(const double* x, int n, double* packed_out);

/* L7: Spectrogram (STFT magnitude squared) */
double** fft_spectrogram(const double* signal, int sig_len,
                          int frame_size, int hop_size, int* n_frames);
void fft_spectrogram_free(double** spec, int n_frames);

#endif
