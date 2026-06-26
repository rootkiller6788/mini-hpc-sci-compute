#ifndef SIMD_VECTOR_H
#define SIMD_VECTOR_H

#include <stddef.h>

void sv_demo_simd_basic(int n);
void sv_demo_simd_reduction(int n);
void sv_demo_simd_aligned(int n);
void sv_demo_simd_safelen(int n);
void sv_demo_gather_scatter(int n);
void sv_demo_divergence(int n);
void sv_demo_auto_vectorize(int n);

#pragma omp declare simd simdlen(4) notinbranch
void sv_simd_func(float *a, float *b, float *c, int i);

#endif /* SIMD_VECTOR_H */
