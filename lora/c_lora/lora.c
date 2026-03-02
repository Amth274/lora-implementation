#include "lora.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

static float rand_uniform(uint32_t *state) {
    // Xorshift32
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return (float)(*state) / (float)UINT32_MAX;
}

static float rand_normal(uint32_t *state, float stddev) {
    // Box-Muller transform
    float u1 = rand_uniform(state);
    float u2 = rand_uniform(state);
    if (u1 < 1e-7f) {
        u1 = 1e-7f;
    }
    float mag = stddev * sqrtf(-2.0f * logf(u1));
    float z0 = mag * cosf(2.0f * 3.14159265358979323846f * u2);
    return z0;
}

LoRAAdapter *lora_create(int out_dim, int in_dim, int rank, float alpha) {
    if (out_dim <= 0 || in_dim <= 0 || rank <= 0) {
        return NULL;
    }

    LoRAAdapter *adapter = (LoRAAdapter *)malloc(sizeof(LoRAAdapter));
    if (!adapter) {
        return NULL;
    }

    adapter->out_dim = out_dim;
    adapter->in_dim = in_dim;
    adapter->rank = rank;
    adapter->alpha = alpha;
    adapter->scale = alpha / (float)rank;

    size_t a_size = (size_t)rank * (size_t)in_dim;
    size_t b_size = (size_t)out_dim * (size_t)rank;

    adapter->A = (float *)calloc(a_size, sizeof(float));
    adapter->B = (float *)calloc(b_size, sizeof(float));
    if (!adapter->A || !adapter->B) {
        lora_free(adapter);
        return NULL;
    }

    return adapter;
}

void lora_free(LoRAAdapter *adapter) {
    if (!adapter) {
        return;
    }
    free(adapter->A);
    free(adapter->B);
    free(adapter);
}

int lora_init_random(LoRAAdapter *adapter, unsigned int seed, float stddev) {
    if (!adapter || !adapter->A || !adapter->B || stddev <= 0.0f) {
        return -1;
    }

    uint32_t state = (uint32_t)(seed ? seed : 1u);
    size_t a_size = (size_t)adapter->rank * (size_t)adapter->in_dim;
    size_t b_size = (size_t)adapter->out_dim * (size_t)adapter->rank;

    for (size_t i = 0; i < a_size; ++i) {
        adapter->A[i] = rand_normal(&state, stddev);
    }
    for (size_t i = 0; i < b_size; ++i) {
        adapter->B[i] = 0.0f;
    }
    return 0;
}

void lora_forward(const LoRAAdapter *adapter, const float *x, int batch, float *out) {
    if (!adapter || !adapter->A || !adapter->B || !x || !out || batch <= 0) {
        return;
    }

    int in_dim = adapter->in_dim;
    int out_dim = adapter->out_dim;
    int rank = adapter->rank;
    float scale = adapter->scale;

    float *tmp = (float *)calloc((size_t)batch * (size_t)rank, sizeof(float));
    if (!tmp) {
        return;
    }

    // tmp = x @ A^T, where A is [rank, in_dim]
    for (int b = 0; b < batch; ++b) {
        const float *x_row = x + ((size_t)b * (size_t)in_dim);
        float *tmp_row = tmp + ((size_t)b * (size_t)rank);
        for (int r = 0; r < rank; ++r) {
            const float *a_row = adapter->A + ((size_t)r * (size_t)in_dim);
            float acc = 0.0f;
            for (int i = 0; i < in_dim; ++i) {
                acc += x_row[i] * a_row[i];
            }
            tmp_row[r] = acc;
        }
    }

    // out = scale * (tmp @ B^T), where B is [out_dim, rank]
    for (int b = 0; b < batch; ++b) {
        const float *tmp_row = tmp + ((size_t)b * (size_t)rank);
        float *out_row = out + ((size_t)b * (size_t)out_dim);
        for (int o = 0; o < out_dim; ++o) {
            const float *b_row = adapter->B + ((size_t)o * (size_t)rank);
            float acc = 0.0f;
            for (int r = 0; r < rank; ++r) {
                acc += tmp_row[r] * b_row[r];
            }
            out_row[o] = scale * acc;
        }
    }

    free(tmp);
}
