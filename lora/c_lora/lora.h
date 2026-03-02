#ifndef C_LORA_LORA_H
#define C_LORA_LORA_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int in_dim;
    int out_dim;
    int rank;
    float alpha;
    float scale;
    float *A;  // shape: rank x in_dim
    float *B;  // shape: out_dim x rank
} LoRAAdapter;

LoRAAdapter *lora_create(int out_dim, int in_dim, int rank, float alpha);
void lora_free(LoRAAdapter *adapter);
int lora_init_random(LoRAAdapter *adapter, unsigned int seed, float stddev);

// x: [batch, in_dim], out: [batch, out_dim]
void lora_forward(const LoRAAdapter *adapter, const float *x, int batch, float *out);

#ifdef __cplusplus
}
#endif

#endif
