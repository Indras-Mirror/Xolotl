// src/models/qwen4exp/kernels/hc_fused_a3b.cu - the fused hyper-connection read built at the 2048-wide shape (kA3b:
// hc_lr 256), without the router part; hc_fused_read hands a read of that width here.
#define HC_FUSED_VARIANT 1
#define HC_FUSED_N 2048
#define HC_FUSED_LR 256
#define HC_FUSED_READ hc_fused_read_a3b
#include "hc_fused.cu"
