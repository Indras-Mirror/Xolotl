// src/models/qwen4exp/kernels/mid_chain_a3b.cu - the GDN layer's middle as one persistent kernel (mid_chain.cu) built
// at the 2048-wide shape (32 GDN value heads); mid_chain hands a layer of that width here.
#define MID_VARIANT 1
#define MID_N 2048
#define MID_HV 32
#define MID_TUNED 0
#define MID_SPLIT -4
#define MID_NS mkmid_a3b
#include "mid_chain.cu"
