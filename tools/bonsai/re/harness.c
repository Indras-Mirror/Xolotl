#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include "ggml.h"
#include "ggml-quants.h"

static void dump_f32(const char *tag, const float *v, int n) {
    printf("%s n=%d\n", tag, n);
    for (int i=0;i<n;i++) printf("%.9g%s", v[i], (i%8==7)?"\n":" ");
    printf("\n");
}
static void dump_hex(const char *tag, const void *p, size_t n) {
    const uint8_t *b=p; printf("%s %zu ", tag, n);
    for (size_t i=0;i<n;i++) printf("%02x", b[i]);
    printf("\n");
}

int main(void) {
    // A: PTQ1_0 on smooth synthetic values, 512 = 4 blocks
    float a[512]; for (int j=0;j<512;j++) a[j]=0.6f*sinf(0.37f*j)+0.25f*cosf(1.13f*j)+0.05f*sinf(2.7f*j);
    block_ptq1_0 qa[4]; float da[512];
    quantize_row_ptq1_0_ref(a, qa, 512);
    dequantize_row_ptq1_0(qa, da, 512);
    dump_hex("PTQ_A", qa, sizeof(qa));
    dump_f32("DQ_A", da, 512);

    // B: exactly-ternary g128 row (4 groups, distinct scales) -> PTQ1_0 must be lossless
    float s[4]={0.01142883f,0.00993347f,0.02f,0.005f};
    float b[512]; uint32_t st=2463534242u;
    for (int g=0;g<4;g++) for (int j=0;j<128;j++){ st^=st<<13; st^=st>>17; st^=st<<5; b[g*128+j]=s[g]*(float)((int)(st%3)-1);}
    block_ptq1_0 qb[4]; float db[512];
    quantize_row_ptq1_0_ref(b, qb, 512); dequantize_row_ptq1_0(qb, db, 512);
    double eb=0, mb=0; for(int i=0;i<512;i++){double e=fabs(db[i]-b[i]); eb+=e*e; if(e>mb)mb=e;}
    printf("TERN_PTQ rmse=%.9g maxabs=%.9g\n", sqrt(eb/512), mb);
    // same ternary row through TQ1_0 (one 256-scale per half cannot hold two 128 scales)
    block_tq1_0 qt[2]; float dt[512];
    quantize_row_tq1_0_ref(b, qt, 512); dequantize_row_tq1_0(qt, dt, 512);
    double et=0, mt=0; for(int i=0;i<512;i++){double e=fabs(dt[i]-b[i]); et+=e*e; if(e>mt)mt=e;}
    printf("TERN_TQ1 rmse=%.9g maxabs=%.9g\n", sqrt(et/512), mt);
    dump_f32("DQ_B", db, 512);

    // D: Q2_0 byte layout roundtrip
    float d0[512]; for (int j=0;j<512;j++) d0[j]=0.5f*sinf(0.11f*j)+0.3f*cosf(0.7f*j);
    block_q2_0 qd[8]; float dd[512];
    quantize_row_q2_0_ref(d0, qd, 512); dequantize_row_q2_0(qd, dd, 512);
    dump_hex("Q2_D", qd, sizeof(qd));
    dump_f32("DQ_D", dd, 128);
    return 0;
}
