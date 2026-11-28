#include <stdio.h>
#include "ggml.h"
#include "ggml-quants.h"
int main(void){
    float x[512];
    for(int j=0;j<512;j++) x[j]=(float)(((j*37)%101)-50)*0.01f;
    block_q2_0 q[8]; float y[512];
    quantize_row_q2_0_ref(x,q,512); dequantize_row_q2_0(q,y,512);
    unsigned char *b=(unsigned char*)q;
    for(int i=0;i<144;i++) printf("%02x", b[i]); printf("\n");
    for(int i=0;i<512;i++) printf("%.9g%c", y[i], (i%8==7)?'\n':' ');
    return 0;
}
