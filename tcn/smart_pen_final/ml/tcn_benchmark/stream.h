#pragma once
#include "weights.h"
#include <stdint.h>
#include <string.h>
template<int C,int D> struct Conv {
  float history[2*D+1][C] = {};
  unsigned pos=0;
  void step(const float* x,float* y,const float* w,const float* b) {
    memcpy(history[pos],x,C*sizeof(float));
    const unsigned idx[3]={(pos+1)%(2*D+1),(pos+D+1)%(2*D+1),pos};
    memcpy(y,b,12*sizeof(float));
    for(int k=0;k<3;k++) for(int c=0;c<C;c++) {
      float v=history[idx[k]][c];
      for(int o=0;o<12;o++) y[o]+=v*w[(k*C+c)*12+o];
    }
    for(int o=0;o<12;o++) if(y[o]<0) y[o]=0;
    pos=(pos+1)%(2*D+1);
  }
};
struct TCN {
 Conv<10,1> a; Conv<12,2> b; Conv<12,4> c; Conv<12,8> d; Conv<12,16> e; Conv<12,32> f;
 void step(const float* x,float* y) {
  float u[12],v[12];
  a.step(x,u,tcn_kernel_0,tcn_bias_0); b.step(u,v,tcn_kernel_1,tcn_bias_1); c.step(v,u,tcn_kernel_2,tcn_bias_2);
  d.step(u,v,tcn_kernel_3,tcn_bias_3); e.step(v,u,tcn_kernel_4,tcn_bias_4); f.step(u,v,tcn_kernel_5,tcn_bias_5);
  for(int o=0;o<2;o++){ y[o]=tcn_bias_6[o]; for(int i=0;i<12;i++) y[o]+=v[i]*tcn_kernel_6[i*2+o]; }
 }
};
