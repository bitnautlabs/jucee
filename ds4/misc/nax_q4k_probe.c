#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include "ds4_gpu.h"
#define QT_Q4K 12u
typedef struct { uint16_t d, dmin; unsigned char scales[12]; unsigned char qs[128]; } q4k_t;
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+1e-9*t.tv_nsec;}
static unsigned rs=2463534242u;
static unsigned nxt(void){rs^=rs<<13;rs^=rs>>17;rs^=rs<<5;return rs;}
static void fill_block(q4k_t*p, unsigned char*nib){
  p->d=0x4000; p->dmin=0;
  for(int b=0;b<12;b++)p->scales[b]=0x3F;
  memset(p->qs,0,128);
  for(int k=0;k<256;k++){
    int il=k>>4, i=k&15;
    int byte=(il/4)*32 + 16*(il&1) + i;
    if((il&3)>=2) p->qs[byte] |= (unsigned char)(nib[k]<<4);
    else          p->qs[byte] |= nib[k]; } }
static float deq_elem(const q4k_t*row, uint64_t k){
  const q4k_t*b = row + (k>>8); k &= 255;
  int il=(int)(k>>4); unsigned short i=(unsigned short)(k&15);
    const unsigned char* q = b->qs + (il/4)*32 + 16*(il&1);
  int ilv = il & 3;
  int j=(il/4)*2, kk=(ilv/2);
  float sc0;
  if(j<4) sc0=(float)(b->scales[j+kk]&63);
  else    sc0=(float)(((b->scales[j+4+kk]&0x0f)|((b->scales[j-4+kk]&0xc0)>>2)));
  float d = ilv<2 ? 2.0f : 2.0f/16.0f;
  unsigned char byte = q[i];
  unsigned qq = ilv<2 ? (byte & 0x0F) : ((byte & 0xF0));
  return d*sc0*(float)qq; }
int main(int argc,char**argv){
  setvbuf(stdout,NULL,_IONBF,0);
  uint64_t K=argc>1?strtoull(argv[1],0,10):1024, N=argc>2?strtoull(argv[2],0,10):3584;
  uint64_t NT=argc>3?strtoull(argv[3],0,10):2048;
  int bench=argc>4;
  if(K%256||N%64){printf("K%%256 N%%64 required\n");return 1;}
  uint64_t BPR=K/256, wbytes=N*BPR*144;
  int fd=open("/tmp/qwperf/fakemodel.bin",O_RDWR|O_CREAT|O_TRUNC,0644);
  if(ftruncate(fd,(off_t)wbytes)){perror("trunc");return 1;}
  void*map=mmap(NULL,wbytes,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
  if(map==MAP_FAILED){perror("mmap");return 1;}
  q4k_t*w=(q4k_t*)map;
  unsigned char nib[256];
  for(uint64_t n=0;n<N;n++)
    for(uint64_t blk=0;blk<BPR;blk++){
      for(int k=0;k<256;k++)nib[k]=(unsigned char)(nxt()&15);
      fill_block(w+n*BPR+blk,nib); }
  float*x=aligned_alloc(64,(size_t)K*NT*4);
  for(uint64_t i=0;i<K*NT;i++)x[i]=(float)((int)(nxt()>>8)%2000-1000)/1000.0f;
  if(!ds4_gpu_init()||!ds4_gpu_set_model_map(map,wbytes)){printf("setup FAIL\n");return 1;}
  ds4_gpu_tensor*xt=ds4_gpu_tensor_alloc((uint64_t)K*NT*4);
  ds4_gpu_tensor*ot=ds4_gpu_tensor_alloc((uint64_t)N*NT*4);
  if(!xt||!ot||!ds4_gpu_tensor_write(xt,0,x,(uint64_t)K*NT*4)){printf("alloc fail\n");return 1;}
  if(!ds4_gpu_matmul_quant_tensor(ot,map,wbytes,0,QT_Q4K,K,N,xt,NT)){printf("matmul FAIL\n");return 1;}
  double gf=2.0*(double)K*(double)N*(double)NT/1e9;
  if(getenv("FULL_MAP")){
    float*xd=calloc((size_t)K*NT,4);
    for(uint64_t kt=0;kt<K;kt++){
      xd[kt-1>=0&&kt>0?kt-1:K-1]=0.0f; if(kt>0)xd[kt-1]=0.0f; else for(uint64_t z=0;z<K*NT;z++)xd[z]=0; 
      xd[kt]=1.0f;
      ds4_gpu_tensor_write(xt,0,xd,(uint64_t)K*NT*4);
      if(!ds4_gpu_matmul_quant_tensor(ot,map,wbytes,0,QT_Q4K,K,N,xt,NT)){printf("mm fail\n");return 1;}
      float*o=malloc((size_t)N*NT*4); ds4_gpu_tensor_read(ot,0,o,(uint64_t)N*NT*4);
      uint64_t bad=0;
      for(uint64_t nn=0;nn<N;nn++){float got=o[nn],exp=deq_elem(w+nn*BPR,kt);
        if(fabs(got-exp)>1e-3*(fabs(exp)+1.0))bad++;}
      if(bad)printf("BADk=%llu bad=%llu/%llu\n",(unsigned long long)kt,(unsigned long long)bad,(unsigned long long)N);
      free(o);}
    printf("FULL_MAP done K=%llu\n",(unsigned long long)K); return 0; }
  if(getenv("MAP_MODE")){
    uint64_t ktest=(uint64_t)atoi(getenv("KTEST"));
    float*xd=calloc((size_t)K*NT,4); xd[ktest]=1.0f;
    ds4_gpu_tensor_write(xt,0,xd,(uint64_t)K*NT*4);
    if(!ds4_gpu_matmul_quant_tensor(ot,map,wbytes,0,QT_Q4K,K,N,xt,NT)){printf("mm fail\n");return 1;}
    float*o=malloc((size_t)N*NT*4); ds4_gpu_tensor_read(ot,0,o,(uint64_t)N*NT*4);
    int bad=0;
    for(uint64_t nn=0;nn<N;nn++){
      float got=o[nn], exp=deq_elem(w+nn*BPR,ktest);
      if(fabs(got-exp)>1e-3*(fabs(exp)+1.0)){
        if(bad<8)printf("n=%llu k=%llu got=%.4f exp=%.4f\n",(unsigned long long)nn,(unsigned long long)ktest,got,exp);
        bad++; } }
    printf("MAP k=%llu bad=%llu/%llu\n",(unsigned long long)ktest,(unsigned long long)bad,(unsigned long long)N);
    return bad?2:0; }
  if(!bench){
    float*out=malloc((size_t)N*NT*4);
    if(!ds4_gpu_tensor_read(ot,0,out,(uint64_t)N*NT*4)){printf("read fail\n");return 1;}
    double worst=0;int wn=0;
    for(int t=0;t<3;t++)for(uint64_t nn2=0;nn2<N;nn2+=313){uint64_t nn=nn2;
      double acc=0; for(uint64_t k=0;k<K;k++)acc+=(double)(_Float16)x[t*K+k]*(double)deq_elem(w+nn2*BPR,k);
      double got=out[(uint64_t)t*N+nn];
      double rel=fabs(acc-got)/(fabs(acc)+3.0);
      if(rel>worst){worst=rel;wn=(int)nn;} }
    printf("check worst_rel=%.3e @n=%d %s\n",worst,wn,worst<2e-3?"OK":"MISMATCH");
    return worst<2e-3?0:2; }
  if(getenv("UNBATCHED")){
    double bfin=1e9,benq=1e9,wall=0; int iters=8;
    double T0=now();
    for(int r=0;r<4;r++){ double t0=now();
      for(int it=0;it<iters;it++){
        double e0=now();
        if(!ds4_gpu_matmul_quant_tensor(ot,map,wbytes,0,QT_Q4K,K,N,xt,NT)){printf("fail\n");return 1;}
        double e1=now(); if(e1-e0<benq)benq=e1-e0; }
      double dt=(now()-t0)/iters; if(dt<bfin)bfin=dt; }
    wall=(now()-T0)/(4.0*iters);
    printf("UNBATCHED K=%llu N=%llu NT=%llu  round=%.3f ms  enqueue=%.3f ms  (gpu=%.3f)\n",
      (unsigned long long)K,(unsigned long long)N,(unsigned long long)NT,bfin*1e3,benq*1e3,(bfin-benq)*1e3);
    return 0; }
  double best=1e9;
  for(int r=0;r<6;r++){double t0=now();
    for(int it=0;it<8;it++)
      if(!ds4_gpu_matmul_quant_tensor(ot,map,wbytes,0,QT_Q4K,K,N,xt,NT)){printf("fail\n");return 1;}
    double dt=(now()-t0)/8; if(dt<best)best=dt; }
  printf("K=%llu N=%llu NT=%llu  %.3f ms  %.1f TF/s\n",
    (unsigned long long)K,(unsigned long long)N,(unsigned long long)NT,best*1e3,gf/(best*1e9));
  return 0; }
