// draw biased galaxies from particles: gal prefix N L nbar alpha rhoe eps ndraw seed0 fsub sigv
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <sys/stat.h>
static float*mp(const char*fn){int fd=open(fn,O_RDONLY);struct stat st;fstat(fd,&st);void*p=mmap(0,st.st_size,PROT_READ,MAP_PRIVATE,fd,0);madvise(p,st.st_size,MADV_SEQUENTIAL);return (float*)p;}
static inline unsigned long long mix(unsigned long long z){z+=0x9e3779b97f4a7c15ULL;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static inline double u01(unsigned long long k){return ((mix(k)>>11)+0.5)*(1.0/9007199254740992.0);}
int main(int c,char**v){char*pre=v[1];int N=atoi(v[2]);double L=atof(v[3]),nb=atof(v[4]),al=atof(v[5]),re=atof(v[6]),ep=atof(v[7]);int nd=atoi(v[8]);long s0=atol(v[9]);double fs=atof(v[10]),sv=atof(v[11]);
 size_t np=(size_t)N*N*N;float*r=malloc(np*4),*x,*pr=malloc(np*4);char fn[500];FILE*f;
 sprintf(fn,"%s_rho.f32",pre);f=fopen(fn,"rb");if(fread(r,4,np,f)!=np)return 1;fclose(f);sprintf(fn,"%s_x.f32",pre);x=mp(fn);
 double cs=L/N,S=0;
 #pragma omp parallel for reduction(+:S)
 for(size_t q=0;q<np;q++){double X=x[3*q]/cs-0.5,Y=x[3*q+1]/cs-0.5,Z=x[3*q+2]/cs-0.5;int i=floor(X),j=floor(Y),k=floor(Z);double dx=X-i,dy=Y-j,dz=Z-k,d=0;
  for(int e=0;e<8;e++){int I=(i+(e>>2)+N)%N,J=(j+((e>>1)&1)+N)%N,K=(k+(e&1)+N)%N;d+=r[((size_t)I*N+J)*N+K]*((e>>2)?dx:1-dx)*(((e>>1)&1)?dy:1-dy)*((e&1)?dz:1-dz);}
  double w=d>0?pow(d,al)*exp(-pow(re/d,ep)):0;pr[q]=w;S+=w;}
 double A=nb*L*L*L/S;double mx=0;for(size_t q=0;q<np;q++)if(pr[q]*A>mx)mx=pr[q]*A;fprintf(stderr,"max prob %.3f\n",mx);
 free(r);float*u;sprintf(fn,"%s_u.f32",pre);u=mp(fn);
 for(int d=0;d<nd;d++){unsigned long long b=mix(s0+d)*7919ULL;sprintf(fn,"%s_g%ld.f32",pre,s0+d);f=fopen(fn,"wb");long n=0;
  for(size_t q=0;q<np;q++)if(u01(b+q)<pr[q]*A){float o[6];for(int a=0;a<3;a++){o[a]=x[3*q+a];double g=sqrt(-2*log(u01(b+np+8*q+2*a)))*cos(6.283185307179586*u01(b+np+8*q+2*a+1));o[3+a]=u[3*q+a]+sv*g;}fwrite(o,4,6,f);n++;}
  fclose(f);fprintf(stderr,"draw %d: %ld gals n=%.3e\n",d,n,n/(L*L*L));}
 if(fs>0){sprintf(fn,"%s_m.f32",pre);f=fopen(fn,"wb");for(size_t q=0;q<np;q++)if(u01(mix(99)+q)<fs){fwrite(x+3*q,4,3,f);fwrite(u+3*q,4,3,f);}fclose(f);}
 return 0;}
