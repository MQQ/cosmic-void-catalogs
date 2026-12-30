// FastPM-style particle-mesh simulation (Feng et al. 2016 kick/drift factors), Zel'dovich ICs.
// usage: pm N L seed aend nsteps outprefix
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>
#include <fftw3.h>
#define PI 3.14159265358979
static double Om=0.3111,Ob=0.0490,hh=0.6766,ns=0.9665,s8=0.8102;      /* change with the environment variables OM, OB, HH, S8 */
static void set(const char*k,double*x){ if(getenv(k)) *x=atof(getenv(k)); }
static double OL; static double E(double a){return sqrt(Om/(a*a*a)+OL);}
// growth (numerical integral, normalised D(1)=1)
static double Dun(double a){int n=2000;double s=0,da=a/n;for(int i=0;i<n;i++){double x=(i+0.5)*da;double y=x*E(x);s+=da/(y*y*y);}return 2.5*Om*E(a)*s;}
static double D1n; static double D1(double a){return Dun(a)/D1n;}
static double dD(double a){double e=1e-4*a;return (D1(a+e)-D1(a-e))/(2*e);}
static double Gp(double a){return a*a*a*E(a)*dD(a);}
// Eisenstein & Hu 98 no-wiggle + simple form (wiggles not needed for void finding)
static double T0(double k){ double om=Om*hh*hh,ob=Ob*hh*hh,th=2.7255/2.7;double s=44.5*log(9.83/om)/sqrt(1+10*pow(ob,0.75));
 double al=1-0.328*log(431*om)*Ob/Om+0.38*log(22.3*om)*pow(Ob/Om,2);double kk=k*hh; double G=Om*hh*(al+(1-al)/(1+pow(0.43*kk*s,4)));
 double q=k*th*th/G;double L=log(2*M_E+1.8*q),C=14.2+731/(1+62.5*q);return L/(L+C*q*q);}
static double A=1; static double Plin(double k){double t=T0(k);return A*pow(k,ns)*t*t;}
static double sigR(double R){double s=0;for(double lk=log(1e-4);lk<log(50);lk+=0.005){double k=exp(lk),x=k*R,w=3*(sin(x)-x*cos(x))/(x*x*x);s+=0.005*k*k*k*Plin(k)*w*w/(2*PI*PI);}return sqrt(s);}
static unsigned long long rs; 
static inline unsigned long long mix(unsigned long long z){z+=0x9e3779b97f4a7c15ULL;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;return z^(z>>31);}
static inline double u01(unsigned long long k){return ((mix(k)>>11)+0.5)*(1.0/9007199254740992.0);}
int main(int c,char**v){ set("OM",&Om); set("OB",&Ob); set("HH",&hh); set("S8",&s8); int N=atoi(v[1]);double L=atof(v[2]);long seed=atol(v[3]);double aend=atof(v[4]);int nst=atoi(v[5]);char*out=v[6];
 OL=1-Om;D1n=Dun(1.0);A=1;A=pow(s8/sigR(8),2); int nt=omp_get_max_threads();fftwf_init_threads();fftwf_plan_with_nthreads(nt);
 long Nz=N+2;size_t nm=(size_t)N*N*Nz;size_t np=(size_t)N*N*N; float*g=fftwf_malloc(nm*4);
 fftwf_complex*gk=(fftwf_complex*)g; fftwf_plan fw=fftwf_plan_dft_r2c_3d(N,N,N,g,gk,FFTW_ESTIMATE),bw=fftwf_plan_dft_c2r_3d(N,N,N,gk,g,FFTW_ESTIMATE);
 float*x=malloc(np*12),*p=malloc(np*12); if(!x||!p){puts("mem");return 1;}
 double kf=2*PI/L,V=L*L*L; double a0=0.05;
 for(int ax=0;ax<3;ax++){ // white noise -> delta_k -> psi_ax
  #pragma omp parallel for collapse(2)
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)for(int k=0;k<N;k++){unsigned long long id=((unsigned long long)i*N+j)*N+k;unsigned long long b=mix(seed*1000003ULL)+2*id;
   g[((size_t)i*N+j)*Nz+k]=sqrt(-2*log(u01(b)))*cos(2*PI*u01(b+1));}
  fftwf_execute(fw);
  #pragma omp parallel for collapse(2)
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)for(int k=0;k<=N/2;k++){size_t q=((size_t)i*N+j)*(N/2+1)+k;double kk[3]={i>N/2?i-N:i,j>N/2?j-N:j,k};for(int d=0;d<3;d++)kk[d]*=kf;
   double k2=kk[0]*kk[0]+kk[1]*kk[1]+kk[2]*kk[2];if(k2==0||i==N/2||j==N/2||k==N/2){gk[q][0]=gk[q][1]=0;continue;}
   double amp=sqrt(Plin(sqrt(k2))*(double)np/V)/(double)np; // delta_k (unnormalised FFT, D=1), then /np for inverse
   double f=amp*kk[ax]/k2; // psi = i k/k2 delta  (delta=-div psi)
   float re=gk[q][0],im=gk[q][1];gk[q][0]=-im*f;gk[q][1]=re*f;}
  fftwf_execute(bw); double D0=D1(a0),G0=Gp(a0);
  #pragma omp parallel for collapse(2)
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)for(int k=0;k<N;k++){size_t q=((size_t)i*N+j)*N+k;float ps=g[((size_t)i*N+j)*Nz+k];int id[3]={i,j,k};
   double xx=(id[ax]+0.5)*L/N+D0*ps;xx-=L*floor(xx/L);x[3*q+ax]=xx;p[3*q+ax]=G0*ps;}
 }
 double*as=malloc(sizeof(double)*(nst+1));for(int i=0;i<=nst;i++){double t=(double)i/nst; as[i]=a0+(aend-a0)*t;}
 double cs=L/N; int*W=(int*)malloc((N+8)*sizeof(int));W+=4;for(int i=-4;i<N+4;i++)W[i]=(i+N)%N; double t0=omp_get_wtime();
 #define M(i,j,k) g[((size_t)(i)*N+(j))*Nz+(k)]
 for(int s=0;s<=nst;s++){ double a=as[s];
  memset(g,0,nm*4);
  #pragma omp parallel for
  for(size_t q=0;q<np;q++){double X=x[3*q]/cs-0.5,Y=x[3*q+1]/cs-0.5,Z=x[3*q+2]/cs-0.5;int i=floor(X),j=floor(Y),k=floor(Z);float dx=X-i,dy=Y-j,dz=Z-k;
   int i1=(i+1+N)%N,j1=(j+1+N)%N,k1=(k+1+N)%N;i=(i+N)%N;j=(j+N)%N;k=(k+N)%N;float tx=1-dx,ty=1-dy,tz=1-dz;
   #pragma omp atomic
   M(i,j,k)+=tx*ty*tz;
   #pragma omp atomic
   M(i,j,k1)+=tx*ty*dz;
   #pragma omp atomic
   M(i,j1,k)+=tx*dy*tz;
   #pragma omp atomic
   M(i,j1,k1)+=tx*dy*dz;
   #pragma omp atomic
   M(i1,j,k)+=dx*ty*tz;
   #pragma omp atomic
   M(i1,j,k1)+=dx*ty*dz;
   #pragma omp atomic
   M(i1,j1,k)+=dx*dy*tz;
   #pragma omp atomic
   M(i1,j1,k1)+=dx*dy*dz;}
  if(s==nst){ // save density on N^3 mesh before force
   char fn[500];sprintf(fn,"%s_rho.f32",out);FILE*f=fopen(fn,"wb");for(int i=0;i<N;i++)for(int j=0;j<N;j++)fwrite(&M(i,j,0),4,N,f);fclose(f);}
  fftwf_execute(fw);
  #pragma omp parallel for collapse(2)
  for(int i=0;i<N;i++)for(int j=0;j<N;j++)for(int k=0;k<=N/2;k++){size_t q=((size_t)i*N+j)*(N/2+1)+k;double kx=kf*(i>N/2?i-N:i),ky=kf*(j>N/2?j-N:j),kz=kf*k,k2=kx*kx+ky*ky+kz*kz;
   if(k2==0){gk[q][0]=gk[q][1]=0;continue;} double f=-1.0/k2/(double)np; gk[q][0]*=f;gk[q][1]*=f;}
  fftwf_execute(bw); // g = inverse laplacian of delta ; displacement-like force = -grad g
  double kd; double fac; 
  double ac=a; double aL=(s==0)?a:0.5*(as[s-1]+as[s]); double aR=(s==nst)?a:0.5*(as[s]+as[s+1]);
  kd=(Gp(aR)-Gp(aL))/D1(ac); // full kick between half steps (KDK merged)
  int last=(s==nst); double aN=last?a:as[s+1]; double dr=last?0:(D1(aN)-D1(a))/Gp(aR);
  #pragma omp parallel for
  for(size_t q=0;q<np;q++){double X=x[3*q]/cs-0.5,Y=x[3*q+1]/cs-0.5,Z=x[3*q+2]/cs-0.5;int i=floor(X),j=floor(Y),k=floor(Z);float dx=X-i,dy=Y-j,dz=Z-k;float fo[3]={0,0,0};i=(i+N)%N;j=(j+N)%N;k=(k+N)%N;
   for(int e=0;e<8;e++){int I=W[i+(e>>2)],J=W[j+((e>>1)&1)],K=W[k+(e&1)];float w=((e>>2)?dx:1-dx)*(((e>>1)&1)?dy:1-dy)*((e&1)?dz:1-dz);
    int ip=W[I+1],im=W[I-1],ip2=W[I+2],im2=W[I-2],jp=W[J+1],jm=W[J-1],jp2=W[J+2],jm2=W[J-2],kp=W[K+1],km=W[K-1],kp2=W[K+2],km2=W[K-2];
    fo[0]+=w*(8*(M(ip,J,K)-M(im,J,K))-(M(ip2,J,K)-M(im2,J,K)));fo[1]+=w*(8*(M(I,jp,K)-M(I,jm,K))-(M(I,jp2,K)-M(I,jm2,K)));fo[2]+=w*(8*(M(I,J,kp)-M(I,J,km))-(M(I,J,kp2)-M(I,J,km2)));}
   for(int d=0;d<3;d++){p[3*q+d]+=-fo[d]/(12*cs)*kd; if(!last){double xx=x[3*q+d]+p[3*q+d]*dr;xx-=L*floor(xx/L);if(xx>=L)xx-=L;x[3*q+d]=xx;}}}
  if(s%5==0||last){printf("step %d a=%.4f t=%.0fs\n",s,a,omp_get_wtime()-t0);fflush(stdout);}
 }
 // peculiar velocity in RSD displacement units (Mpc/h): v/(aH) = p/(a^2 E) ; p=a^2 dx/dt/H0
 double fr=1.0/(aend*aend*E(aend));
 #pragma omp parallel for
 for(size_t q=0;q<3*np;q++)p[q]*=fr;
 char fn[500];sprintf(fn,"%s_x.f32",out);FILE*f=fopen(fn,"wb");fwrite(x,12,np,f);fclose(f);sprintf(fn,"%s_u.f32",out);f=fopen(fn,"wb");fwrite(p,12,np,f);fclose(f);
 printf("done sigma8(lin,aend)=%.3f f=%.3f\n",s8*D1(aend),aend*dD(aend)/D1(aend));return 0;}
