// Single-threaded reference for the two-column panel. No fast math.
#define _DARWIN_C_SOURCE
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { M = 10, K = 5 };
typedef struct { double x, y; } Pair;
typedef struct { double a, b, aa, ab, bb; } Fit;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

static Fit ols(const double *x, const double *y, size_t n) {
    double s[5][8] = {0}, t[5] = {0};
    for (size_t i = 0; i < n / 8 * 8; i += 8) {
        for (int j = 0; j < 8; ++j) {
            double a = x[i+j]-x[0], b = y[i+j]-y[0];
            s[0][j] += a; s[1][j] += b;
            s[2][j] += a*a; s[3][j] += a*b; s[4][j] += b*b;
        }
    }
    for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 8; ++j) t[i] += s[i][j];
    for (size_t i = n/8*8; i < n; ++i) {
        double a = x[i]-x[0], b = y[i]-y[0];
        t[0] += a; t[1] += b; t[2] += a*a; t[3] += a*b; t[4] += b*b;
    }
    double mx = x[0]+t[0]/n, my = y[0]+t[1]/n;
    double xx = t[2]-t[0]*t[0]/n, xy = t[3]-t[0]*t[1]/n;
    double b = xy/xx, var = (t[4]-t[1]*t[1]/n-b*xy)/(n-2);
    double v = var/xx;
    return (Fit){my-b*mx,b,var/n+mx*mx*v,-mx*v,v};
}

static int compare(const void *a, const void *b) {
    double d = ((const Pair *)a)->x - ((const Pair *)b)->x;
    return (d>0)-(d<0);
}
static double uniform(void) { return (rand()+0.5)/(RAND_MAX+1.); }
static double normal(void) {
    return sqrt(-2*log(uniform()))*cos(6.283185307179586*uniform());
}
// Marsaglia-Tsang gamma for df/2 > 1.
static double chisq(double df) {
    double d = df/2-1./3, c = 1/sqrt(9*d);
    for (;;) {
        double z = normal(), v = 1+c*z;
        if (v<=0) continue;
        v *= v*v;
        if (log(uniform()) < .5*z*z+d*(1-v+log(v))) return 2*d*v;
    }
}

static double pmm(const double *x, const double *y, size_t n) {
    double *xo = malloc(n*sizeof(double)), *yo = malloc(n*sizeof(double));
    Pair *donors = malloc(n*sizeof(Pair));
    double *completed = malloc(n*M*sizeof(double));
    size_t r = 0;
    for (size_t i = 0; i<n; ++i)
        if (isfinite(x[i])) { xo[r] = y[i]; yo[r++] = x[i]; }
    Fit f = ols(xo,yo,r);
    for (size_t i = 0; i<r; ++i) donors[i]=(Pair){f.a+f.b*xo[i],yo[i]};
    qsort(donors,r,sizeof(Pair),compare);
    double total = 0;
    for (int m = 0; m<M; ++m) {
        double scale = sqrt((r-2)/chisq(r-2)), z = normal();
        double a = f.a+scale*sqrt(f.aa)*z;
        double b = f.b+scale*(f.ab/sqrt(f.aa)*z+sqrt(f.bb-f.ab*f.ab/f.aa)*normal());
        for (size_t i = 0; i<n; ++i) {
            if (isfinite(x[i])) { completed[m*n+i]=x[i]; continue; }
            double q = a+b*y[i];
            size_t lo=0,hi=r;
            while (lo<hi) {
                size_t mid=(lo+hi)/2;
                if (donors[mid].x<q) lo=mid+1;
                else hi=mid;
            }
            size_t idx=0;
            for (int j=(int)(K*uniform()); j>=0; --j)
                idx = hi==r || (lo && q-donors[lo-1].x<=donors[hi].x-q) ? --lo : hi++;
            size_t l=idx,h=idx+1;
            while (l && donors[l-1].x==donors[idx].x) --l;
            while (h<r && donors[h].x==donors[idx].x) ++h;
            completed[m*n+i]=donors[l+(size_t)((h-l)*uniform())].y;
            total += completed[m*n+i];
        }
    }
    __asm__ volatile("" : : "r"(completed) : "memory");
    free(completed); free(donors); free(xo); free(yo);
    return total/(M*(n-r));
}

int main(int argc,char **argv) {
    if (argc!=3) return 1;
    int pool = !strcmp(argv[1],"pool");
    FILE *in=fopen(argv[2],"r");
    char line[512];
    if (!in || !fgets(line,sizeof line,in)) return 2;
    size_t cap=32768,n=0;
    double *x=malloc(cap*sizeof(double)),*y=malloc(cap*sizeof(double));
    while (fgets(line,sizeof line,in)) {
        char *s=line;
        if (pool && *s=='0') continue;
        for (int j=0;j<(pool?2:3);++j)
            if (!strsep(&s,",")) return 3;
        if (n==cap) {
            cap*=2;
            x=realloc(x,cap*sizeof(double)); y=realloc(y,cap*sizeof(double));
        }
        char *field=strsep(&s,",");
        if (!field || !s) return 4;
        x[n]=*field?strtod(field,NULL):NAN; y[n++]=strtod(s,NULL);
    }
    fclose(in);
    srand(42);
    double start=now();
    if (pool) {
        if (n%M) return 5;
        n/=M;
        Fit f[M],q={0};
        for (int i=0;i<M;++i) {
            f[i]=ols(x+i*n,y+i*n,n);
            q.a+=f[i].a/M; q.b+=f[i].b/M;
            q.aa+=f[i].aa/M; q.ab+=f[i].ab/M; q.bb+=f[i].bb/M;
        }
        for (int i=0;i<M;++i) {
            double a=f[i].a-q.a,b=f[i].b-q.b,w=(1.+1./M)/(M-1);
            q.aa+=w*a*a; q.ab+=w*a*b; q.bb+=w*b*b;
        }
        printf("%.17g %.17g %.17g %.17g %.17g %.17g\n",now()-start,q.a,q.b,q.aa,q.ab,q.bb);
    } else {
        double mean=pmm(x,y,n);
        printf("%.17g %.17g\n",now()-start,mean);
    }
    free(x); free(y);
}
