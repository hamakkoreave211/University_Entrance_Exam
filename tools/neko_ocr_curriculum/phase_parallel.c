// Exact four-phase parallel scheduling: same model, CTC candidates and
// rescoring, independent per-view arenas. No confidence gate, no changed math.
#include "phase_native.c"
typedef struct {Model*m;const float*x;int width,active,view,cap,ok,n,k;Arena*a;float*f;int out[FRAME_MAX];} PhaseWork;
static void* phase_worker(void*ptr){
 PhaseWork*w=ptr;Arena*a=arena();if(!a)return NULL;w->a=a;if(setjmp(a->jump))return NULL;
 int dx=w->view*2,n=w->width;if(w->active+dx>n)n=(w->active+dx+31)&~31;
 if(n>MAX_W||w->cap<n/8)return NULL;
 const float*in=w->x;float*tmp=NULL;
 if(dx){
  tmp=mem(a,(size_t)3*48*n*sizeof(float));memset(tmp,0,(size_t)3*48*n*sizeof(float));
  for(int i=0;i<3*48;i++){float*d=tmp+(size_t)i*n;const float*s=w->x+(size_t)i*w->width;for(int j=0;j<dx;j++)d[j]=s[0];memcpy(d+dx,s,(size_t)w->active*sizeof(float));}
  in=tmp;
 }
 w->n=n/8;w->f=features(a,w->m,in,n);release(a,tmp);
 Top*t=mem(a,(size_t)w->n*sizeof(Top));beam_parallel(w->m,w->f,w->n,t,1);
 w->k=prefix_ctc(a,t,w->n,8,w->out);release(a,t);w->ok=1;return NULL;
}
int neko_v3_decode_phase_parallel(void*p,const float*x,int width,int active,int*out,int cap,int workers){
 if(!p||!x||!out||width<8||width>MAX_W||width%8||active<1||active>width||cap<width/8||workers<1||workers>8)return -1;
 if(active>MAX_W-6||workers<4)return neko_v3_decode_phase_joint(p,x,width,active,out,cap,workers);
 Model*m=p;PhaseWork wr[4]={0};pthread_t th[4];int started[4]={0};
 for(int i=0;i<4;i++){wr[i].m=m;wr[i].x=x;wr[i].width=width;wr[i].active=active;wr[i].view=i;wr[i].cap=cap;if(i&&pthread_create(th+i,NULL,phase_worker,wr+i)==0)started[i]=1;else if(i)phase_worker(wr+i);}
 phase_worker(wr);for(int i=1;i<4;i++)if(started[i])pthread_join(th[i],NULL);
 int valid=1;for(int i=0;i<4;i++)if(!wr[i].ok)valid=0;
 int n=-1;
 if(valid){
  int best=0;double max=-INFINITY;
  for(int i=0;i<4;i++){int dup=0;for(int j=0;j<i;j++)if(wr[i].k==wr[j].k&&!memcmp(wr[i].out,wr[j].out,(size_t)wr[i].k*sizeof(int)))dup=1;if(dup)continue;
   double s=0;for(int v=0;v<4;v++)s+=seq_score(m,wr[v].f,wr[v].n,wr[i].out,wr[i].k);if(s>max){max=s;best=i;}}
  n=wr[best].k;memcpy(out,wr[best].out,(size_t)n*sizeof(int));
 }
 for(int i=0;i<4;i++)clear(wr[i].a);return n;
}
