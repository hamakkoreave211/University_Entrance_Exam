// V42: reuse V41 exact full-class screening. Expand CTC candidate lattice,
// compare each sequence with all image phases, and audit alternatives.
// No language dictionary, no learned extra parameters, no source text in decode.
#include "exact_integer.c"
enum {NB=4, EACH=NB+2, TOTAL=4*EACH, VARIANTS=8};
typedef struct{int n,ids[FRAME_MAX],phase,rank;double score;} Hyp;
typedef struct{Cert*m;const float*x;int width,active,view,cap,n,ok,expand;Arena*a;float*f;Hyp h[EACH];int nh;} Work42;
// Per-view original beam, with optional blank penalty for proposals only.
static int nbest(Arena*a,const Top*top,int n,int keep,double penalty,Hyp*out){
 Prefix*beam=mem(a,BEAM_MAX*sizeof(Prefix)),*cand=mem(a,CAND_MAX*sizeof(Prefix));
 int nb=1;beam[0].n=0;beam[0].pb=0;beam[0].pn=-INFINITY;
 for(int i=0;i<n;i++){
  int nc=0;const Top*t=top+i;
  for(int j=0;j<nb;j++){
   const Prefix*p=beam+j;double total=logplus(p->pb,p->pn);int last=p->n?p->id[p->n-1]:-1;
   add_prefix(a,cand,&nc,p,-1,total+t->blank-penalty,-INFINITY);
   for(int k=0;k<TOP_K;k++){
    int c=t->id[k];double v=t->v[k];if(!c)continue;
    if(c==last){add_prefix(a,cand,&nc,p,-1,-INFINITY,p->pn+v);if(p->pb!=-INFINITY)add_prefix(a,cand,&nc,p,c,-INFINITY,p->pb+v);}
    else add_prefix(a,cand,&nc,p,c,-INFINITY,total+v);
   }
  }
  nb=nc<8?nc:8;double scores[CAND_MAX];for(int k=0;k<nc;k++)scores[k]=logplus(cand[k].pb,cand[k].pn);
  for(int k=0;k<nb;k++){int best=-1;for(int j=0;j<nc;j++)if(best<0||scores[j]>scores[best])best=j;beam[k]=cand[best];scores[best]=-INFINITY;}
 }
 int count=keep<nb?keep:nb;
 for(int j=0;j<count;j++){out[j].n=beam[j].n;for(int i=0;i<out[j].n;i++)out[j].ids[i]=beam[j].id[i];}
 release(a,beam);release(a,cand);return count;
}
static void* work42(void*ptr){
 Work42*w=ptr;Arena*a=arena();if(!a)return NULL;w->a=a;if(setjmp(a->jump))return NULL;
 int dx=w->view*2,n=w->width;if(w->active+dx>n)n=(w->active+dx+31)&~31;if(n>MAX_W||w->cap<n/8)return NULL;
 const float*in=w->x;float*tmp=NULL;
 if(dx){tmp=mem(a,(size_t)3*48*n*sizeof(float));memset(tmp,0,(size_t)3*48*n*sizeof(float));for(int i=0;i<3*48;i++){float*d=tmp+(size_t)i*n;const float*s=w->x+(size_t)i*w->width;for(int j=0;j<dx;j++)d[j]=s[0];memcpy(d+dx,s,(size_t)w->active*sizeof(float));}in=tmp;}
 w->n=n/8;w->f=features(a,&w->m->visual,in,n);release(a,tmp);Top*t=mem(a,(size_t)w->n*sizeof(Top));
 for(int i=0;i<w->n;i++)cert_top(w->m,w->f+(size_t)i*D,t+i);
 w->nh=nbest(a,t,w->n,w->expand?NB:1,0,w->h);
 for(int j=0;j<w->nh;j++){w->h[j].phase=w->view;w->h[j].rank=j;}
 if(w->expand){for(int b=0;b<2;b++){int j=w->nh;w->nh+=nbest(a,t,w->n,1,b?2.:1.,w->h+j);w->h[j].phase=w->view;w->h[j].rank=NB+b;}}
 release(a,t);w->ok=1;return NULL;
}
// Exact cached logits and reachability pruning for original CTC probability.
// Avoid the same FP32 dot at every occurrence of the same character.
static double cached_score(const float*logit,int count,const int*map,int frames,const Hyp*h){
 int states=2*h->n+1;int ids[STATES];double a[STATES],b[STATES];
 for(int j=0;j<states;j++){ids[j]=j%2?map[h->ids[j/2]]:0;a[j]=-INFINITY;}
 a[0]=logit[0];if(h->n)a[1]=logit[ids[1]];
 int prevhi=h->n?1:0;
 for(int i=1;i<frames;i++){
  const float*x=logit+(size_t)i*count;
  int hi=prevhi+2;if(hi>=states)hi=states-1;
  for(int j=0;j<=hi;j++){
   double s=j<=prevhi?a[j]:-INFINITY;
   if(j&&j-1<=prevhi)s=logplus(s,a[j-1]);
   if(j>1&&ids[j]&&ids[j]!=ids[j-2]&&j-2<=prevhi)s=logplus(s,a[j-2]);
   b[j]=s+x[ids[j]];
  }
  memcpy(a,b,(size_t)(hi+1)*sizeof(double));prevhi=hi;
 }
 return h->n?logplus(prevhi>=states-1?a[states-1]:-INFINITY,prevhi>=states-2?a[states-2]:-INFINITY):a[0];
}
static int same(const Hyp*a,const Hyp*b){return a->n==b->n&&!memcmp(a->ids,b->ids,(size_t)a->n*sizeof(int));}
static int allowed(int rank,int variant){if(variant==0)return rank==0;if(variant==1)return rank<2;if(variant==2)return rank<NB;return 1;}
// Returns eight predictions (each has capacity cap), margins and exact-score audit.
// Mode 0 scores original hypotheses only; mode 1 scores expanded lattice.
int neko_v42_decode(void*p,const float*x,int width,int active,int*out,int cap,int workers,int expand,int verify,int*lens,double*margins,int*stats){
 if(!p||!x||!out||!lens||!margins||!stats||width<8||width>MAX_W||width%8||active<1||active>width||cap<width/8||cap>FRAME_MAX||workers<1||workers>8)return -1;
 int views=active>MAX_W-6?1:4;Cert*m=p;Work42 w[4]={0};pthread_t th[4];int start[4]={0};
 for(int i=0;i<views;i++){w[i].m=m;w[i].x=x;w[i].width=width;w[i].active=active;w[i].view=i;w[i].cap=cap;w[i].expand=expand;if(i&&workers>=4&&pthread_create(th+i,NULL,work42,w+i)==0)start[i]=1;else if(i)work42(w+i);}
 work42(w);for(int i=1;i<views;i++)if(start[i])pthread_join(th[i],NULL);
 int ok=1;for(int i=0;i<views;i++)if(!w[i].ok)ok=0;
 stats[0]=stats[1]=stats[2]=0;
 if(ok){
  // Rank rounds preserve original phase tie ordering; dedup globally to save work.
  Hyp*hs[TOTAL];int nr=0;
  for(int r=0;r<EACH;r++)for(int v=0;v<views;v++)if(r<w[v].nh){Hyp*h=w[v].h+r;int dup=0;for(int j=0;j<nr;j++)if(same(h,hs[j])){dup=1;break;}if(!dup)hs[nr++]=h;}
  int*map=calloc(V,sizeof(int));int*ids=malloc(V*sizeof(int));if(!map||!ids)ok=0;
  if(ok){
   int count=1;ids[0]=0;
   for(int i=0;i<nr;i++){hs[i]->score=0;for(int j=0;j<hs[i]->n;j++){int id=hs[i]->ids[j];if(id&&!map[id]){map[id]=count;ids[count++]=id;}}}
   for(int v=0;v<views&&ok;v++){
    float*tab=malloc((size_t)w[v].n*count*sizeof(float));if(!tab){ok=0;break;}
    for(int i=0;i<w[v].n;i++)for(int j=0;j<count;j++)tab[(size_t)i*count+j]=phase_logit(&m->visual,w[v].f+(size_t)i*D,ids[j]);
    for(int i=0;i<nr;i++){double s=cached_score(tab,count,map,w[v].n,hs[i]);hs[i]->score+=s;if(verify){double t=seq_score(&m->visual,w[v].f,w[v].n,hs[i]->ids,hs[i]->n);if(s!=t)stats[2]++;}}
    free(tab);
   }
   stats[0]=nr;stats[1]=count;
   if(ok){
    int base=0;double bs=-INFINITY;for(int i=0;i<nr;i++)if(allowed(hs[i]->rank,0)&&hs[i]->score>bs){bs=hs[i]->score;base=i;}
    // Combined log score, optional per-character length prior for experiments;
    // score difference is not a calibrated probability or confidence.
    const double weights[VARIANTS]={0,0,0,0,.25,.5,1.,2.};
    for(int k=0;k<VARIANTS;k++){
     int best=base;double mx=bs+weights[k]*views*hs[base]->n;
     for(int i=0;i<nr;i++)if(allowed(hs[i]->rank,k)){double s=hs[i]->score+weights[k]*views*hs[i]->n;if(s>mx){mx=s;best=i;}}
     lens[k]=hs[best]->n;memcpy(out+(size_t)cap*k,hs[best]->ids,(size_t)lens[k]*sizeof(int));
     margins[k]=(mx-(bs+weights[k]*views*hs[base]->n))/views;
    }
   }
  }
  free(map);free(ids);
 }
 for(int i=0;i<views;i++)clear(w[i].a);return ok?0:-1;
}
