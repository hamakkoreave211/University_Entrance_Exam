// V48: CTC Viterbi forced alignment of the already-recognized sequence.
// Existing model features in Work[0] are reused; no second neural inference.
// Never use reference text. Return local geometric alternatives for audit.
extern int neko_glyph_local(void*,const float*,int,int,int,int,int,int*,int*);
extern int neko_glyph_has(void*,int);
extern int neko_v47_refine(void*,void*,const float*,int,int,int*,int);
static int kanji(const char*s){
 if(!s)return 0;const uint8_t*p=(const uint8_t*)s;uint32_t u;size_t len=strlen(s);
 if(len==3&&(p[0]&0xf0)==0xe0)u=((p[0]&15)<<12)|((p[1]&63)<<6)|(p[2]&63);
 else if(len==4&&(p[0]&0xf8)==0xf0)u=((p[0]&7)<<18)|((p[1]&63)<<12)|((p[2]&63)<<6)|(p[3]&63);
 else return 0;
 return (u>=0x3400&&u<=0x9fff)||(u>=0x20000&&u<=0x323af)||(u>=0xf900&&u<=0xfaff);
}
static int frame_centers(Hybrid*m,const Work*w,const int*ids,int n,int*centers){
 int frames=w->n,states=2*n+1;if(n<1||n>128||frames<n||frames>FRAME_MAX)return 0;
 uint8_t*trace=malloc((size_t)frames*states);float*prev=malloc((size_t)states*2*sizeof(float));if(!trace||!prev){free(trace);free(prev);return 0;}
 float*base=prev,*next=prev+states;int count[128]={0};for(int j=0;j<n;j++)centers[j]=0;
 for(int j=0;j<states;j++)prev[j]=-INFINITY;
 for(int t=0;t<frames;t++){
  const float*f=w->f[0]+(size_t)t*D,*g=w->f[1]+(size_t)t*D;float blank=.5f*(direct(m,f,0)+direct(m,g,0));
  for(int s=0;s<states;s++){
   int id=s%2?ids[s/2]:0;float score=id?.5f*(direct(m,f,id)+direct(m,g,id)):blank;
   if(!t){next[s]=s<2?score:-INFINITY;trace[s]=0;continue;}
   float v=prev[s];int step=0;if(s&&prev[s-1]>v){v=prev[s-1];step=1;}
   if(s>=2&&id&&id!=ids[s/2-1]&&prev[s-2]>v){v=prev[s-2];step=2;}
   next[s]=v+score;trace[(size_t)t*states+s]=(uint8_t)step;
  }
  float*tmp=prev;prev=next;next=tmp;
 }
 int state=prev[states-1]>prev[states-2]?states-1:states-2,ok=isfinite(prev[state]);
 for(int t=frames-1;ok&&t>=0;t--){
  if(state&1){int i=state/2;centers[i]+=8*t+4;count[i]++;}
  state-=trace[(size_t)t*states+state];
 }
 for(int i=0;i<n;i++){if(!count[i])ok=0;else centers[i]=(centers[i]+count[i]/2)/count[i];}
 free(base);free(trace);return ok;
}
static void aligned_inspect(Hybrid*m,const Work*w,const float*x,int width,int active,const int*ids,int n,LocalAudit*audit){
 if(!audit->bank||!audit->results||n<2||n>128)return;
 int cjk=0;for(int j=0;j<n;j++)cjk+=kanji(m->visual[0].labels[ids[j]]);
 if(!cjk)return;
 // V47 already handles homogeneous short lines. Keep that path unchanged.
 if(cjk==n&&n<=12)return;
 if(audit->unknown_only){int need=0;for(int j=0;j<n;j++)if(kanji(m->visual[0].labels[ids[j]])&&!neko_glyph_has(audit->bank,ids[j])){need=1;break;}if(!need)return;}
 int center[128];if(!frame_centers(m,w,ids,n,center))return;
 for(int i=0;i<n;i++){
  if(!kanji(m->visual[0].labels[ids[i]])||(audit->unknown_only&&neko_glyph_has(audit->bank,ids[i])))continue;
  int left=i?(center[i-1]+center[i])/2:0,right=i+1<n?(center[i]+center[i+1])/2:active;
  int out=ids[i],metrics[3];int*row=audit->results+9*i;row[5]=center[i];
  if(neko_glyph_local(audit->bank,x,width,active,left,right,ids[i],&out,metrics)!=1)continue;
  row[0]=out;row[1]=metrics[0];row[2]=metrics[1];row[3]=metrics[2];
  row[4]=1;row[6]=left;row[7]=right;
  if(out!=ids[i]){
   int f=center[i]/8;if(f>=w->n)f=w->n-1;if(f<0)f=0;
   const float*a=w->f[0]+(size_t)f*D,*b=w->f[1]+(size_t)f*D;
   float gain=.5f*(direct(m,a,out)-direct(m,a,ids[i])+direct(m,b,out)-direct(m,b,ids[i]));
   row[8]=(int)fmaxf(-100000,fminf(100000,100*gain)); // signed score difference x100
  }
 }
}
static int inspect48(void*engine,void*bank,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early,int*local,int unknown_only){
 if(!early||!out||!local||cap<1||cap>FRAME_MAX)return -1;
 memset(local,0,(size_t)cap*9*sizeof(int));
 LocalAudit audit={bank,local,0,weight,length,vote,restrict_fused,guard,unknown_only};
 int cand[MAXH*FRAME_MAX],lens[MAXH];double meta[MAXH*5],info[4];
 int n=candidates_impl(engine,x,width,active,cand,cap,workers,fast,threshold,lens,meta,info,&audit);
 if(n<1)return -1;*early=(int)info[2];int i=*early?0:neko_v44_choose(lens,meta,n,(int)info[3],weight,length,vote,restrict_fused,guard);
 if(i<0)return -1;memcpy(out,cand+(size_t)i*cap,(size_t)lens[i]*sizeof(int));
 if(bank)neko_v47_refine(engine,bank,x,width,active,out,lens[i]);return lens[i];
}

int neko_v48_inspect(void*engine,void*bank,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early,int*local){
 return inspect48(engine,bank,x,width,active,out,cap,workers,fast,threshold,weight,length,vote,restrict_fused,guard,early,local,0);
}
// Frozen unknown-only development alternative, no shape replacement of known
// classes in mixed text: best<=60, gap>=6, joint local score drop<=15.
int neko_v48_decode_engine(void*engine,void*bank,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early){
 if(!bank)return neko_v44_decode(engine,x,width,active,out,cap,workers,fast,threshold,weight,length,vote,restrict_fused,guard,early);
 int local[FRAME_MAX*9];int n=inspect48(engine,bank,x,width,active,out,cap,workers,fast,threshold,weight,length,vote,restrict_fused,guard,early,local,1);
 for(int i=0;i<n;i++){int*r=local+9*i;if(r[4]&&r[0]!=out[i]&&r[1]==INT32_MAX&&r[2]<=60&&r[3]-r[2]>=6&&r[8]>=-1500)out[i]=r[0];}
 return n;
}
