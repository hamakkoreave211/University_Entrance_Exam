// Local symbol classifier input: unchanged phase-zero embeddings + 6x6
// ink density and four relative geometry values. All positions come from
// CTC alignment, not from reference text (except the explicit training API).
enum {SYM_D=160,SYM_N=128};
static int sym_ink(const float*x,int w,int y,int i){
 size_t k=(size_t)y*w+i;return (x[k]+x[(size_t)48*w+k]+x[(size_t)96*w+k])*(1.0f/3.0f)<.2f;
}
static void sym_bounds(const float*x,int w,int left,int right,int*l,int*r,int*t,int*b,int*ink){
 *l=right;*r=left-1;*t=48;*b=-1;*ink=0;
 for(int y=0;y<48;y++)for(int j=left;j<right;j++)if(sym_ink(x,w,y,j)){if(j<*l)*l=j;if(j>*r)*r=j;if(y<*t)*t=y;if(y>*b)*b=y;(*ink)++;}
}
static int sym_geom(const float*x,int w,int active,int left,int right,int gt,int gb,float*out){
 if(left<0)left=0;if(right>active)right=active;if(right-left<2||right-left>100)return 0;
 int start=left,end=right;
 for(int side=0;side<2;side++){
  int v=side?right:left;if(v==0||v==active)continue;int best=INT32_MAX,z=v;
  for(int i=v-3;i<=v+3;i++)if(i>0&&i<active){
   int a=0;for(int y=0;y<48;y++)a+=sym_ink(x,w,y,i)+sym_ink(x,w,y,i-1);
   int score=4*a+abs(i-v);if(score<best){z=i;best=score;}
  }
  if(side)end=z;else start=z;
 }
 if(end<=start)return 0;int l,r,t,b,ink;sym_bounds(x,w,start,end,&l,&r,&t,&b,&ink);
 int gw=r-l+1,gh=b-t+1,h=gb-gt+1;if(ink<2||gw<1||gh<2||h<4)return 0;
 for(int gy=0;gy<6;gy++)for(int gx=0;gx<6;gx++){
  int top=gy*gh,bot=(gy+1)*gh,lo=gx*gw,hi=(gx+1)*gw,sum=0;
  for(int y=top/6;y<(bot+5)/6;y++){
   int yp=(y+1)*6<bot?(y+1)*6:bot,ym=y*6>top?y*6:top;
   for(int i=lo/6;i<(hi+5)/6;i++){
    int xp=(i+1)*6<hi?(i+1)*6:hi,xm=i*6>lo?i*6:lo;
    if(sym_ink(x,w,t+y,l+i))sum+=(yp-ym)*(xp-xm);
   }
  }
  out[gy*6+gx]=(float)sum/(gw*gh);
 }
 out[36]=(float)gw/h;out[37]=(float)gh/h;out[38]=(float)(t-gt)/h;out[39]=(float)(b-gt)/h;return 1;
}
static int sym_space(Hybrid*m,int id){return !strcmp(m->visual[0].labels[id]," ");}
static void symbol_collect(Hybrid*m,const Work*w,const float*x,int width,int active,const int*ids,int n,float*out,uint8_t*valid){
 if(n<2||n>SYM_N||!w->f[0]||!w->f[1])return;
 int center[SYM_N];if(!frame_centers(m,w,ids,n,center))return;
 int gl,gr,gt,gb,ink;sym_bounds(x,width,0,active,&gl,&gr,&gt,&gb,&ink);if(ink<4)return;
 for(int i=0;i<n;i++){
  if(sym_space(m,ids[i]))continue;
  int p=i-1,q=i+1;while(p>=0&&sym_space(m,ids[p]))p--;while(q<n&&sym_space(m,ids[q]))q++;
  int left=p>=0?(center[p]+center[i])/2:0,right=q<n?(center[i]+center[q])/2:active;
  float*z=out+(size_t)SYM_D*i;if(!sym_geom(x,width,active,left,right,gt,gb,z+120))continue;
  int f=center[i]/8;if(f>=w->n)f=w->n-1;if(f<0)f=0;
  const float*a=w->f[0]+(size_t)f*D,*b=w->f[1]+(size_t)f*D;
  for(int j=0;j<D;j++)z[j]=.5f*(a[j]+b[j]);valid[i]=1;
 }
}
// Training-only export uses the authored reference sequence to force alignment.
// No caller or app inference path ever calls this API with answer labels.
int neko_v49_train_tokens(void*engine,const float*x,int width,int active,const int*ids,int n,float*out,uint8_t*valid){
 if(!engine||!x||!ids||!out||!valid||width<8||width>MAX_W||width%8||active<1||active>width||n<2||n>SYM_N)return -1;
 for(int i=0;i<n;i++)if(ids[i]<=0||ids[i]>=V)return -1;
 memset(valid,0,(size_t)n);Hybrid*m=engine;Arena*a=arena();if(!a)return -1;
 if(setjmp(a->jump)){clear(a);return -1;}Work w={0};w.n=width/8;
 w.f[0]=features(a,m->visual,x,width);w.f[1]=features(a,m->visual+1,x,width);
 symbol_collect(m,&w,x,width,active,ids,n,out,valid);clear(a);return n;
}
// Development observer: decode the actual sequence and return per-token
// features from the same Work[0]. V48 geometry decisions remain unchanged.
int neko_v49_observe(void*engine,void*bank,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early,float*sym,uint8_t*valid){
 if(!early||!out||!sym||!valid||cap<1||cap>FRAME_MAX)return -1;
 int local[FRAME_MAX*9]={0};memset(valid,0,(size_t)cap);
 LocalAudit audit={bank,local,0,weight,length,vote,restrict_fused,guard,1,sym,valid};
 int cand[MAXH*FRAME_MAX],lens[MAXH];double meta[MAXH*5],info[4];
 int n=candidates_impl(engine,x,width,active,cand,cap,workers,fast,threshold,lens,meta,info,&audit);
 if(n<1)return -1;*early=(int)info[2];int i=*early?0:neko_v44_choose(lens,meta,n,(int)info[3],weight,length,vote,restrict_fused,guard);
 if(i<0)return -1;memcpy(out,cand+(size_t)i*cap,(size_t)lens[i]*sizeof(int));
 if(bank)neko_v47_refine(engine,bank,x,width,active,out,lens[i]);
 for(int j=0;j<lens[i];j++){int*r=local+9*j;if(r[4]&&r[0]!=out[j]&&r[1]==INT32_MAX&&r[2]<=60&&r[3]-r[2]>=6&&r[8]>=-1500)out[j]=r[0];}
 return lens[i];
}
