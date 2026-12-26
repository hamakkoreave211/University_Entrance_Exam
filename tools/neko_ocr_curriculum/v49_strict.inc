// Frozen development-only strict policy, group 11; no context substitution.
static const int op_ids[3]={11,1018,19};
static const int8_t op_q[3][160]={{-4,8,-3,2,-4,2,-2,2,3,-3,-10,-1,7,0,3,3,-3,-5,3,4,-3,7,-4,2,-3,5,3,0,-8,-2,6,3,-9,3,2,0,3,3,-3,-4,1,6,-4,2,2,1,6,-4,-1,-2,0,0,-2,-3,5,-6,-3,0,10,0,-2,3,-8,5,-6,1,-10,-2,-1,-4,4,3,3,-5,-3,-7,-1,-6,10,-3,-2,-2,0,-8,9,-1,-3,5,3,-4,3,-2,-3,-3,-6,6,-5,-2,-7,5,-2,-3,0,-3,1,1,2,5,3,5,1,-2,-2,7,6,2,-4,-5,2,1,-12,-11,6,-30,-14,-11,-35,-26,34,-34,-34,-42,56,42,26,27,41,46,42,31,17,35,33,45,-43,-33,-39,28,-42,-42,-13,-16,-23,10,-12,-11,-127,0,38,33},{1,0,3,-1,1,-1,-1,-1,0,1,9,0,-3,2,-5,-4,1,3,-4,-2,1,-3,2,-1,-1,-3,0,0,4,-1,-7,-6,5,-2,1,3,-3,-2,-1,5,1,-3,5,-3,-1,0,-3,2,-1,0,1,-3,0,3,-2,3,2,-2,-5,-1,0,0,7,-2,4,0,9,2,-1,1,0,-1,-2,2,1,6,0,5,-9,4,-3,3,-2,4,-6,0,0,-4,-6,-1,-1,2,1,2,4,-3,5,0,5,0,2,-2,2,0,0,-1,2,-7,-3,-2,2,1,1,-3,-4,0,2,2,-3,1,-15,-15,-45,-6,-13,-16,18,10,-32,51,15,20,6,8,8,12,18,18,20,21,20,3,20,13,22,15,44,-24,18,19,-15,-10,-19,-43,-14,-16,127,55,-118,50},{3,-7,-1,0,2,-1,3,-1,-2,1,-2,1,-4,-3,4,3,1,1,3,-1,1,-2,0,-1,4,-1,-3,0,3,3,3,6,2,1,-3,-3,1,-1,4,-3,-2,-2,-3,2,-1,-1,-2,1,2,2,-1,3,1,0,-2,2,0,2,-3,1,2,-3,-2,-2,0,-1,-2,0,2,3,-4,-2,0,2,2,-1,1,-1,2,-3,7,-2,3,2,-1,2,3,1,6,5,-2,0,2,0,0,-1,-2,1,0,-5,-1,6,-3,2,-2,0,-5,4,1,-2,-3,0,1,-3,0,-2,1,2,2,-3,34,32,56,39,32,33,10,13,11,-37,15,15,-65,-55,-37,-45,-66,-72,-71,-61,-46,-40,-63,-64,12,12,-22,5,17,17,34,30,50,49,32,33,-48,-78,127,-104}};
static const float op_scale[3]={0x1.a1e98e0000000p-8f,0x1.1f35ee0000000p-7f,0x1.9a11a40000000p-8f};
static const float op_bias[3]={0x1.20cbe00000000p+0f,-0x1.7b371c0000000p+0f,0x1.69acf40000000p-2f};
static int op_marker(int id){switch(id){case 19:case 110:case 111:case 117:case 147:case 637:case 716:case 717:case 718:case 719:case 720:case 721:case 722:case 723:case 724:case 729:case 730:case 731:case 732:case 733:case 734:case 735:case 736:case 737:case 738:case 823:case 945:case 951:case 955:case 963:case 965:case 1018:case 1022:case 1023:return 1;default:return 0;}}

static void symbol_strict(Hybrid*m,const Work*w,const float*x,int width,int active,int*ids,int n){
 if(n<2||n>SYM_N||!w->f[0]||!w->f[1])return;
 int mark=0,target=0;for(int i=0;i<n;i++){mark|=op_marker(ids[i]);for(int k=0;k<3;k++)target|=ids[i]==op_ids[k];}
 if(!mark||!target)return;
 int center[SYM_N];if(!frame_centers(m,w,ids,n,center))return;
 int gl,gr,gt,gb,ink;sym_bounds(x,width,0,active,&gl,&gr,&gt,&gb,&ink);if(ink<4)return;
 for(int i=0;i<n;i++){
  int old=-1;for(int k=0;k<3;k++)if(ids[i]==op_ids[k])old=k;if(old<0)continue;
  int p=i-1,q=i+1;while(p>=0&&sym_space(m,ids[p]))p--;while(q<n&&sym_space(m,ids[q]))q++;
  int left=p>=0?(center[p]+center[i])/2:0,right=q<n?(center[i]+center[q])/2:active;
  float z[160];if(!sym_geom(x,width,active,left,right,gt,gb,z+120))continue;
  int fi=center[i]/8;if(fi>=w->n)fi=w->n-1;if(fi<0)fi=0;
  const float*a=w->f[0]+(size_t)fi*D,*b=w->f[1]+(size_t)fi*D;
  for(int j=0;j<D;j++)z[j]=.5f*(a[j]+b[j]);
  float sc[3];int best=0;for(int k=0;k<3;k++){float s=0;for(int j=0;j<160;j++)s+=(float)op_q[k][j]*z[j];sc[k]=s*op_scale[k]+op_bias[k];if(sc[k]>sc[best])best=k;}
  float second=-INFINITY;for(int k=0;k<3;k++)if(k!=best&&sc[k]>second)second=sc[k];
  if(best!=old&&sc[best]-sc[old]>=4.0f&&sc[best]-second>=4.0f)ids[i]=op_ids[best];
 }
}
int neko_v49_decode_engine(void*engine,void*bank,const float*x,int width,int active,int*out,int cap,int workers,int fast,double threshold,double weight,double length,double vote,int restrict_fused,int guard,int*early){
 if(!bank)return neko_v44_decode(engine,x,width,active,out,cap,workers,fast,threshold,weight,length,vote,restrict_fused,guard,early);
 if(!early||!out||cap<1||cap>FRAME_MAX)return -1;
 int local[9*FRAME_MAX]={0};LocalAudit audit={bank,local,0,weight,length,vote,restrict_fused,guard,1,NULL,NULL,1};
 int cand[MAXH*FRAME_MAX],lens[MAXH];double meta[MAXH*5],info[4];
 int n=candidates_impl(engine,x,width,active,cand,cap,workers,fast,threshold,lens,meta,info,&audit);
 if(n<1)return -1;*early=(int)info[2];int i=*early?0:neko_v44_choose(lens,meta,n,(int)info[3],weight,length,vote,restrict_fused,guard);
 if(i<0)return -1;memcpy(out,cand+(size_t)i*cap,(size_t)lens[i]*sizeof(int));
 if(bank)neko_v47_refine(engine,bank,x,width,active,out,lens[i]);
 for(int j=0;j<lens[i];j++){int*r=local+9*j;if(r[4]&&r[0]!=out[j]&&r[1]==INT32_MAX&&r[2]<=60&&r[3]-r[2]>=6&&r[8]>=-1500)out[j]=r[0];}
 return lens[i];
}
