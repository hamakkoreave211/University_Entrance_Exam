// Same V49 decoder and corrections, plus read-only image-derived evidence.
int neko_v53_decode_engine(void*engine,void*bank,const float*x,int width,int active,int*out,int cap,int workers,double*score){
 if(!bank||!out||cap<1||cap>FRAME_MAX||!score)return -1;
 int local[9*FRAME_MAX]={0};LocalAudit audit={bank,local,0,.25,.5,0.,0,1,1,NULL,NULL,1};
 int cand[MAXH*FRAME_MAX],lens[MAXH];double meta[MAXH*5],info[4];
 int n=candidates_impl(engine,x,width,active,cand,cap,workers,1,INFINITY,lens,meta,info,&audit);
 if(n<1)return -1;int i=neko_v44_choose(lens,meta,n,(int)info[3],.25,.5,0.,0,1);
 if(i<0)return -1;memcpy(out,cand+(size_t)i*cap,(size_t)lens[i]*sizeof(int));
 neko_v47_refine(engine,bank,x,width,active,out,lens[i]);
 for(int j=0;j<lens[i];j++){int*r=local+9*j;if(r[4]&&r[0]!=out[j]&&r[1]==INT32_MAX&&r[2]<=60&&r[3]-r[2]>=6&&r[8]>=-1500)out[j]=r[0];}
 score[0]=info[1];score[1]=meta[5*i];score[2]=meta[5*i+1];score[3]=info[0];score[4]=(meta[5*i+2]+meta[5*i+3]+meta[5*i+4])/(3*info[3]);score[5]=active;
 return lens[i];
}
