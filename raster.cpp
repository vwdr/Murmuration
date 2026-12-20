// Optional CPU depth buffer for projected triangles. Positive camera depth, pixels in RGB.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void triangles(unsigned char* rgb, float* depth, int w,int h,
                           const float* p,const unsigned char* colors,int count){
  for(int k=0;k<count;k++,p+=9,colors+=3){
    float x0=p[0],y0=p[1],x1=p[3],y1=p[4],x2=p[6],y2=p[7];
    if(p[2]<=0||p[5]<=0||p[8]<=0) continue;
    float det=(x1-x0)*(y2-y0)-(x2-x0)*(y1-y0);
    if(std::abs(det)<1e-7f)continue;
    int l=std::max(0,(int)std::floor(std::min({x0,x1,x2})));
    int r=std::min(w-1,(int)std::ceil(std::max({x0,x1,x2})));
    int t=std::max(0,(int)std::floor(std::min({y0,y1,y2})));
    int b=std::min(h-1,(int)std::ceil(std::max({y0,y1,y2})));
    for(int y=t;y<=b;y++)for(int x=l;x<=r;x++){
        float s=((x+.5f-x0)*(y2-y0)-(y+.5f-y0)*(x2-x0))/det;
        float u=((y+.5f-y0)*(x1-x0)-(x+.5f-x0)*(y1-y0))/det;
        if(s<0||u<0||s+u>1) continue;
        auto i=y*w+x;
        float iz=(1-s-u)/p[2]+s/p[5]+u/p[8];
        if(iz>depth[i]){
            depth[i]=iz;
            for(int j=0;j<3;j++)rgb[3*i+j]=colors[j];
        }
    }
  }
}
