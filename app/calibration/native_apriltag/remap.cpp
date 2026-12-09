// Optional fixed-point remap bridge. Same maps, INTER_LINEAR and constant border.
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <mutex>

extern "C" int gearvision_remap_abi(){ return 1; }

extern "C" int gearvision_remap_bgr(unsigned char* src,int width,int height,
                                    short* xy,unsigned short* frac,unsigned char* dst){
    try{
        // This OpenCV runtime is separate from Python's wheel; leave its pool unchanged.
        static std::once_flag configured;
        std::call_once(configured,[]{cv::setNumThreads(8);});
        cv::Mat image(height,width,CV_8UC3,src);
        cv::Mat map(height,width,CV_16SC2,xy),alpha(height,width,CV_16UC1,frac);
        cv::Mat output(height,width,CV_8UC3,dst);
        cv::remap(image,output,map,alpha,cv::INTER_LINEAR,cv::BORDER_CONSTANT);
        return 0;
    }catch(...){ return -1; }
}
