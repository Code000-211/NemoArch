#include "int8_head.h"
#include <cassert>
#include <vector>
using namespace nemo::gpu;
int main() {
    std::vector<uint16_t> src(2*head_cols);
    std::vector<uint8_t> dst(2*head_cols+2*sizeof(float));
    src[0]=0x3f80; src[1]=0xbf80; src[2]=0x3e80;
    auto pack=[&]{pack_head(reinterpret_cast<const uint8_t*>(src.data()),dst.data(),2);};
    pack();
    assert(dst[0]==127 && dst[1]==129 && dst[2]==32);
    float scales[2];
    std::memcpy(scales,dst.data()+2*head_cols,sizeof(scales));
    assert(scales[0]==1.f/127 && scales[1]==1.f);
    assert(std::all_of(dst.begin()+3,dst.begin()+2*head_cols,[](uint8_t b){return b==0;}));
    src.back()=0x7f80;
    try {pack(); assert(false);} catch(const std::runtime_error&) {}
}
