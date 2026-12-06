#include "application.hpp"
#include "graphics_internal.hpp"

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <imgui.h>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <vector>

namespace application {
namespace {

constexpr float PI = 3.14159265358979323846f;
constexpr uint32_t OBJECTS = 2; 
constexpr uint32_t SHADOW_SIZE = 2048;

struct Mat4 { float m[16]{}; };
struct Vec3 { float x, y, z; };
struct alignas(16) Vec4 { float x, y, z, w; };
struct Vertex {
    float position[3];
    float normal[3];
    float uv[2];
};

struct alignas(16) UniformData {
    Mat4 model;
    Mat4 view;
    Mat4 projection;
    Mat4 light_view_projection;
    Vec4 camera_position;
    Vec4 light_direction;
    Vec4 light_color_intensity;
    Vec4 ambient_color_intensity;
    Vec4 albedo;
    Vec4 specular_color_shininess;
};
static_assert(sizeof(UniformData) % 16 == 0);

struct AppState {
    float object_position[3]{0.0f, 0.0f, 0.0f};
    float object_rotation[3]{20.0f, 30.0f, 0.0f};
    float object_scale[3]{1.0f, 1.0f, 1.0f};
    float camera_position[3]{0.0f, 2.0f, 8.0f};
    float camera_yaw = -90.0f;
    float camera_pitch = -15.0f;
    float fov = 45.0f;
    float light_direction[3]{-0.6f, -1.0f, -0.45f};
    float light_color[3]{1.0f, 0.97f, 0.88f};
    float light_intensity = 1.6f;
    float ambient_color[3]{1.0f, 1.0f, 1.0f};
    float ambient_intensity = 0.3f;
    float albedo[3]{1.0f, 1.0f, 1.0f};
    float specular_color[3]{0.55f, 0.55f, 0.55f};
    float shininess = 32.0f;
#ifdef LAB4_SHADOWS
    float shadow_area = 7.0f;
    float shadow_bias = 1.5f;
#endif
} state;

VkCommandPool upload_pool = VK_NULL_HANDLE;
VkBuffer vertex_buffer = VK_NULL_HANDLE, index_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_alloc = VK_NULL_HANDLE, index_alloc = VK_NULL_HANDLE;
VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_alloc = VK_NULL_HANDLE;
void* uniform_mapped = nullptr;
VkDeviceSize uniform_stride = 0;
VkDescriptorSetLayout descriptor_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline scene_pipeline = VK_NULL_HANDLE;
VkImage texture = VK_NULL_HANDLE;
VmaAllocation texture_alloc = VK_NULL_HANDLE;
VkImageView texture_view = VK_NULL_HANDLE;
VkSampler texture_sampler = VK_NULL_HANDLE;
#ifdef LAB4_SHADOWS
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_alloc = VK_NULL_HANDLE;
VkImageView shadow_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkFormat shadow_format = VK_FORMAT_UNDEFINED;
bool shadow_has_layout = false;
PFN_vkCmdBeginRenderingKHR cmd_begin_rendering = nullptr;
PFN_vkCmdEndRenderingKHR cmd_end_rendering = nullptr;
#endif

Vec3 sub(Vec3 a, Vec3 b) { return {a.x-b.x,a.y-b.y,a.z-b.z}; }
Vec3 cross(Vec3 a, Vec3 b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
float dot(Vec3 a, Vec3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
Vec3 normal(Vec3 v) { float l=std::sqrt(dot(v,v)); return l>1e-6f ? Vec3{v.x/l,v.y/l,v.z/l} : Vec3{0,-1,0}; }
Mat4 identity() { Mat4 r{};r.m[0]=r.m[5]=r.m[10]=r.m[15]=1;return r; }
Mat4 mul(const Mat4& a,const Mat4& b) {
    Mat4 r{};
    for(int c=0;c<4;c++)for(int row=0;row<4;row++)for(int k=0;k<4;k++)
        r.m[c*4+row]+=a.m[k*4+row]*b.m[c*4+k];
    return r;
}
Mat4 translation(float x,float y,float z) { auto r=identity();r.m[12]=x;r.m[13]=y;r.m[14]=z;return r; }
Mat4 scale(float x,float y,float z) { Mat4 r{};r.m[0]=x;r.m[5]=y;r.m[10]=z;r.m[15]=1;return r; }
Mat4 rotX(float a) {auto r=identity();float c=cos(a),s=sin(a);r.m[5]=c;r.m[6]=s;r.m[9]=-s;r.m[10]=c;return r;}
Mat4 rotY(float a) {auto r=identity();float c=cos(a),s=sin(a);r.m[0]=c;r.m[2]=-s;r.m[8]=s;r.m[10]=c;return r;}
Mat4 rotZ(float a) {auto r=identity();float c=cos(a),s=sin(a);r.m[0]=c;r.m[1]=s;r.m[4]=-s;r.m[5]=c;return r;}
Mat4 perspective(float fov,float aspect,float nearZ,float farZ) {
    Mat4 r{};float f=1.0f/std::tan(fov*0.5f);
    r.m[0]=f/aspect;r.m[5]=-f; 
    r.m[10]=farZ/(nearZ-farZ);r.m[11]=-1;r.m[14]=(farZ*nearZ)/(nearZ-farZ);
    return r;
}
Mat4 lookAt(Vec3 eye,Vec3 target,Vec3 up) {
    Vec3 forward=normal(sub(target,eye));Vec3 right=normal(cross(forward,up));
    Vec3 cameraUp=cross(right,forward);auto r=identity();
    r.m[0]=right.x;r.m[1]=cameraUp.x;r.m[2]=-forward.x;
    r.m[4]=right.y;r.m[5]=cameraUp.y;r.m[6]=-forward.y;
    r.m[8]=right.z;r.m[9]=cameraUp.z;r.m[10]=-forward.z;
    r.m[12]=-dot(right,eye);r.m[13]=-dot(cameraUp,eye);r.m[14]=dot(forward,eye);
    return r;
}
#ifdef LAB4_SHADOWS
Mat4 orthographic(float left,float right,float bottom,float top,float nearZ,float farZ) {
    Mat4 r=identity();
    r.m[0]=2/(right-left);
    r.m[5]=-2/(top-bottom); 
    r.m[10]=-1/(farZ-nearZ);
    r.m[12]=-(right+left)/(right-left);
    r.m[13]=(top+bottom)/(top-bottom);
    r.m[14]=-nearZ/(farZ-nearZ);
    return r;
}
Mat4 lightMatrix() {
    Vec3 dir=normal({state.light_direction[0],state.light_direction[1],state.light_direction[2]});
    Vec3 eye={-dir.x*12.0f,-dir.y*12.0f,-dir.z*12.0f};
    float a=state.shadow_area;
    return mul(orthographic(-a,a,-a,a,0.1f,40.0f),lookAt(eye,{0,-1.1f,0},{0,1,0}));
}
#endif
Mat4 modelMatrix() {
    float x=state.object_rotation[0]*PI/180.0f;
    float y=state.object_rotation[1]*PI/180.0f;
    float z=state.object_rotation[2]*PI/180.0f;
    return mul(translation(state.object_position[0],state.object_position[1],state.object_position[2]),
       mul(rotZ(z),mul(rotY(y),mul(rotX(x),scale(state.object_scale[0],state.object_scale[1],state.object_scale[2])))));
}
Mat4 cameraMatrix() {
    float yaw=state.camera_yaw*PI/180.0f,pitch=state.camera_pitch*PI/180.0f;
    Vec3 eye{state.camera_position[0],state.camera_position[1],state.camera_position[2]};
    Vec3 forward=normal({cos(yaw)*cos(pitch),sin(pitch),sin(yaw)*cos(pitch)});
    return lookAt(eye,{eye.x+forward.x,eye.y+forward.y,eye.z+forward.z},{0,1,0});
}

std::vector<char> readShader(const char* path) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f){std::cerr<<"Shader not found: "<<path<<'\n';return {};}
    auto len=f.tellg();if(len<=0)return {};
    std::vector<char> bytes(static_cast<size_t>(len));f.seekg(0);f.read(bytes.data(),len);
    return f?bytes:std::vector<char>{};
}
VkShaderModule shaderModule(const char* file) {
    auto& ctx=graphics::internal::context;auto code=readShader(file);
    if(code.empty())return VK_NULL_HANDLE;
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize=code.size();ci.pCode=reinterpret_cast<const uint32_t*>(code.data());
    VkShaderModule shader=VK_NULL_HANDLE;
    if(vkCreateShaderModule(ctx.device,&ci,nullptr,&shader)!=VK_SUCCESS)return VK_NULL_HANDLE;
    return shader;
}

bool makeBuffer(VkDeviceSize size,VkBufferUsageFlags usage,bool host,VkBuffer& buffer,VmaAllocation& allocation) {
    auto& ctx=graphics::internal::context;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size=size;bi.usage=usage;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};
    ai.usage=host?VMA_MEMORY_USAGE_AUTO_PREFER_HOST:VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if(host)ai.flags=VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
    return vmaCreateBuffer(ctx.allocator,&bi,&ai,&buffer,&allocation,nullptr)==VK_SUCCESS;
}
bool uploadHost(VmaAllocation allocation,const void* data,VkDeviceSize size) {
    auto& ctx=graphics::internal::context;void* ptr=nullptr;
    if(vmaMapMemory(ctx.allocator,allocation,&ptr)!=VK_SUCCESS)return false;
    std::memcpy(ptr,data,static_cast<size_t>(size));
    vmaFlushAllocation(ctx.allocator,allocation,0,size);
    vmaUnmapMemory(ctx.allocator,allocation);return true;
}
VkCommandBuffer beginUpload() {
    auto& ctx=graphics::internal::context;
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool=upload_pool;ai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ai.commandBufferCount=1;
    VkCommandBuffer cmd=VK_NULL_HANDLE;
    if(vkAllocateCommandBuffers(ctx.device,&ai,&cmd)!=VK_SUCCESS)return VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if(vkBeginCommandBuffer(cmd,&bi)!=VK_SUCCESS){vkFreeCommandBuffers(ctx.device,upload_pool,1,&cmd);return VK_NULL_HANDLE;}
    return cmd;
}
bool endUpload(VkCommandBuffer cmd) {
    auto& ctx=graphics::internal::context;
    if(vkEndCommandBuffer(cmd)!=VK_SUCCESS)return false;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};si.commandBufferCount=1;si.pCommandBuffers=&cmd;
    bool ok=vkQueueSubmit(ctx.graphics_queue,1,&si,VK_NULL_HANDLE)==VK_SUCCESS;
    if(ok)ok=vkQueueWaitIdle(ctx.graphics_queue)==VK_SUCCESS;
    vkFreeCommandBuffers(ctx.device,upload_pool,1,&cmd);
    return ok;
}
bool makeDeviceBuffer(const void* data,VkDeviceSize bytes,VkBufferUsageFlags usage,VkBuffer& buffer,VmaAllocation& alloc) {
    auto& ctx=graphics::internal::context;
    VkBuffer staging=VK_NULL_HANDLE;VmaAllocation stagingAlloc=VK_NULL_HANDLE;
    if(!makeBuffer(bytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true,staging,stagingAlloc))return false;
    if(!uploadHost(stagingAlloc,data,bytes)){
        vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);return false;
    }
    if(!makeBuffer(bytes,usage|VK_BUFFER_USAGE_TRANSFER_DST_BIT,false,buffer,alloc)){
        vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);return false;
    }
    VkCommandBuffer cmd=beginUpload();if(cmd==VK_NULL_HANDLE)return false;
    VkBufferCopy region{};region.size=bytes;
    vkCmdCopyBuffer(cmd,staging,buffer,1,&region);
    bool ok=endUpload(cmd);
    vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);return ok;
}

bool createGeometry() {
    constexpr float w=1,h=1.5f,d=0.5f;
    std::vector<Vertex> vertices;
    vertices.reserve(28);
    const Vec3 corners[6][4] = {
        {{-w,-h,d},{w,-h,d},{w,h,d},{-w,h,d}},
        {{w,-h,-d},{-w,-h,-d},{-w,h,-d},{w,h,-d}},
        {{-w,-h,-d},{-w,-h,d},{-w,h,d},{-w,h,-d}},
        {{w,-h,d},{w,-h,-d},{w,h,-d},{w,h,d}},
        {{-w,h,d},{w,h,d},{w,h,-d},{-w,h,-d}},
        {{-w,-h,-d},{w,-h,-d},{w,-h,d},{-w,-h,d}}
    };
    const float uv[4][2]={{0,1},{1,1},{1,0},{0,0}};
    for (auto& face: corners) {
        Vec3 n=normal(cross(sub(face[1],face[0]),sub(face[2],face[0])));
        for(int i=0;i<4;i++) vertices.push_back({{face[i].x,face[i].y,face[i].z},{n.x,n.y,n.z},{uv[i][0],uv[i][1]}});
    }
   
    constexpr float floorY=-2.3f,size=5.0f;
    vertices.push_back({{-size,floorY,-size},{0,1,0},{0,0}});
    vertices.push_back({{-size,floorY,size},{0,1,0},{0,4}});
    vertices.push_back({{size,floorY,size},{0,1,0},{4,4}});
    vertices.push_back({{size,floorY,-size},{0,1,0},{4,0}});
    std::vector<uint16_t> indices;
    for(uint16_t face=0;face<6;face++){
        uint16_t o=face*4;
        indices.insert(indices.end(),{o,uint16_t(o+1),uint16_t(o+2),uint16_t(o+2),uint16_t(o+3),o});
    }
    indices.insert(indices.end(),{24,25,26,26,27,24});
    return makeDeviceBuffer(vertices.data(),vertices.size()*sizeof(Vertex),VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,vertex_buffer,vertex_alloc)
        && makeDeviceBuffer(indices.data(),indices.size()*sizeof(uint16_t),VK_BUFFER_USAGE_INDEX_BUFFER_BIT,index_buffer,index_alloc);
}

bool createUniform() {
    auto& ctx=graphics::internal::context;
    VkPhysicalDeviceProperties p{};vkGetPhysicalDeviceProperties(ctx.physical_device,&p);
    const VkDeviceSize alignment=std::max<VkDeviceSize>(p.limits.minUniformBufferOffsetAlignment,16);
    uniform_stride=(sizeof(UniformData)+alignment-1)/alignment*alignment;
    if(uniform_stride*OBJECTS>std::numeric_limits<uint32_t>::max())return false;
    if(!makeBuffer(uniform_stride*OBJECTS,VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,true,uniform_buffer,uniform_alloc))return false;
    return vmaMapMemory(ctx.allocator,uniform_alloc,&uniform_mapped)==VK_SUCCESS;
}

void imageBarrier(VkCommandBuffer cmd,VkImage image,VkImageAspectFlags aspect,
                  VkImageLayout oldLayout,VkImageLayout newLayout,
                  VkAccessFlags srcAccess,VkAccessFlags dstAccess,
                  VkPipelineStageFlags srcStage,VkPipelineStageFlags dstStage) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.oldLayout=oldLayout;b.newLayout=newLayout;
    b.srcQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;b.dstQueueFamilyIndex=VK_QUEUE_FAMILY_IGNORED;
    b.image=image;b.subresourceRange={aspect,0,1,0,1};
    b.srcAccessMask=srcAccess;b.dstAccessMask=dstAccess;
    vkCmdPipelineBarrier(cmd,srcStage,dstStage,0,0,nullptr,0,nullptr,1,&b);
}

bool createTexture() {
    auto& ctx=graphics::internal::context;
    int width=0,height=0,components=0;
    stbi_uc* pixels=stbi_load("assets/bricks.png",&width,&height,&components,STBI_rgb_alpha);
    if(!pixels||width<=0||height<=0){std::cerr<<"Cannot read assets/bricks.png: "<<stbi_failure_reason()<<'\n';stbi_image_free(pixels);return false;}
    VkDeviceSize bytes=VkDeviceSize(width)*height*4;
    VkBuffer staging=VK_NULL_HANDLE;VmaAllocation stagingAlloc=VK_NULL_HANDLE;
    if(!makeBuffer(bytes,VK_BUFFER_USAGE_TRANSFER_SRC_BIT,true,staging,stagingAlloc)){
        stbi_image_free(pixels);return false;
    }
    bool copied=uploadHost(stagingAlloc,pixels,bytes);
    stbi_image_free(pixels);
    if(!copied){vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);return false;}
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType=VK_IMAGE_TYPE_2D;info.format=VK_FORMAT_R8G8B8A8_SRGB;
    info.extent={uint32_t(width),uint32_t(height),1};info.mipLevels=1;info.arrayLayers=1;
    info.samples=VK_SAMPLE_COUNT_1_BIT;info.tiling=VK_IMAGE_TILING_OPTIMAL;
    info.usage=VK_IMAGE_USAGE_TRANSFER_DST_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;
    info.sharingMode=VK_SHARING_MODE_EXCLUSIVE;info.initialLayout=VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo allocInfo{};allocInfo.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if(vmaCreateImage(ctx.allocator,&info,&allocInfo,&texture,&texture_alloc,nullptr)!=VK_SUCCESS){
        vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);return false;
    }
    VkCommandBuffer cmd=beginUpload();if(cmd==VK_NULL_HANDLE)return false;
    imageBarrier(cmd,texture,VK_IMAGE_ASPECT_COLOR_BIT,VK_IMAGE_LAYOUT_UNDEFINED,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         0,VK_ACCESS_TRANSFER_WRITE_BIT,VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy{};copy.imageSubresource={VK_IMAGE_ASPECT_COLOR_BIT,0,0,1};
    copy.imageExtent={uint32_t(width),uint32_t(height),1};
    vkCmdCopyBufferToImage(cmd,staging,texture,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,1,&copy);
    imageBarrier(cmd,texture,VK_IMAGE_ASPECT_COLOR_BIT,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
         VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    bool ok=endUpload(cmd);vmaDestroyBuffer(ctx.allocator,staging,stagingAlloc);
    if(!ok)return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image=texture;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;vi.format=info.format;
    vi.subresourceRange={VK_IMAGE_ASPECT_COLOR_BIT,0,1,0,1};
    if(vkCreateImageView(ctx.device,&vi,nullptr,&texture_view)!=VK_SUCCESS)return false;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter=VK_FILTER_LINEAR;si.minFilter=VK_FILTER_LINEAR;
    si.mipmapMode=VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU=si.addressModeV=si.addressModeW=VK_SAMPLER_ADDRESS_MODE_REPEAT;
    si.maxLod=0.0f;
    return vkCreateSampler(ctx.device,&si,nullptr,&texture_sampler)==VK_SUCCESS;
}

#ifdef LAB4_SHADOWS
bool createShadowImage() {
    auto& ctx=graphics::internal::context;
    const VkFormat formats[]={VK_FORMAT_D32_SFLOAT,VK_FORMAT_D16_UNORM};
    for(VkFormat fmt:formats){
        VkFormatProperties p{};vkGetPhysicalDeviceFormatProperties(ctx.physical_device,fmt,&p);
        const VkFormatFeatureFlags need=VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT|VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        if((p.optimalTilingFeatures&need)==need){shadow_format=fmt;break;}
    }
    if(shadow_format==VK_FORMAT_UNDEFINED){std::cerr<<"No sampleable depth format\n";return false;}
    VkImageCreateInfo ii{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType=VK_IMAGE_TYPE_2D;ii.format=shadow_format;ii.extent={SHADOW_SIZE,SHADOW_SIZE,1};
    ii.mipLevels=1;ii.arrayLayers=1;ii.samples=VK_SAMPLE_COUNT_1_BIT;
    ii.tiling=VK_IMAGE_TILING_OPTIMAL;
    ii.usage=VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT|VK_IMAGE_USAGE_SAMPLED_BIT;
    ii.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo ai{};ai.usage=VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if(vmaCreateImage(ctx.allocator,&ii,&ai,&shadow_image,&shadow_alloc,nullptr)!=VK_SUCCESS)return false;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image=shadow_image;vi.viewType=VK_IMAGE_VIEW_TYPE_2D;vi.format=shadow_format;
    vi.subresourceRange={VK_IMAGE_ASPECT_DEPTH_BIT,0,1,0,1};
    if(vkCreateImageView(ctx.device,&vi,nullptr,&shadow_view)!=VK_SUCCESS)return false;
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter=VK_FILTER_LINEAR;si.minFilter=VK_FILTER_LINEAR;
    si.mipmapMode=VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU=si.addressModeV=si.addressModeW=VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    si.compareEnable=VK_TRUE;si.compareOp=VK_COMPARE_OP_LESS; // задание: сравнение глубины "меньше"
    si.minLod=0;si.maxLod=0;
    return vkCreateSampler(ctx.device,&si,nullptr,&shadow_sampler)==VK_SUCCESS;
}
#endif

bool createDescriptors() {
    auto& ctx=graphics::internal::context;
#ifdef LAB4_SHADOWS
    std::array<VkDescriptorSetLayoutBinding,3> bindings{};
#else
    std::array<VkDescriptorSetLayoutBinding,2> bindings{};
#endif
    bindings[0]={0,VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1,VK_SHADER_STAGE_VERTEX_BIT|VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
    bindings[1]={1,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
#ifdef LAB4_SHADOWS
    bindings[2]={2,VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1,VK_SHADER_STAGE_FRAGMENT_BIT,nullptr};
#endif
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount=uint32_t(bindings.size());li.pBindings=bindings.data();
    if(vkCreateDescriptorSetLayout(ctx.device,&li,nullptr,&descriptor_layout)!=VK_SUCCESS)return false;
#ifdef LAB4_SHADOWS
    std::array<VkDescriptorPoolSize,2> sizes{{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1},{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,2}}};
#else
    std::array<VkDescriptorPoolSize,2> sizes{{{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,1},{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,1}}};
#endif
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.poolSizeCount=uint32_t(sizes.size());pi.pPoolSizes=sizes.data();pi.maxSets=1;
    if(vkCreateDescriptorPool(ctx.device,&pi,nullptr,&descriptor_pool)!=VK_SUCCESS)return false;
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool=descriptor_pool;ai.descriptorSetCount=1;ai.pSetLayouts=&descriptor_layout;
    if(vkAllocateDescriptorSets(ctx.device,&ai,&descriptor_set)!=VK_SUCCESS)return false;
    VkDescriptorBufferInfo bi{uniform_buffer,0,sizeof(UniformData)};
    VkDescriptorImageInfo ti{texture_sampler,texture_view,VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
#ifdef LAB4_SHADOWS
    VkDescriptorImageInfo si{shadow_sampler,shadow_view,VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL};
    std::array<VkWriteDescriptorSet,3> writes{};
#else
    std::array<VkWriteDescriptorSet,2> writes{};
#endif
    writes[0].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet=descriptor_set;writes[0].dstBinding=0;
    writes[0].descriptorCount=1;writes[0].descriptorType=VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;writes[0].pBufferInfo=&bi;
    writes[1].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstSet=descriptor_set;writes[1].dstBinding=1;
    writes[1].descriptorCount=1;writes[1].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;writes[1].pImageInfo=&ti;
#ifdef LAB4_SHADOWS
    writes[2].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[2].dstSet=descriptor_set;writes[2].dstBinding=2;
    writes[2].descriptorCount=1;writes[2].descriptorType=VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;writes[2].pImageInfo=&si;
#endif
    vkUpdateDescriptorSets(ctx.device,uint32_t(writes.size()),writes.data(),0,nullptr);
    return true;
}

bool createPipelineLayout() {
    auto& ctx=graphics::internal::context;
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    li.setLayoutCount=1;li.pSetLayouts=&descriptor_layout;
    return vkCreatePipelineLayout(ctx.device,&li,nullptr,&pipeline_layout)==VK_SUCCESS;
}

bool createPipeline(bool forShadow) {
    auto& ctx=graphics::internal::context;
    VkShaderModule vertex=shaderModule(forShadow?"shaders/shadow.vert.spv":"shaders/cube.vert.spv");
    VkShaderModule fragment=forShadow?VK_NULL_HANDLE:shaderModule("shaders/cube.frag.spv");
    if(vertex==VK_NULL_HANDLE||(!forShadow&&fragment==VK_NULL_HANDLE)){
        if(vertex)vkDestroyShaderModule(ctx.device,vertex,nullptr);
        if(fragment)vkDestroyShaderModule(ctx.device,fragment,nullptr);
        return false;
    }
    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage=VK_SHADER_STAGE_VERTEX_BIT;stages[0].module=vertex;stages[0].pName="main";
    if(!forShadow){
        stages[1].sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage=VK_SHADER_STAGE_FRAGMENT_BIT;stages[1].module=fragment;stages[1].pName="main";
    }
    VkVertexInputBindingDescription binding{0,sizeof(Vertex),VK_VERTEX_INPUT_RATE_VERTEX};
    std::array<VkVertexInputAttributeDescription,3> attributes{{
        {0,0,VK_FORMAT_R32G32B32_SFLOAT,uint32_t(offsetof(Vertex,position))},
        {1,0,VK_FORMAT_R32G32B32_SFLOAT,uint32_t(offsetof(Vertex,normal))},
        {2,0,VK_FORMAT_R32G32_SFLOAT,uint32_t(offsetof(Vertex,uv))}
    }};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount=1;vi.pVertexBindingDescriptions=&binding;
    vi.vertexAttributeDescriptionCount=uint32_t(attributes.size());vi.pVertexAttributeDescriptions=attributes.data();
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology=VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vs{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vs.viewportCount=1;vs.scissorCount=1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode=VK_POLYGON_MODE_FILL;rs.cullMode=VK_CULL_MODE_NONE;
    rs.frontFace=VK_FRONT_FACE_COUNTER_CLOCKWISE;rs.lineWidth=1;
    rs.depthBiasEnable=forShadow?VK_TRUE:VK_FALSE;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples=VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable=VK_TRUE;ds.depthWriteEnable=VK_TRUE;ds.depthCompareOp=VK_COMPARE_OP_LESS;
    VkPipelineColorBlendAttachmentState attachment{};
    attachment.colorWriteMask=VK_COLOR_COMPONENT_R_BIT|VK_COLOR_COMPONENT_G_BIT|VK_COLOR_COMPONENT_B_BIT|VK_COLOR_COMPONENT_A_BIT;
VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount=forShadow?0:1;cb.pAttachments=forShadow?nullptr:&attachment;
    std::array<VkDynamicState,3> states{VK_DYNAMIC_STATE_VIEWPORT,VK_DYNAMIC_STATE_SCISSOR,VK_DYNAMIC_STATE_DEPTH_BIAS};
  VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount=forShadow?3:2;dyn.pDynamicStates=states.data();
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.stageCount=forShadow?1:2;ci.pStages=stages;ci.pVertexInputState=&vi;
    ci.pInputAssemblyState=&ia;ci.pViewportState=&vs;ci.pRasterizationState=&rs;
    ci.pMultisampleState=&ms;ci.pDepthStencilState=&ds;
    ci.pColorBlendState=&cb;ci.pDynamicState=&dyn;
    ci.layout=pipeline_layout;ci.renderPass=forShadow?VK_NULL_HANDLE:ctx.render_pass;
#ifdef LAB4_SHADOWS
    VkPipelineRenderingCreateInfoKHR rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO_KHR};
    if(forShadow){rendering.depthAttachmentFormat=shadow_format;ci.pNext=&rendering;}
#endif
    VkPipeline* out=&scene_pipeline;
#ifdef LAB4_SHADOWS
    if(forShadow)out=&shadow_pipeline;
#endif
    VkResult result=vkCreateGraphicsPipelines(ctx.device,VK_NULL_HANDLE,1,&ci,nullptr,out);
    vkDestroyShaderModule(ctx.device,vertex,nullptr);
    if(fragment)vkDestroyShaderModule(ctx.device,fragment,nullptr);
    if(result!=VK_SUCCESS)std::cerr<<"Pipeline creation failed: "<<result<<'\n';
    return result==VK_SUCCESS;
}

void updateUniforms() {
    auto& ctx=graphics::internal::context;
    if(!uniform_mapped||!ctx.swapchain_extent.height)return;
    UniformData u{};
    u.view=cameraMatrix();
    u.projection=perspective(state.fov*PI/180.0f,float(ctx.swapchain_extent.width)/ctx.swapchain_extent.height,0.1f,100.0f);
#ifdef LAB4_SHADOWS
    u.light_view_projection=lightMatrix();
#else
    u.light_view_projection=identity();
#endif
    u.camera_position={state.camera_position[0],state.camera_position[1],state.camera_position[2],1};
    u.light_direction={state.light_direction[0],state.light_direction[1],state.light_direction[2],0};
    u.light_color_intensity={state.light_color[0],state.light_color[1],state.light_color[2],state.light_intensity};
    u.ambient_color_intensity={state.ambient_color[0],state.ambient_color[1],state.ambient_color[2],state.ambient_intensity};
    u.albedo={state.albedo[0],state.albedo[1],state.albedo[2],1};
    u.specular_color_shininess={state.specular_color[0],state.specular_color[1],state.specular_color[2],state.shininess};
    u.model=modelMatrix();
    std::memcpy(static_cast<char*>(uniform_mapped),&u,sizeof(u));
    u.model=identity();
    u.albedo={0.83f,0.83f,0.83f,1};
    u.specular_color_shininess={0.15f,0.15f,0.15f,16};
    std::memcpy(static_cast<char*>(uniform_mapped)+uniform_stride,&u,sizeof(u));
    vmaFlushAllocation(ctx.allocator,uniform_alloc,0,uniform_stride*OBJECTS);
}

void bindAndDraw(VkCommandBuffer cmd,VkPipeline pipeline) {
    vkCmdBindPipeline(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline);
    const VkDeviceSize offset=0;
    vkCmdBindVertexBuffers(cmd,0,1,&vertex_buffer,&offset);
    vkCmdBindIndexBuffer(cmd,index_buffer,0,VK_INDEX_TYPE_UINT16);
    for(uint32_t i=0;i<OBJECTS;i++) {
        const uint32_t dynamicOffset=uint32_t(uniform_stride*i);
        vkCmdBindDescriptorSets(cmd,VK_PIPELINE_BIND_POINT_GRAPHICS,pipeline_layout,
                                 0,1,&descriptor_set,1,&dynamicOffset);
        vkCmdDrawIndexed(cmd,i==0?36:6,1,i==0?0:36,0,0);
    }
}

#ifdef LAB4_SHADOWS
void renderShadow(VkCommandBuffer cmd) {
    imageBarrier(cmd,shadow_image,VK_IMAGE_ASPECT_DEPTH_BIT,
       shadow_has_layout?VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:VK_IMAGE_LAYOUT_UNDEFINED,
       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
       shadow_has_layout?VK_ACCESS_SHADER_READ_BIT:0,VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
       shadow_has_layout?VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT:VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
       VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);
    VkRenderingAttachmentInfoKHR depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO_KHR};
    depth.imageView=shadow_view;depth.imageLayout=VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    depth.loadOp=VK_ATTACHMENT_LOAD_OP_CLEAR;depth.storeOp=VK_ATTACHMENT_STORE_OP_STORE;
    depth.clearValue.depthStencil={1.0f,0};
    VkRenderingInfoKHR info{VK_STRUCTURE_TYPE_RENDERING_INFO_KHR};
    info.renderArea={{0,0},{SHADOW_SIZE,SHADOW_SIZE}};info.layerCount=1;
    info.pDepthAttachment=&depth;
    cmd_begin_rendering(cmd,&info);
    VkViewport vp{0,0,float(SHADOW_SIZE),float(SHADOW_SIZE),0,1};
    VkRect2D scissor{{0,0},{SHADOW_SIZE,SHADOW_SIZE}};
    vkCmdSetViewport(cmd,0,1,&vp);vkCmdSetScissor(cmd,0,1,&scissor);
    vkCmdSetDepthBias(cmd,state.shadow_bias,0.0f,1.25f);
    bindAndDraw(cmd,shadow_pipeline);
    cmd_end_rendering(cmd);
    imageBarrier(cmd,shadow_image,VK_IMAGE_ASPECT_DEPTH_BIT,
       VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,VK_ACCESS_SHADER_READ_BIT,
       VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    shadow_has_layout=true;
}
#endif

} 

bool initialize() {
    state=AppState{};
    auto& ctx=graphics::internal::context;
    VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool.queueFamilyIndex=ctx.graphics_queue_index;pool.flags=VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    if(vkCreateCommandPool(ctx.device,&pool,nullptr,&upload_pool)!=VK_SUCCESS)return false;
#ifdef LAB4_SHADOWS
    cmd_begin_rendering=reinterpret_cast<PFN_vkCmdBeginRenderingKHR>(vkGetDeviceProcAddr(ctx.device,"vkCmdBeginRenderingKHR"));
    cmd_end_rendering=reinterpret_cast<PFN_vkCmdEndRenderingKHR>(vkGetDeviceProcAddr(ctx.device,"vkCmdEndRenderingKHR"));
    if(!cmd_begin_rendering||!cmd_end_rendering){std::cerr<<"VK_KHR_dynamic_rendering not enabled\n";return false;}
#endif
    if(!createGeometry()||!createUniform()||!createTexture())return false;
#ifdef LAB4_SHADOWS
    if(!createShadowImage())return false;
#endif
    if(!createDescriptors()||!createPipelineLayout()||!createPipeline(false))return false;
#ifdef LAB4_SHADOWS
    if(!createPipeline(true))return false;
    std::cout<<"Laboratory work 4: dynamic shadow mapping ready\n";
#else
    std::cout<<"Laboratory work 3: textured GPU meshes ready\n";
#endif
    return true;
}

void shutdown() {
    auto& ctx=graphics::internal::context;
    if(!ctx.device)return;
    vkDeviceWaitIdle(ctx.device);
#ifdef LAB4_SHADOWS
    if(shadow_pipeline)vkDestroyPipeline(ctx.device,shadow_pipeline,nullptr);
    if(shadow_sampler)vkDestroySampler(ctx.device,shadow_sampler,nullptr);
    if(shadow_view)vkDestroyImageView(ctx.device,shadow_view,nullptr);
    if(shadow_image)vmaDestroyImage(ctx.allocator,shadow_image,shadow_alloc);
#endif
    if(scene_pipeline)vkDestroyPipeline(ctx.device,scene_pipeline,nullptr);
    if(pipeline_layout)vkDestroyPipelineLayout(ctx.device,pipeline_layout,nullptr);
    if(descriptor_pool)vkDestroyDescriptorPool(ctx.device,descriptor_pool,nullptr);
    if(descriptor_layout)vkDestroyDescriptorSetLayout(ctx.device,descriptor_layout,nullptr);
    if(texture_sampler)vkDestroySampler(ctx.device,texture_sampler,nullptr);
    if(texture_view)vkDestroyImageView(ctx.device,texture_view,nullptr);
    if(texture)vmaDestroyImage(ctx.allocator,texture,texture_alloc);
    if(uniform_mapped)vmaUnmapMemory(ctx.allocator,uniform_alloc);
    if(uniform_buffer)vmaDestroyBuffer(ctx.allocator,uniform_buffer,uniform_alloc);
    if(vertex_buffer)vmaDestroyBuffer(ctx.allocator,vertex_buffer,vertex_alloc);
    if(index_buffer)vmaDestroyBuffer(ctx.allocator,index_buffer,index_alloc);
    if(upload_pool)vkDestroyCommandPool(ctx.device,upload_pool,nullptr);
}

void update([[maybe_unused]] double time) {
#ifdef LAB4_SHADOWS
    ImGui::Begin("Lab 4 - Shadow mapping");
#else
    ImGui::Begin("Lab 3 - Texture mapping");
#endif
    ImGui::Text("Variant 3: rectangular parallelepiped");
    ImGui::Text("One texture: assets/bricks.png");
    if(ImGui::CollapsingHeader("Camera",ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Position",state.camera_position,-12,12);
        ImGui::SliderFloat("Yaw",&state.camera_yaw,-180,180);
        ImGui::SliderFloat("Pitch",&state.camera_pitch,-89,89);
        ImGui::SliderFloat("FOV",&state.fov,20,100);
    }
    if(ImGui::CollapsingHeader("Directional light",ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat3("Direction",state.light_direction,-1,1);
        ImGui::ColorEdit3("Light color",state.light_color);
        ImGui::SliderFloat("Light intensity",&state.light_intensity,0,5);
    }
    if(ImGui::CollapsingHeader("Ambient light")) {
        ImGui::ColorEdit3("Ambient color",state.ambient_color);
        ImGui::SliderFloat("Ambient intensity",&state.ambient_intensity,0,2);
    }
    if(ImGui::CollapsingHeader("Material")) {
        ImGui::ColorEdit3("Albedo tint",state.albedo);
        ImGui::ColorEdit3("Specular color",state.specular_color);
        ImGui::SliderFloat("Shininess",&state.shininess,1,256);
    }
    if(ImGui::CollapsingHeader("Object transformation")) {
        ImGui::SliderFloat3("Object position",state.object_position,-3,3);
        ImGui::SliderFloat3("Object rotation",state.object_rotation,-180,180);
        ImGui::SliderFloat3("Object scale",state.object_scale,0.1f,2.5f);
    }
#ifdef LAB4_SHADOWS
    if(ImGui::CollapsingHeader("Shadow map",ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Orthographic area",&state.shadow_area,3,15);
        ImGui::SliderFloat("Depth bias",&state.shadow_bias,0,5);
        ImGui::Text("Depth texture: %u x %u",SHADOW_SIZE,SHADOW_SIZE);
    }
#endif
    if(ImGui::Button("Reset"))state=AppState{};
    ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
    auto& ctx=graphics::internal::context;
    if(!fd.command_buffer||!fd.framebuffer||!scene_pipeline||!uniform_mapped)return;
    updateUniforms();
    VkCommandBuffer cmd=fd.command_buffer;
    vkResetCommandBuffer(cmd,0);
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    if(vkBeginCommandBuffer(cmd,&begin)!=VK_SUCCESS)return;
#ifdef LAB4_SHADOWS
    renderShadow(cmd); // Новый динамический проход до основного рендер-прохода
#endif
    std::array<VkClearValue,2> clears{};
    clears[0].color={{0.08f,0.1f,0.14f,1.0f}};
    clears[1].depthStencil={1.0f,0};
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass=ctx.render_pass;pass.framebuffer=fd.framebuffer;
    pass.renderArea={{0,0},ctx.swapchain_extent};
    pass.clearValueCount=uint32_t(clears.size());pass.pClearValues=clears.data();
    vkCmdBeginRenderPass(cmd,&pass,VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp{0,0,float(ctx.swapchain_extent.width),float(ctx.swapchain_extent.height),0,1};
    VkRect2D scissor{{0,0},ctx.swapchain_extent};
    vkCmdSetViewport(cmd,0,1,&vp);vkCmdSetScissor(cmd,0,1,&scissor);
    bindAndDraw(cmd,scene_pipeline);
    vkCmdEndRenderPass(cmd);
    if(vkEndCommandBuffer(cmd)!=VK_SUCCESS)std::cerr<<"vkEndCommandBuffer failed\n";
}

} 
