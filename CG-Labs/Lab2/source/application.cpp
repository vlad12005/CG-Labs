
#include "application.hpp"

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>
#include <imgui.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstring>

namespace application {

namespace {

constexpr float PI = 3.14159265358979323846f;

struct alignas(16) Mat4 {
    float m[16]{};
};

struct Vertex {
    float position[3];
    float normal[3];
    float color[3];
};

struct alignas(16) Vec4 {
    float x, y, z, w;
};

struct alignas(16) UniformData {
    Mat4 model;
    Mat4 view;
    Mat4 projection;

    Vec4 camera_position;
    Vec4 light_direction;
    Vec4 light_color_intensity;
    Vec4 ambient_color_intensity;
    Vec4 albedo;
    Vec4 specular_color_shininess;
};

struct AppState {
  
    float object_position[3] = {0.0f, 0.0f, 0.0f};

   
    float object_rotation[3] = {20.0f, 30.0f, 0.0f};

   
    float object_scale[3] = {1.0f, 1.0f, 1.0f};


    float camera_position[3] = {0.0f, 0.0f, 6.0f};
    float camera_yaw = -90.0f;
    float camera_pitch = 0.0f;
    float fov = 45.0f;


    float light_direction[3] = {-0.5f, -1.0f, -0.5f};
    float light_color[3] = {1.0f, 1.0f, 1.0f};
    float light_intensity = 1.0f;

    
    float ambient_color[3] = {1.0f, 1.0f, 1.0f};
    float ambient_intensity = 0.2f;

   
    float albedo[3] = {1.0f, 1.0f, 1.0f};
    float specular_color[3] = {1.0f, 1.0f, 1.0f};
    float shininess = 32.0f;
};

AppState state;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;

VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;

VkBuffer uniform_buffer = VK_NULL_HANDLE;
VmaAllocation uniform_allocation = VK_NULL_HANDLE;
void* uniform_mapped = nullptr;

uint32_t index_count = 0;

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_set = VK_NULL_HANDLE;

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline graphics_pipeline = VK_NULL_HANDLE;




struct Vec3 {
    float x, y, z;
};

Vec3 subtract(Vec3 a, Vec3 b) {
    return {
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    };
}

Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 normalize(Vec3 v) {
    const float length = std::sqrt(dot(v, v));

    if (length < 0.00001f) {
        return {0.0f, 0.0f, 0.0f};
    }

    return {
        v.x / length,
        v.y / length,
        v.z / length
    };
}




Mat4 identity() {
    Mat4 result{};

    result.m[0] = 1.0f;
    result.m[5] = 1.0f;
    result.m[10] = 1.0f;
    result.m[15] = 1.0f;

    return result;
}

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 result{};

    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            for (int k = 0; k < 4; ++k) {
                result.m[col * 4 + row] +=
                    a.m[k * 4 + row] * b.m[col * 4 + k];
            }
        }
    }

    return result;
}

Mat4 translation(float x, float y, float z) {
    Mat4 result = identity();

    result.m[12] = x;
    result.m[13] = y;
    result.m[14] = z;

    return result;
}

Mat4 scaling(float x, float y, float z) {
    Mat4 result{};

    result.m[0] = x;
    result.m[5] = y;
    result.m[10] = z;
    result.m[15] = 1.0f;

    return result;
}

Mat4 rotationX(float angle) {
    Mat4 result = identity();

    const float c = std::cos(angle);
    const float s = std::sin(angle);

    result.m[5] = c;
    result.m[6] = s;
    result.m[9] = -s;
    result.m[10] = c;

    return result;
}

Mat4 rotationY(float angle) {
    Mat4 result = identity();

    const float c = std::cos(angle);
    const float s = std::sin(angle);

    result.m[0] = c;
    result.m[2] = -s;
    result.m[8] = s;
    result.m[10] = c;

    return result;
}

Mat4 rotationZ(float angle) {
    Mat4 result = identity();

    const float c = std::cos(angle);
    const float s = std::sin(angle);

    result.m[0] = c;
    result.m[1] = s;
    result.m[4] = -s;
    result.m[5] = c;

    return result;
}

Mat4 perspective(
    float fov,
    float aspect,
    float near_plane,
    float far_plane
) {
    Mat4 result{};

    const float f = 1.0f / std::tan(fov * 0.5f);

    result.m[0] = f / aspect;
    result.m[5] = -f;
    result.m[10] = far_plane / (near_plane - far_plane);
    result.m[11] = -1.0f;
    result.m[14] =
        (far_plane * near_plane) / (near_plane - far_plane);

    return result;
}

Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
    const Vec3 forward = normalize(subtract(target, eye));
    const Vec3 right = normalize(cross(forward, up));
    const Vec3 camera_up = cross(right, forward);

    Mat4 result = identity();

    result.m[0] = right.x;
    result.m[1] = camera_up.x;
    result.m[2] = -forward.x;

    result.m[4] = right.y;
    result.m[5] = camera_up.y;
    result.m[6] = -forward.y;

    result.m[8] = right.z;
    result.m[9] = camera_up.z;
    result.m[10] = -forward.z;

    result.m[12] = -dot(right, eye);
    result.m[13] = -dot(camera_up, eye);
    result.m[14] = dot(forward, eye);

    return result;
}





Mat4 makeModelMatrix() {
    const float rx = state.object_rotation[0] * PI / 180.0f;
    const float ry = state.object_rotation[1] * PI / 180.0f;
    const float rz = state.object_rotation[2] * PI / 180.0f;

    return multiply(
        translation(
            state.object_position[0],
            state.object_position[1],
            state.object_position[2]
        ),
        multiply(
            rotationZ(rz),
            multiply(
                rotationY(ry),
                multiply(
                    rotationX(rx),
                    scaling(
                        state.object_scale[0],
                        state.object_scale[1],
                        state.object_scale[2]
                    )
                )
            )
        )
    );
}

Mat4 makeViewMatrix() {
    const float yaw = state.camera_yaw * PI / 180.0f;
    const float pitch = state.camera_pitch * PI / 180.0f;

    const Vec3 position = {
        state.camera_position[0],
        state.camera_position[1],
        state.camera_position[2]
    };

    const Vec3 forward = normalize({
        std::cos(yaw) * std::cos(pitch),
        std::sin(pitch),
        std::sin(yaw) * std::cos(pitch)
    });

    const Vec3 target = {
        position.x + forward.x,
        position.y + forward.y,
        position.z + forward.z
    };

    return lookAt(
        position,
        target,
        {0.0f, 1.0f, 0.0f}
    );
}




std::vector<char> readShader(const char* filename) {
    std::ifstream file(
        filename,
        std::ios::binary | std::ios::ate
    );

    if (!file.is_open()) {
        std::cerr << "Cannot open shader: "
                  << filename << '\n';
        return {};
    }

    const auto size = file.tellg();

    if (size <= 0) {
        std::cerr << "Shader is empty: "
                  << filename << '\n';
        return {};
    }

    std::vector<char> code(static_cast<size_t>(size));

    file.seekg(0);
    file.read(code.data(), size);

    if (!file) {
        std::cerr << "Cannot read shader: "
                  << filename << '\n';
        return {};
    }

    return code;
}

VkShaderModule createShaderModule(
    VkDevice device,
    const std::vector<char>& code
) {
    if (code.empty()) {
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule module = VK_NULL_HANDLE;

    if (vkCreateShaderModule(
        device,
        &info,
        nullptr,
        &module
    ) != VK_SUCCESS) {
        std::cerr << "Failed to create shader module\n";
        return VK_NULL_HANDLE;
    }

    return module;
}



bool createBuffer(
    const void* data,
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkBuffer& buffer,
    VmaAllocation& allocation
) {
    auto& context = graphics::internal::context;

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = usage;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocation_info{};
    allocation_info.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;

    if (vmaCreateBuffer(
        context.allocator,
        &buffer_info,
        &allocation_info,
        &buffer,
        &allocation,
        nullptr
    ) != VK_SUCCESS) {
        std::cerr << "Failed to create buffer\n";
        return false;
    }

    void* mapped = nullptr;

    if (vmaMapMemory(
        context.allocator,
        allocation,
        &mapped
    ) != VK_SUCCESS) {
        std::cerr << "Failed to map buffer memory\n";

        vmaDestroyBuffer(
            context.allocator,
            buffer,
            allocation
        );

        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;

        return false;
    }

    std::memcpy(mapped, data, static_cast<size_t>(size));

    vmaFlushAllocation(
        context.allocator,
        allocation,
        0,
        size
    );

    vmaUnmapMemory(context.allocator, allocation);

    return true;
}

bool createUniformBuffer() {
    auto& context = graphics::internal::context;

    VkBufferCreateInfo buffer_info{};
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = sizeof(UniformData);
    buffer_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocation_info{};
    allocation_info.usage = VMA_MEMORY_USAGE_CPU_TO_GPU;

    if (vmaCreateBuffer(
        context.allocator,
        &buffer_info,
        &allocation_info,
        &uniform_buffer,
        &uniform_allocation,
        nullptr
    ) != VK_SUCCESS) {
        std::cerr << "Failed to create uniform buffer\n";
        return false;
    }

    if (vmaMapMemory(
        context.allocator,
        uniform_allocation,
        &uniform_mapped
    ) != VK_SUCCESS) {
        std::cerr << "Failed to map uniform buffer\n";

        vmaDestroyBuffer(
            context.allocator,
            uniform_buffer,
            uniform_allocation
        );

        uniform_buffer = VK_NULL_HANDLE;
        uniform_allocation = VK_NULL_HANDLE;
        uniform_mapped = nullptr;

        return false;
    }

    return true;
}




bool createDescriptorResources() {
    auto& context = graphics::internal::context;

    VkDescriptorSetLayoutBinding binding{};
    binding.binding = 0;
    binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binding.descriptorCount = 1;
    binding.stageFlags =
        VK_SHADER_STAGE_VERTEX_BIT |
        VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo layout_info{};
    layout_info.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layout_info.bindingCount = 1;
    layout_info.pBindings = &binding;

    if (vkCreateDescriptorSetLayout(
        context.device,
        &layout_info,
        nullptr,
        &descriptor_set_layout
    ) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor set layout\n";
        return false;
    }

    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    pool_size.descriptorCount = 1;

    VkDescriptorPoolCreateInfo pool_info{};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = 1;
    pool_info.poolSizeCount = 1;
    pool_info.pPoolSizes = &pool_size;

    if (vkCreateDescriptorPool(
        context.device,
        &pool_info,
        nullptr,
        &descriptor_pool
    ) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    VkDescriptorSetAllocateInfo allocate_info{};
    allocate_info.sType =
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocate_info.descriptorPool = descriptor_pool;
    allocate_info.descriptorSetCount = 1;
    allocate_info.pSetLayouts = &descriptor_set_layout;

    if (vkAllocateDescriptorSets(
        context.device,
        &allocate_info,
        &descriptor_set
    ) != VK_SUCCESS) {
        std::cerr << "Failed to allocate descriptor set\n";
        return false;
    }

    VkDescriptorBufferInfo buffer_info{};
    buffer_info.buffer = uniform_buffer;
    buffer_info.offset = 0;
    buffer_info.range = sizeof(UniformData);

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = descriptor_set;
    write.dstBinding = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    write.pBufferInfo = &buffer_info;

    vkUpdateDescriptorSets(
        context.device,
        1,
        &write,
        0,
        nullptr
    );

    return true;
}




bool createGeometry() {
    constexpr float W = 1.0f;
    constexpr float H = 1.5f;
    constexpr float D = 0.5f;

    std::array<Vertex, 24> vertices = {{

       
        {{-W, -H,  D}, {}, {}},
        {{ W, -H,  D}, {}, {}},
        {{ W,  H,  D}, {}, {}},
        {{-W,  H,  D}, {}, {}},

      
        {{ W, -H, -D}, {}, {}},
        {{-W, -H, -D}, {}, {}},
        {{-W,  H, -D}, {}, {}},
        {{ W,  H, -D}, {}, {}},

      
        {{-W, -H, -D}, {}, {}},
        {{-W, -H,  D}, {}, {}},
        {{-W,  H,  D}, {}, {}},
        {{-W,  H, -D}, {}, {}},

      
        {{ W, -H,  D}, {}, {}},
        {{ W, -H, -D}, {}, {}},
        {{ W,  H, -D}, {}, {}},
        {{ W,  H,  D}, {}, {}},

   
        {{-W,  H,  D}, {}, {}},
        {{ W,  H,  D}, {}, {}},
        {{ W,  H, -D}, {}, {}},
        {{-W,  H, -D}, {}, {}},

        
        {{-W, -H, -D}, {}, {}},
        {{ W, -H, -D}, {}, {}},
        {{ W, -H,  D}, {}, {}},
        {{-W, -H,  D}, {}, {}}
    }};


    const std::array<std::array<float, 3>, 6> face_colors = {{
        {1.0f, 0.2f, 0.2f}, 
        {0.2f, 0.3f, 1.0f}, 
        {0.2f, 1.0f, 0.2f}, 
        {1.0f, 0.9f, 0.1f}, 
        {0.1f, 0.9f, 1.0f}, 
        {0.8f, 0.2f, 1.0f}  
    }};

    for (size_t face = 0; face < 6; ++face) {
        for (size_t i = 0; i < 4; ++i) {
            const size_t index = face * 4 + i;

            vertices[index].color[0] = face_colors[face][0];
            vertices[index].color[1] = face_colors[face][1];
            vertices[index].color[2] = face_colors[face][2];
        }
    }

    
    for (size_t face = 0; face < 6; ++face) {
        const size_t first = face * 4;

        const Vec3 p0 = {
            vertices[first].position[0],
            vertices[first].position[1],
            vertices[first].position[2]
        };

        const Vec3 p1 = {
            vertices[first + 1].position[0],
            vertices[first + 1].position[1],
            vertices[first + 1].position[2]
        };

        const Vec3 p2 = {
            vertices[first + 2].position[0],
            vertices[first + 2].position[1],
            vertices[first + 2].position[2]
        };

        const Vec3 edge1 = subtract(p1, p0);
        const Vec3 edge2 = subtract(p2, p0);

        const Vec3 normal = normalize(cross(edge1, edge2));

        for (size_t i = 0; i < 4; ++i) {
            vertices[first + i].normal[0] = normal.x;
            vertices[first + i].normal[1] = normal.y;
            vertices[first + i].normal[2] = normal.z;
        }
    }

    const std::array<uint16_t, 36> indices = {{
        0, 1, 2, 2, 3, 0,
        4, 5, 6, 6, 7, 4,
        8, 9, 10, 10, 11, 8,
        12, 13, 14, 14, 15, 12,
        16, 17, 18, 18, 19, 16,
        20, 21, 22, 22, 23, 20
    }};

    index_count = static_cast<uint32_t>(indices.size());

    if (!createBuffer(
        vertices.data(),
        sizeof(vertices),
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        vertex_buffer,
        vertex_allocation
    )) {
        return false;
    }

    if (!createBuffer(
        indices.data(),
        sizeof(indices),
        VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        index_buffer,
        index_allocation
    )) {
        return false;
    }

    return true;
}



bool createPipeline() {
    auto& context = graphics::internal::context;

    const auto vertex_code = readShader("shaders/cube.vert.spv");
    const auto fragment_code = readShader("shaders/cube.frag.spv");

    if (vertex_code.empty() || fragment_code.empty()) {
        return false;
    }

    VkShaderModule vertex_shader =
        createShaderModule(context.device, vertex_code);

    VkShaderModule fragment_shader =
        createShaderModule(context.device, fragment_code);

    if (vertex_shader == VK_NULL_HANDLE ||
        fragment_shader == VK_NULL_HANDLE) {

        if (vertex_shader != VK_NULL_HANDLE) {
            vkDestroyShaderModule(
                context.device,
                vertex_shader,
                nullptr
            );
        }

        if (fragment_shader != VK_NULL_HANDLE) {
            vkDestroyShaderModule(
                context.device,
                fragment_shader,
                nullptr
            );
        }

        return false;
    }

    VkPipelineShaderStageCreateInfo shader_stages[2]{};

    shader_stages[0].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shader_stages[0].module = vertex_shader;
    shader_stages[0].pName = "main";

    shader_stages[1].sType =
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shader_stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shader_stages[1].module = fragment_shader;
    shader_stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(Vertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 3> attributes{};

    
    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = offsetof(Vertex, position);

    
    attributes[1].location = 1;
    attributes[1].binding = 0;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = offsetof(Vertex, normal);

    attributes[2].location = 2;
    attributes[2].binding = 0;
    attributes[2].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[2].offset = offsetof(Vertex, color);

    VkPipelineVertexInputStateCreateInfo vertex_input{};
    vertex_input.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertex_input.vertexBindingDescriptionCount = 1;
    vertex_input.pVertexBindingDescriptions = &binding;
    vertex_input.vertexAttributeDescriptionCount =
        static_cast<uint32_t>(attributes.size());
    vertex_input.pVertexAttributeDescriptions = attributes.data();

    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    input_assembly.sType =
        VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewport_state{};
    viewport_state.sType =
        VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport_state.viewportCount = 1;
    viewport_state.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterization{};
    rasterization.sType =
        VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterization.polygonMode = VK_POLYGON_MODE_FILL;
    rasterization.cullMode = VK_CULL_MODE_NONE;
    rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterization.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType =
        VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth_stencil{};
    depth_stencil.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth_stencil.depthTestEnable = VK_TRUE;
    depth_stencil.depthWriteEnable = VK_TRUE;
    depth_stencil.depthCompareOp = VK_COMPARE_OP_LESS;

    VkPipelineColorBlendAttachmentState color_blend_attachment{};
    color_blend_attachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;
    color_blend_attachment.blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo color_blending{};
    color_blending.sType =
        VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    color_blending.attachmentCount = 1;
    color_blending.pAttachments = &color_blend_attachment;

    const VkDynamicState dynamic_states[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamic_state{};
    dynamic_state.sType =
        VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic_state.dynamicStateCount = 2;
    dynamic_state.pDynamicStates = dynamic_states;

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.setLayoutCount = 1;
    layout_info.pSetLayouts = &descriptor_set_layout;

    if (vkCreatePipelineLayout(
        context.device,
        &layout_info,
        nullptr,
        &pipeline_layout
    ) != VK_SUCCESS) {
        std::cerr << "Failed to create pipeline layout\n";

        vkDestroyShaderModule(
            context.device,
            vertex_shader,
            nullptr
        );

        vkDestroyShaderModule(
            context.device,
            fragment_shader,
            nullptr
        );

        return false;
    }

    VkGraphicsPipelineCreateInfo pipeline_info{};
    pipeline_info.sType =
        VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipeline_info.stageCount = 2;
    pipeline_info.pStages = shader_stages;
    pipeline_info.pVertexInputState = &vertex_input;
    pipeline_info.pInputAssemblyState = &input_assembly;
    pipeline_info.pViewportState = &viewport_state;
    pipeline_info.pRasterizationState = &rasterization;
    pipeline_info.pMultisampleState = &multisampling;
    pipeline_info.pDepthStencilState = &depth_stencil;
    pipeline_info.pColorBlendState = &color_blending;
    pipeline_info.pDynamicState = &dynamic_state;
    pipeline_info.layout = pipeline_layout;
    pipeline_info.renderPass = context.render_pass;
    pipeline_info.subpass = 0;

    const VkResult result = vkCreateGraphicsPipelines(
        context.device,
        VK_NULL_HANDLE,
        1,
        &pipeline_info,
        nullptr,
        &graphics_pipeline
    );

    vkDestroyShaderModule(
        context.device,
        vertex_shader,
        nullptr
    );

    vkDestroyShaderModule(
        context.device,
        fragment_shader,
        nullptr
    );

    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline: "
                  << result << '\n';
        return false;
    }

    return true;
}



void updateUniformBuffer() {
    auto& context = graphics::internal::context;

    const float width =
        static_cast<float>(context.swapchain_extent.width);

    const float height =
        static_cast<float>(context.swapchain_extent.height);

    if (height <= 0.0f) {
        return;
    }

    UniformData data{};

    data.model = makeModelMatrix();
    data.view = makeViewMatrix();

    data.projection = perspective(
        state.fov * PI / 180.0f,
        width / height,
        0.1f,
        100.0f
    );

    data.camera_position = {
        state.camera_position[0],
        state.camera_position[1],
        state.camera_position[2],
        1.0f
    };

    data.light_direction = {
        state.light_direction[0],
        state.light_direction[1],
        state.light_direction[2],
        0.0f
    };

    data.light_color_intensity = {
        state.light_color[0],
        state.light_color[1],
        state.light_color[2],
        state.light_intensity
    };

    data.ambient_color_intensity = {
        state.ambient_color[0],
        state.ambient_color[1],
        state.ambient_color[2],
        state.ambient_intensity
    };

    data.albedo = {
        state.albedo[0],
        state.albedo[1],
        state.albedo[2],
        1.0f
    };

    data.specular_color_shininess = {
        state.specular_color[0],
        state.specular_color[1],
        state.specular_color[2],
        state.shininess
    };

    std::memcpy(
        uniform_mapped,
        &data,
        sizeof(data)
    );

    vmaFlushAllocation(
        context.allocator,
        uniform_allocation,
        0,
        sizeof(data)
    );
}

} 




bool initialize() {
    state = AppState{};

    if (!createGeometry()) {
        std::cerr << "Failed to create geometry\n";
        return false;
    }

    if (!createUniformBuffer()) {
        std::cerr << "Failed to create uniform buffer\n";
        return false;
    }

    if (!createDescriptorResources()) {
        std::cerr << "Failed to create descriptor resources\n";
        return false;
    }

    if (!createPipeline()) {
        std::cerr << "Failed to create graphics pipeline\n";
        return false;
    }

    std::cout << "Laboratory work 2 initialized successfully\n";

    return true;
}




void shutdown() {
    auto& context = graphics::internal::context;

    if (context.device == VK_NULL_HANDLE) {
        return;
    }

    vkDeviceWaitIdle(context.device);

    if (graphics_pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(
            context.device,
            graphics_pipeline,
            nullptr
        );
        graphics_pipeline = VK_NULL_HANDLE;
    }

    if (pipeline_layout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(
            context.device,
            pipeline_layout,
            nullptr
        );
        pipeline_layout = VK_NULL_HANDLE;
    }

    if (descriptor_pool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(
            context.device,
            descriptor_pool,
            nullptr
        );

        descriptor_pool = VK_NULL_HANDLE;
        descriptor_set = VK_NULL_HANDLE;
    }

    if (descriptor_set_layout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(
            context.device,
            descriptor_set_layout,
            nullptr
        );

        descriptor_set_layout = VK_NULL_HANDLE;
    }

    if (uniform_mapped != nullptr) {
        vmaUnmapMemory(
            context.allocator,
            uniform_allocation
        );

        uniform_mapped = nullptr;
    }

    if (uniform_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(
            context.allocator,
            uniform_buffer,
            uniform_allocation
        );

        uniform_buffer = VK_NULL_HANDLE;
        uniform_allocation = VK_NULL_HANDLE;
    }

    if (vertex_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(
            context.allocator,
            vertex_buffer,
            vertex_allocation
        );

        vertex_buffer = VK_NULL_HANDLE;
        vertex_allocation = VK_NULL_HANDLE;
    }

    if (index_buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(
            context.allocator,
            index_buffer,
            index_allocation
        );

        index_buffer = VK_NULL_HANDLE;
        index_allocation = VK_NULL_HANDLE;
    }
}




void update([[maybe_unused]] double time) {
    ImGui::Begin("Laboratory work 2");

    ImGui::Text("Variant 3: Rectangular parallelepiped");
    ImGui::Text("Blinn-Phong lighting");

    ImGui::Separator();

    
    if (ImGui::CollapsingHeader(
        "Camera",
        ImGuiTreeNodeFlags_DefaultOpen
    )) {
        ImGui::SliderFloat3(
            "Camera position",
            state.camera_position,
            -10.0f,
            10.0f
        );

        ImGui::SliderFloat(
            "Camera yaw",
            &state.camera_yaw,
            -180.0f,
            180.0f
        );

        ImGui::SliderFloat(
            "Camera pitch",
            &state.camera_pitch,
            -89.0f,
            89.0f
        );

        ImGui::SliderFloat(
            "Field of view",
            &state.fov,
            20.0f,
            100.0f
        );
    }

    ImGui::Separator();

  
    if (ImGui::CollapsingHeader(
        "Directional light",
        ImGuiTreeNodeFlags_DefaultOpen
    )) {
        ImGui::SliderFloat3(
            "Light direction",
            state.light_direction,
            -1.0f,
            1.0f
        );

        ImGui::ColorEdit3(
            "Light color",
            state.light_color
        );

        ImGui::SliderFloat(
            "Light intensity",
            &state.light_intensity,
            0.0f,
            5.0f
        );
    }

    ImGui::Separator();

    
    if (ImGui::CollapsingHeader(
        "Ambient light",
        ImGuiTreeNodeFlags_DefaultOpen
    )) {
        ImGui::ColorEdit3(
            "Ambient color",
            state.ambient_color
        );

        ImGui::SliderFloat(
            "Ambient intensity",
            &state.ambient_intensity,
            0.0f,
            2.0f
        );
    }

    ImGui::Separator();

    // Материал
    if (ImGui::CollapsingHeader(
        "Material",
        ImGuiTreeNodeFlags_DefaultOpen
    )) {
        ImGui::ColorEdit3(
            "Albedo",
            state.albedo
        );

        ImGui::ColorEdit3(
            "Specular color",
            state.specular_color
        );

        ImGui::SliderFloat(
            "Shininess",
            &state.shininess,
            1.0f,
            256.0f
        );
    }

    ImGui::Separator();

   
    if (ImGui::CollapsingHeader("Object transformation")) {
        ImGui::SliderFloat3(
            "Object position",
            state.object_position,
            -3.0f,
            3.0f
        );

        ImGui::SliderFloat3(
            "Object rotation",
            state.object_rotation,
            -180.0f,
            180.0f
        );

        ImGui::SliderFloat3(
            "Object scale",
            state.object_scale,
            0.1f,
            2.5f
        );
    }

    ImGui::Separator();

    if (ImGui::Button("Reset all parameters")) {
        state = AppState{};
    }

    ImGui::End();
}




void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;

    if (graphics_pipeline == VK_NULL_HANDLE ||
        pipeline_layout == VK_NULL_HANDLE ||
        descriptor_set == VK_NULL_HANDLE ||
        vertex_buffer == VK_NULL_HANDLE ||
        index_buffer == VK_NULL_HANDLE ||
        uniform_mapped == nullptr) {
        return;
    }

    updateUniformBuffer();

    VkCommandBuffer command_buffer = fd.command_buffer;

    vkResetCommandBuffer(command_buffer, 0);

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType =
        VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

    if (vkBeginCommandBuffer(
        command_buffer,
        &begin_info
    ) != VK_SUCCESS) {
        std::cerr << "Failed to begin command buffer\n";
        return;
    }

    std::array<VkClearValue, 2> clear_values{};

    clear_values[0].color = {
        {0.08f, 0.08f, 0.12f, 1.0f}
    };

    clear_values[1].depthStencil = {
        1.0f,
        0
    };

    VkRenderPassBeginInfo render_pass_info{};
    render_pass_info.sType =
        VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_info.renderPass = context.render_pass;
    render_pass_info.framebuffer = fd.framebuffer;
    render_pass_info.renderArea.offset = {0, 0};
    render_pass_info.renderArea.extent =
        context.swapchain_extent;
    render_pass_info.clearValueCount =
        static_cast<uint32_t>(clear_values.size());
    render_pass_info.pClearValues = clear_values.data();

    vkCmdBeginRenderPass(
        command_buffer,
        &render_pass_info,
        VK_SUBPASS_CONTENTS_INLINE
    );

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width =
        static_cast<float>(context.swapchain_extent.width);
    viewport.height =
        static_cast<float>(context.swapchain_extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;

    VkRect2D scissor{};
    scissor.offset = {0, 0};
    scissor.extent = context.swapchain_extent;

    vkCmdSetViewport(
        command_buffer,
        0,
        1,
        &viewport
    );

    vkCmdSetScissor(
        command_buffer,
        0,
        1,
        &scissor
    );

    vkCmdBindPipeline(
        command_buffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        graphics_pipeline
    );

    vkCmdBindDescriptorSets(
        command_buffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        pipeline_layout,
        0,
        1,
        &descriptor_set,
        0,
        nullptr
    );

    const VkDeviceSize offset = 0;

    vkCmdBindVertexBuffers(
        command_buffer,
        0,
        1,
        &vertex_buffer,
        &offset
    );

    vkCmdBindIndexBuffer(
        command_buffer,
        index_buffer,
        0,
        VK_INDEX_TYPE_UINT16
    );

    vkCmdDrawIndexed(
        command_buffer,
        index_count,
        1,
        0,
        0,
        0
    );

    vkCmdEndRenderPass(command_buffer);

    if (vkEndCommandBuffer(command_buffer) != VK_SUCCESS) {
        std::cerr << "Failed to end command buffer\n";
    }
}

} 
