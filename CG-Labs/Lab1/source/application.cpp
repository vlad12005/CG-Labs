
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

struct Vertex {
    float position[3];
    float color[3];
};

struct Mat4 {
    float m[16]{};
};

struct PushConstants {
    alignas(16) Mat4 mvp;
    alignas(16) float tint[4];
};

struct AppState {
    int projection = 0; 

    float position[3] = {0.0f, 0.0f, 0.0f};
    float rotation[3] = {20.0f, 30.0f, 0.0f};
    float scale[3] = {1.0f, 1.0f, 1.0f};

    float color[3] = {1.0f, 1.0f, 1.0f};

    float camera_distance = 6.0f;
    float ortho_height = 4.5f;
};

AppState state;

VkBuffer vertex_buffer = VK_NULL_HANDLE;
VmaAllocation vertex_allocation = VK_NULL_HANDLE;

VkBuffer index_buffer = VK_NULL_HANDLE;
VmaAllocation index_allocation = VK_NULL_HANDLE;

uint32_t index_count = 0;

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline graphics_pipeline = VK_NULL_HANDLE;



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

Mat4 perspective(float fov, float aspect, float near_plane, float far_plane) {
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

Mat4 orthographic(
    float width,
    float height,
    float near_plane,
    float far_plane
) {
    Mat4 result = identity();

    result.m[0] = 2.0f / width;
    result.m[5] = -2.0f / height;
    result.m[10] = 1.0f / (near_plane - far_plane);
    result.m[14] = near_plane / (near_plane - far_plane);

    return result;
}



std::vector<char> readShader(const char* filename) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);

    if (!file.is_open()) {
        std::cerr << "Cannot open shader: " << filename << '\n';
        return {};
    }

    const auto size = file.tellg();

    if (size <= 0) {
        std::cerr << "Shader is empty: " << filename << '\n';
        return {};
    }

    std::vector<char> code(static_cast<size_t>(size));

    file.seekg(0);
    file.read(code.data(), size);

    if (!file) {
        std::cerr << "Cannot read shader: " << filename << '\n';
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

    if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS) {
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

    if (vmaMapMemory(context.allocator, allocation, &mapped) != VK_SUCCESS) {
        std::cerr << "Failed to map buffer memory\n";
        vmaDestroyBuffer(context.allocator, buffer, allocation);
        buffer = VK_NULL_HANDLE;
        allocation = VK_NULL_HANDLE;
        return false;
    }

    std::memcpy(mapped, data, static_cast<size_t>(size));

    vmaFlushAllocation(context.allocator, allocation, 0, size);
    vmaUnmapMemory(context.allocator, allocation);

    return true;
}




bool createGeometry() {
    constexpr float W = 1.0f;
    constexpr float H = 1.5f;
    constexpr float D = 0.5f;

    const std::array<Vertex, 24> vertices = {{

        
        {{-W, -H,  D}, {1.0f, 0.0f, 0.0f}},
        {{ W, -H,  D}, {1.0f, 0.0f, 0.0f}},
        {{ W,  H,  D}, {1.0f, 0.0f, 0.0f}},
        {{-W,  H,  D}, {1.0f, 0.0f, 0.0f}},

      
        {{ W, -H, -D}, {0.0f, 1.0f, 0.0f}},
        {{-W, -H, -D}, {0.0f, 1.0f, 0.0f}},
        {{-W,  H, -D}, {0.0f, 1.0f, 0.0f}},
        {{ W,  H, -D}, {0.0f, 1.0f, 0.0f}},

       
        {{-W, -H, -D}, {0.0f, 0.0f, 1.0f}},
        {{-W, -H,  D}, {0.0f, 0.0f, 1.0f}},
        {{-W,  H,  D}, {0.0f, 0.0f, 1.0f}},
        {{-W,  H, -D}, {0.0f, 0.0f, 1.0f}},

     
        {{ W, -H,  D}, {1.0f, 1.0f, 0.0f}},
        {{ W, -H, -D}, {1.0f, 1.0f, 0.0f}},
        {{ W,  H, -D}, {1.0f, 1.0f, 0.0f}},
        {{ W,  H,  D}, {1.0f, 1.0f, 0.0f}},

      
        {{-W,  H,  D}, {1.0f, 0.0f, 1.0f}},
        {{ W,  H,  D}, {1.0f, 0.0f, 1.0f}},
        {{ W,  H, -D}, {1.0f, 0.0f, 1.0f}},
        {{-W,  H, -D}, {1.0f, 0.0f, 1.0f}},

      
        {{-W, -H, -D}, {0.0f, 1.0f, 1.0f}},
        {{ W, -H, -D}, {0.0f, 1.0f, 1.0f}},
        {{ W, -H,  D}, {0.0f, 1.0f, 1.0f}},
        {{-W, -H,  D}, {0.0f, 1.0f, 1.0f}}
    }};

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
            vkDestroyShaderModule(context.device, vertex_shader, nullptr);
        }

        if (fragment_shader != VK_NULL_HANDLE) {
            vkDestroyShaderModule(context.device, fragment_shader, nullptr);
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

    std::array<VkVertexInputAttributeDescription, 2> attributes{};

    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = offsetof(Vertex, position);

    attributes[1].location = 1;
    attributes[1].binding = 0;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = offsetof(Vertex, color);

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

    VkPushConstantRange push_range{};
    push_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    push_range.offset = 0;
    push_range.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo layout_info{};
    layout_info.sType =
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout_info.pushConstantRangeCount = 1;
    layout_info.pPushConstantRanges = &push_range;

    if (vkCreatePipelineLayout(
        context.device,
        &layout_info,
        nullptr,
        &pipeline_layout
    ) != VK_SUCCESS) {
        std::cerr << "Failed to create pipeline layout\n";
        vkDestroyShaderModule(context.device, vertex_shader, nullptr);
        vkDestroyShaderModule(context.device, fragment_shader, nullptr);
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

    vkDestroyShaderModule(context.device, vertex_shader, nullptr);
    vkDestroyShaderModule(context.device, fragment_shader, nullptr);

    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline: "
                  << result << '\n';
        return false;
    }

    return true;
}




Mat4 makeMVP() {
    const auto& context = graphics::internal::context;

    const float width =
        static_cast<float>(context.swapchain_extent.width);

    const float height =
        static_cast<float>(context.swapchain_extent.height);

    const float aspect = width / height;

    const float rx = state.rotation[0] * PI / 180.0f;
    const float ry = state.rotation[1] * PI / 180.0f;
    const float rz = state.rotation[2] * PI / 180.0f;

    const Mat4 model = multiply(
        translation(
            state.position[0],
            state.position[1],
            state.position[2]
        ),
        multiply(
            rotationZ(rz),
            multiply(
                rotationY(ry),
                multiply(
                    rotationX(rx),
                    scaling(
                        state.scale[0],
                        state.scale[1],
                        state.scale[2]
                    )
                )
            )
        )
    );

    const Mat4 view = translation(
        0.0f,
        0.0f,
        -state.camera_distance
    );

    Mat4 projection{};

    if (state.projection == 0) {
        projection = perspective(
            PI / 4.0f,
            aspect,
            0.1f,
            100.0f
        );
    } else {
        projection = orthographic(
            state.ortho_height * aspect,
            state.ortho_height,
            0.1f,
            100.0f
        );
    }

    return multiply(projection, multiply(view, model));
}

} 



bool initialize() {
    state = AppState{};

    if (!createGeometry()) {
        std::cerr << "Failed to create geometry\n";
        return false;
    }

    if (!createPipeline()) {
        std::cerr << "Failed to create graphics pipeline\n";
        return false;
    }

    std::cout << "Application initialized successfully\n";

    return true;
}



void shutdown() {
    auto& context = graphics::internal::context;

    if (context.device != VK_NULL_HANDLE) {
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
}




void update([[maybe_unused]] double time) {
    ImGui::Begin("Parallelepiped controls");

    ImGui::Text("Laboratory work 1");
    ImGui::Text("Variant 3: Rectangular parallelepiped");

    ImGui::Separator();

    const char* projection_names[] = {
        "Perspective",
        "Orthographic"
    };

    ImGui::Text("Projection");

    ImGui::Combo(
        "Projection type",
        &state.projection,
        projection_names,
        2
    );

    if (state.projection == 0) {
        ImGui::SliderFloat(
            "Camera distance",
            &state.camera_distance,
            3.0f,
            12.0f
        );
    } else {
        ImGui::SliderFloat(
            "Orthographic size",
            &state.ortho_height,
            3.0f,
            10.0f
        );
    }

    ImGui::Separator();

    ImGui::Text("Position");

    ImGui::SliderFloat3(
        "Position X Y Z",
        state.position,
        -3.0f,
        3.0f
    );

    ImGui::Separator();

    ImGui::Text("Rotation");

    ImGui::SliderFloat3(
        "Rotation X Y Z",
        state.rotation,
        -180.0f,
        180.0f
    );

    ImGui::Separator();

    ImGui::Text("Scale");

    ImGui::SliderFloat3(
        "Scale X Y Z",
        state.scale,
        0.1f,
        2.5f
    );

    ImGui::Separator();

    ImGui::Text("Object color");

    ImGui::ColorEdit3(
        "Tint",
        state.color
    );

    ImGui::Separator();

    if (ImGui::Button("Reset parameters")) {
        state = AppState{};
    }

    ImGui::Text("Controls update in real time.");

    ImGui::End();
}




void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;

    if (graphics_pipeline == VK_NULL_HANDLE ||
        pipeline_layout == VK_NULL_HANDLE ||
        vertex_buffer == VK_NULL_HANDLE ||
        index_buffer == VK_NULL_HANDLE) {
        return;
    }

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
    render_pass_info.renderArea.extent = context.swapchain_extent;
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

    vkCmdSetViewport(command_buffer, 0, 1, &viewport);
    vkCmdSetScissor(command_buffer, 0, 1, &scissor);

    vkCmdBindPipeline(
        command_buffer,
        VK_PIPELINE_BIND_POINT_GRAPHICS,
        graphics_pipeline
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

    PushConstants push{};
    push.mvp = makeMVP();

    push.tint[0] = state.color[0];
    push.tint[1] = state.color[1];
    push.tint[2] = state.color[2];
    push.tint[3] = 1.0f;

    vkCmdPushConstants(
        command_buffer,
        pipeline_layout,
        VK_SHADER_STAGE_VERTEX_BIT,
        0,
        sizeof(PushConstants),
        &push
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
