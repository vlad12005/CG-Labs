
#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_color;

layout(set = 0, binding = 0) uniform UniformData {
    mat4 model;
    mat4 view;
    mat4 projection;

    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color_intensity;
    vec4 ambient_color_intensity;
    vec4 albedo;
    vec4 specular_color_shininess;
} ubo;

layout(location = 0) out vec3 fragment_position;
layout(location = 1) out vec3 fragment_normal;
layout(location = 2) out vec3 fragment_color;

void main() {
    vec4 world_position = ubo.model * vec4(in_position, 1.0);

    fragment_position = world_position.xyz;

    mat3 normal_matrix = transpose(inverse(mat3(ubo.model)));
    fragment_normal = normalize(normal_matrix * in_normal);

    fragment_color = in_color;

    gl_Position =
        ubo.projection *
        ubo.view *
        world_position;
}
