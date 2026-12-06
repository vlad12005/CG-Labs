#version 450
layout(location=0) in vec3 in_position;
layout(location=1) in vec3 in_normal;
layout(location=2) in vec2 in_uv;

layout(std140,set=0,binding=0) uniform UniformData {
    mat4 model;
    mat4 view;
    mat4 projection;
    mat4 light_view_projection;
    vec4 camera_position;
    vec4 light_direction;
    vec4 light_color_intensity;
    vec4 ambient_color_intensity;
    vec4 albedo;
    vec4 specular_color_shininess;
} ubo;

layout(location=0) out vec3 fragment_position;
layout(location=1) out vec3 fragment_normal;
layout(location=2) out vec2 fragment_uv;
#ifdef LAB4_SHADOWS
layout(location=3) out vec4 fragment_light_position;
#endif

void main() {
    vec4 world_position=ubo.model*vec4(in_position,1.0);
    fragment_position=world_position.xyz;
    fragment_normal=normalize(transpose(inverse(mat3(ubo.model)))*in_normal);
    fragment_uv=in_uv;
#ifdef LAB4_SHADOWS
    fragment_light_position=ubo.light_view_projection*world_position;
#endif
    gl_Position=ubo.projection*ubo.view*world_position;
}
