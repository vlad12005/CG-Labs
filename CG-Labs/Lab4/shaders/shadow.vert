#version 450
layout(location=0) in vec3 in_position;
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
void main() {
    gl_Position=ubo.light_view_projection*ubo.model*vec4(in_position,1.0);
}
