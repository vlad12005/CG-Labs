#version 450
layout(location=0) in vec3 fragment_position;
layout(location=1) in vec3 fragment_normal;
layout(location=2) in vec2 fragment_uv;
#ifdef LAB4_SHADOWS
layout(location=3) in vec4 fragment_light_position;
#endif
layout(location=0) out vec4 out_color;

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
layout(set=0,binding=1) uniform sampler2D albedo_texture;
#ifdef LAB4_SHADOWS
layout(set=0,binding=2) uniform sampler2DShadow shadow_map;
#endif

void main() {
    vec3 n=normalize(fragment_normal);
    vec3 incoming=-ubo.light_direction.xyz;
    vec3 light_dir=length(incoming)>0.00001 ? normalize(incoming) : vec3(0.0,1.0,0.0);
    vec3 view_dir=normalize(ubo.camera_position.xyz-fragment_position);
    vec3 halfway=normalize(light_dir+view_dir);
    float diffuse_factor=max(dot(n,light_dir),0.0);
    float specular_factor=diffuse_factor>0.0
        ? pow(max(dot(n,halfway),0.0),ubo.specular_color_shininess.a)
        : 0.0;
    vec3 ambient=ubo.ambient_color_intensity.rgb*ubo.ambient_color_intensity.a;
    vec3 diffuse=ubo.light_color_intensity.rgb*ubo.light_color_intensity.a*diffuse_factor;
    vec3 specular=ubo.specular_color_shininess.rgb*specular_factor
        *ubo.light_color_intensity.rgb*ubo.light_color_intensity.a;
    float visibility=1.0;
#ifdef LAB4_SHADOWS
    vec3 p=fragment_light_position.xyz/fragment_light_position.w;
    vec2 uv=p.xy*0.5+0.5;
    if(uv.x>=0.0&&uv.x<=1.0&&uv.y>=0.0&&uv.y<=1.0&&p.z>=0.0&&p.z<=1.0) {
        visibility=texture(shadow_map,vec3(uv,p.z-0.00035));
    }
#endif
    vec3 base_color=texture(albedo_texture,fragment_uv).rgb*ubo.albedo.rgb;
    vec3 result=base_color*(ambient+visibility*diffuse)+visibility*specular;
    out_color=vec4(clamp(result,0.0,1.0),1.0);
}
