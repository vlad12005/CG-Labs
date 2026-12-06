
#version 450

layout(location = 0) in vec3 fragment_position;
layout(location = 1) in vec3 fragment_normal;
layout(location = 2) in vec3 fragment_color;

layout(location = 0) out vec4 out_color;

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

void main() {
    vec3 normal = normalize(fragment_normal);

    vec3 light_dir = normalize(-ubo.light_direction.xyz);

    vec3 view_dir = normalize(
        ubo.camera_position.xyz - fragment_position
    );

   
    vec3 ambient =
        ubo.ambient_color_intensity.rgb *
        ubo.ambient_color_intensity.a;

 
    float diffuse_factor = max(dot(normal, light_dir), 0.0);

    vec3 diffuse =
        ubo.light_color_intensity.rgb *
        ubo.light_color_intensity.a *
        diffuse_factor;


    vec3 halfway_dir = normalize(light_dir + view_dir);

    float specular_factor = 0.0;

    if (diffuse_factor > 0.0) {
        specular_factor = pow(
            max(dot(normal, halfway_dir), 0.0),
            ubo.specular_color_shininess.a
        );
    }

    vec3 specular =
        ubo.specular_color_shininess.rgb *
        specular_factor *
        ubo.light_color_intensity.rgb *
        ubo.light_color_intensity.a;

    
    vec3 base_color = fragment_color * ubo.albedo.rgb;

    vec3 result =
        base_color * (ambient + diffuse) +
        specular;

    out_color = vec4(clamp(result, 0.0, 1.0), 1.0);
}
