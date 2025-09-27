struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) fs_uv: vec2<f32>, 
}

@vertex
fn vs_main(
    @builtin(vertex_index) in_vertex_index: u32
) -> VertexOutput {
    var out: VertexOutput;
    if in_vertex_index == 0u { 
        out.clip_position = vec4<f32>(-1.0, -1.0, 0.0, 1.0); 
        out.fs_uv = vec2<f32>(0.0, 0.0); 
    } else if in_vertex_index == 1u { 
        out.clip_position = vec4<f32>(3.0, -1.0, 0.0, 1.0); 
        out.fs_uv = vec2<f32>(2.0, 0.0); 
    } else { 
        out.clip_position = vec4<f32>(-1.0, 3.0, 0.0, 1.0); 
        out.fs_uv = vec2<f32>(0.0, 2.0); 
    }
    return out;
}

@group(0) @binding(0)
var my_texture: texture_2d<f32>; 

@group(0) @binding(1)
var my_sampler: sampler;

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let color = textureSample(my_texture, my_sampler, in.fs_uv); 
    return linear_to_gamma(color);

}

fn linear_to_gamma(color: vec4<f32>) -> vec4<f32> {
    return sqrt(color);
}
