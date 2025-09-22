@group(0) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> screen_size: vec2<f32>;

@group(1) @binding(0) var<storage, read> camera: CameraParams;
@group(1) @binding(1) var<storage, read> node_pool: array<u32>;
@group(1) @binding(2) var<storage, read> leaf_pool: array<u32>;

@compute
@workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let texture_pos = vec2<i32>(gid.xy); 
    let root_node = node_pool[0];
    let first_leaf = leaf_pool[0];

    let uv_0_1 = (vec2<f32>(gid.xy) + 0.5) / screen_size;
    let uv_centered = uv_0_1 * 2.0 - vec2<f32>(1.0, 1.0);

    let aspect = screen_size.x / screen_size.y;

    let uv = vec2<f32>(
        uv_centered.x * aspect, 
        uv_centered.y           
    );

    var ray_origin: vec3<f32>;
    var ray_dir: vec3<f32>;
    
    get_primary_ray(uv, &ray_origin, &ray_dir);

    textureStore(output_texture, texture_pos, vec4<f32>(ray_dir, 1.0));
}

fn get_primary_ray(uv: vec2<f32>, pos: ptr<function, vec3<f32>>, dir: ptr<function, vec3<f32>>) {
    // Convert square UV [0, >1] to NDC [-1, 1] (Vulkan Y-down)
    let ndc_x = (2.0 * uv.x) - 1.0;  // Assuming UV.x: 0=left, 1=center, >1=right
    let ndc_y = 1.0 - (2.0 * uv.y);  // Y flip for Vulkan clip space
    
    // Unproject far plane: NDC point at z=1 (clip space) through this "pixel"
    let far_clip = vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    
    // Back to eye space (camera-relative)
    let far_eye = camera.inv_proj_mat * far_clip;
    let dir_eye = normalize(far_eye.xyz / far_eye.w);  // Direction from camera, z-forward
    
    // Transform direction to world space (keep w=0 for pure direction)
    let dir_world = (camera.inv_view_mat * vec4<f32>(dir_eye, 0.0)).xyz;
    
    // Set outputs
    *pos = camera.cam_pos;  // Primary ray starts at camera
    *dir = normalize(dir_world);  // Normalize in world space
}

fn ray_cast(origin: vec3<f32>, dir: vec3<f32>) -> HitInfo{
    var hit = HitInfo(false);

    return hit;
}
struct CameraParams {
    inv_proj_mat: mat4x4<f32>,   // Inverse projection for unprojection
    inv_view_mat: mat4x4<f32>,   // Inverse view for world transform
    cam_pos: vec3<f32>,
    padding: f32,
};


struct HitInfo{
    hit: bool
}

struct SceneParams {
    cam_pos: vec3<f32>,
    proj_mat: mat4x4<f32>
}

struct SvtNode64 {
    packed_data_0: u32,
    packed_data_1: u32, 
    packed_data_2: u32,
};

fn node_is_leaf(node: SvtNode64) -> bool {
    return (node.packed_data_0 & 1u) != 0u;
}

fn node_child_ptr(node: SvtNode64) -> u32 {
    return node.packed_data_0 >> 1u;
}

fn node_child_mask(node: SvtNode64) -> vec2<u32> {
    return vec2<u32>(node.packed_data_1, node.packed_data_2);
}
