@group(0) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> screen_size: vec2<f32>;

@group(1) @binding(0) var<storage, read> camera: CameraParams;
@group(1) @binding(1) var<storage, read> node_pool: array<SvtNode64>;
@group(1) @binding(2) var<storage, read> leaf_pool: array<u32>;


const EPSILON: f32 = 0.0001;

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

    var hit = simple_ray_cast(ray_origin, ray_dir);
    if hit.hit {
        textureStore(output_texture, texture_pos, vec4<f32>(hit.comp_time, 1.0));
    }
    else{
        textureStore(output_texture, texture_pos, vec4<f32>((ray_dir + 1.0) / 2.0 * hit.comp_time, 1.0));
    }
    //textureStore(output_texture, texture_pos, vec4<f32>(hit.comp_time, 1.0));
        //textureStore(output_texture, texture_pos, vec4<f32>(floor_scale(vec3<f32>(1.2, 1.1, 1.3), 22u) - 1., 1.0));
}

fn get_primary_ray(uv: vec2<f32>, pos: ptr<function, vec3<f32>>, dir: ptr<function, vec3<f32>>) {
    let focal_offset = uv * camera.focal_length;
    let plane_point = camera.origin + camera.forward * camera.focal_length + 
                      camera.right * focal_offset.x + camera.up * focal_offset.y;
 
    *pos = camera.origin.xyz;
    *dir = normalize(plane_point - camera.origin).xyz;
}


fn simple_ray_cast(old_origin: vec3<f32>, dir: vec3<f32>) -> HitInfo{
    var hit = HitInfo(false, 0.0, vec3<f32>(0.));

    var mirror_mask = 0u;
    if dir.x > 0.0 {mirror_mask |= 3u << 0u;}
    if dir.y > 0.0 {mirror_mask |= 3u << 4u;}
    if dir.z > 0.0 {mirror_mask |= 3u << 2u;}

    let origin = get_mirrored_pos(old_origin,dir, true);
    var pos = clamp(origin, vec3<f32>(1.0), vec3<f32>(1.999999));
    let inv_dir = 1.0 / -abs(dir);
    //var pos = origin;

    var stack: array<u32, 11>;
    var scale_exp = 21u;

    var node_idx = 0u;
    var node = node_pool[node_idx];

    for (var i =0; i<256; i+=1) {
        var child_idx = get_node_cell_index(pos, scale_exp) ^ mirror_mask;
        hit.comp_time += 0.01;

        while (!node_is_leaf(node) && has_child(node, child_idx)){
            hit.comp_time += 0.1;
            stack[scale_exp >> 1u] = node_idx;
            node_idx = node_child_ptr(node) + popcnt_mask(node, child_idx);
            node = node_pool[node_idx];

            scale_exp -=2u;
            child_idx = get_node_cell_index(pos, scale_exp) ^ mirror_mask;
        }
        if (node_is_leaf(node) && has_child(node, child_idx)) {
            hit.comp_time = vec3<f32>(0.);
            break;
        }

        var adv_scale_exp = scale_exp;
        let mask = node_child_mask(node); // .x is high bits, .y is low bits
        let shift = child_idx & 0x2Au;

        // Emulate a 64-bit right shift, because u64 is apparently black magic.
        // We only need the lower 32 bits of the result for the final check.
        let shifted_low_bits = select(
            mask.x >> (shift - 32u),                      // if shift >= 32
            (mask.y >> shift) | (mask.x << (32u - shift)), // if shift < 32
            shift < 32u
        );

        if ((shifted_low_bits & 0x00330033u) == 0u) {
            adv_scale_exp += 1u;
        }


        let cell_min = floor_scale(pos, adv_scale_exp);
        let side_dist = (cell_min - origin) * inv_dir;

        let tmax = min(min(side_dist.x, side_dist.y), side_dist.z);

        let neighbor_max = vec3_as_i32(cell_min) + select(vec3<i32>((1i << adv_scale_exp) - 1), vec3<i32>(-1), vec3<f32>(tmax) == side_dist);
        pos = min(origin - abs(dir) * tmax, vec3_as_f32_from_i32(neighbor_max));

        let diff_pos = vec3_as_u32(pos) ^ vec3_as_u32(cell_min);
        let diff_exp = first_bit_high_u32((diff_pos.x | diff_pos.y | diff_pos.z) & 0xFFAAAAAAu);
        if diff_exp > scale_exp {
            scale_exp = diff_exp;
            if diff_exp > 21u {break;}

            node_idx = stack[scale_exp >> 1u];
            node = node_pool[node_idx];
        }
    }

    if node_is_leaf(node) && scale_exp <= 21u{
        pos = get_mirrored_pos(pos, dir, false);
        let child_idx = get_node_cell_index(pos, scale_exp);
        hit.hit = true;
        hit.comp_time = pos-1.0;
        hit.comp_time = vec3<f32>(1.0);
    }

    return hit;
}



fn first_bit_high_u32(in: u32) -> u32 {
    let i = 31u - countLeadingZeros(in);
    return i;
}
fn vec3_as_u32(pos: vec3<f32>) -> vec3<u32> {
    return vec3<u32>(bitcast<u32>(pos.x), bitcast<u32>(pos.y), bitcast<u32>(pos.z));
}
fn vec3_as_i32(pos: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(bitcast<i32>(pos.x), bitcast<i32>(pos.y), bitcast<i32>(pos.z));
}

fn vec3_as_f32(pos: vec3<u32>) -> vec3<f32> {
    return vec3<f32>(bitcast<f32>(pos.x), bitcast<f32>(pos.y), bitcast<f32>(pos.z));
}
fn vec3_as_f32_from_i32(pos: vec3<i32>) -> vec3<f32> {
    return vec3<f32>(bitcast<f32>(pos.x), bitcast<f32>(pos.y), bitcast<f32>(pos.z));
}



fn get_mirrored_pos(pos: vec3<f32>, dir: vec3<f32>, range_check: bool) -> vec3<f32> {
    var mirrored = vec3_as_f32(vec3_as_u32(pos) ^ vec3<u32>(0x7FFFFFu));
    if range_check && (any(pos < vec3<f32>(1.0)) || any(pos > vec3<f32>(2.0))) {mirrored = 3.0 - pos;}
    return select(pos, mirrored, dir > vec3<f32>(0.0));
}


fn intersectAABB(origin: vec3<f32>, inv_dir: vec3<f32>, bb_min: vec3<f32>, bb_max: vec3<f32>) -> vec2<f32> {
    var t0 = (bb_min - origin) * inv_dir;
    var t1 = (bb_max -origin) * inv_dir;
    let tmp = t0;
    t0 = min(tmp, t1); t1 = max(tmp, t1);
    
    let tmin = max(max(t0.x, t0.y), t0.z);
    let tmax = max(max(t1.x, t1.y), t1.z);
    return vec2<f32>(tmin, tmax);
}


fn get_node_cell_index(pos: vec3<f32>, scale_exp: u32) -> u32 {
    let cell_pos = (vec3_as_u32(pos) >> vec3<u32>(scale_exp)) & vec3<u32>(3u);
    
    return cell_pos.x + cell_pos.z * 4u + cell_pos.y * 16u;
}

fn floor_scale(pos: vec3<f32>, scale_exp: u32) -> vec3<f32> {
    let mask = (~0u) << scale_exp;
    return vec3_as_f32(vec3_as_u32(pos) & vec3<u32>(mask));
}


fn has_child(node: SvtNode64, child_idx: u32) -> bool {
    let mask_low = node_child_mask(node).y;
    let mask_high = node_child_mask(node).x;

    if (child_idx >= 32u) {
        return ((mask_high >> (child_idx - 32u)) & 1u) != 0u;
    } else {
        return ((mask_low >> child_idx) & 1u) != 0u;
    }
}


fn popcnt_mask(node: SvtNode64, width: u32) -> u32 {
     let mask_low = node_child_mask(node).y; // Your low 32 bits
    let mask_high = node_child_mask(node).x; // Your high 32 bits
    var count: u32 = 0u;

    if (width >= 32u) {
        count += countOneBits(mask_low); // Count all bits in the low 32
        let remaining_width = width - 32u;
        let high_bit_limit_mask = (1u << remaining_width) - 1u;
        count += countOneBits(mask_high & high_bit_limit_mask);
    } else {
        let low_bit_limit_mask = (1u << width) - 1u;
        count += countOneBits(mask_low & low_bit_limit_mask);
    }
    return count;
}


struct CameraParams {
    origin: vec4<f32>,
    forward: vec4<f32>,
    right: vec4<f32>,
    up: vec4<f32>,
    focal_length: f32,
}


struct HitInfo{
    hit: bool,
    tmax: f32,
    comp_time: vec3<f32>,
}

struct SceneParams {
    cam_pos: vec3<f32>,
    proj_mat: mat4x4<f32>
}

struct SvtNode64 {
    bits: u32,
    child_mask_1: u32,
    child_mask_2: u32,
    _pad:u32,
};

fn node_is_leaf(node: SvtNode64) -> bool {
    return (node.bits & 1u) != 0u;
}

fn node_child_ptr(node: SvtNode64) -> u32 {
    return node.bits >> 1u;
}

fn node_child_mask(node: SvtNode64) -> vec2<u32> {
    return vec2<u32>(node.child_mask_1, node.child_mask_2);
}
