@group(0) @binding(0) var output_texture: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(1) var<storage, read> screen_size: vec2<f32>;

@group(1) @binding(0) var<storage, read> camera: CameraParams;
@group(1) @binding(1) var<storage, read> palette: array<Material>;
@group(1) @binding(5) var<storage, read> node_pool: array<SvtNode64>;
@group(1) @binding(6) var<storage, read> leaf_pool: array<u32>;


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

    var seed = gid.x * 133721389u + gid.y * 4206909812u;
    seed += bitcast<u32>(camera.origin.x) | bitcast<u32>(camera.origin.y);
    if seed == 0u{
        seed = 1u;
    }

    let uv = vec2<f32>(
        uv_centered.x * aspect, 
        uv_centered.y           
    );
    let rpp = 5;
    
    var color = vec4<f32>(0.0);

    for (var i = 0; i < rpp; i+= 1){
        color += ray_color(uv, &seed);
    }
    color /= f32(rpp);

    textureStore(output_texture, texture_pos, color);
    //textureStore(output_texture, texture_pos, vec4<f32>(hit.comp_time, 1.0));
        //textureStore(output_texture, texture_pos, vec4<f32>(floor_scale(vec3<f32>(1.2, 1.1, 1.3), 22u) - 1., 1.0));
}

fn get_primary_ray(uv: vec2<f32>, pos: ptr<function, vec3<f32>>, dir: ptr<function, vec3<f32>>, rng_seed: ptr<function, u32>) {
    let jitter = (camera.up.xyz * rand_mod_seed(rng_seed) + camera.right.xyz * rand_mod_seed(rng_seed)) * 0.000;
    *pos = camera.origin.xyz + jitter;
    let focal_offset = uv * camera.focal_length;
    let plane_point = vec4<f32>(*pos, 0.0) + camera.forward * camera.focal_length + 
                      camera.right * focal_offset.x + camera.up * focal_offset.y;

    *dir = normalize(plane_point - camera.origin).xyz;
}

fn rand_mod_seed(rng_state: ptr<function, u32>) -> f32 {
    // Dereference the pointer to work with the value
    var state = *rng_state;

    // The actual PRNG bit-magic. Don't ask, it just works.
    // Black magic
    state ^= (state << 13u);
    state ^= (state >> 17u);
    state ^= (state << 5u);

    // Shove the new state back into the memory the pointer points to
    *rng_state = state;

    // Convert the glorious u32 mess into a respectable [-1.0, 1.0] float.
    // We divide by the max u32 value to get [0, 1], then scale to [-1, 1].
    return (f32(state) / f32(0xFFFFFFFFu));
}


fn ray_color(uv: vec2<f32>, rng_state: ptr<function, u32>) -> vec4<f32>{
    var ray_pos: vec3<f32>;
    var ray_dir: vec3<f32>;
    get_primary_ray(uv, &ray_pos, &ray_dir, rng_state);

    var throughput = vec4<f32>(1.0);
    var radiance = vec4<f32>(0.0);
    for (var i = 0; i<4; i+=1){
        let hit = simple_ray_cast(ray_pos, ray_dir);
        //radiance += hit.comp_time.xyzz;
        if hit.hit {
            let mat = palette[hit.material_idx];
            throughput *= mat.color;
            //throughput *= hit.comp_time.xyzz;
            radiance += throughput * mat.emmision;
            ray_dir = normalize(hit.normal + get_random_sphere(rng_state));
            ray_pos = hit.pos + hit.normal * 0.00001;
            //return vec4<f32>(hit.comp_time, 1.0);
            //return vec4<f32>(rand_mod_seed(rng_state));
        }
        else {
            ray_dir = normalize(hit.normal + get_random_sphere(rng_state));
            radiance += throughput * get_sky_color(ray_dir);
            break;
        }
    }

    return radiance;
}

fn get_sky_color(dir: vec3<f32>) -> vec4<f32>{
    return vec4<f32>(0.1);
}

fn get_random_normal(rng_state: ptr<function, u32>) -> f32{
    let theta = 2.0 * 3.1415926 * rand_mod_seed(rng_state);
    let rho = sqrt(-2.0 * log(rand_mod_seed(rng_state)));
    return rho * cos(theta);
}
fn get_random_sphere(rng_state: ptr<function, u32>) -> vec3<f32>{
    return normalize(vec3<f32>(
        get_random_normal(rng_state),
        get_random_normal(rng_state),
        get_random_normal(rng_state)
    ));
}


fn simple_ray_cast(old_origin: vec3<f32>, dir: vec3<f32>) -> HitInfo{
    var hit = HitInfo();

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

    var side_dist: vec3<f32>;

    for (var i =0; i<256; i+=1) {
        var child_idx = get_node_cell_index(pos, scale_exp) ^ mirror_mask;

        while (!node_is_leaf(node) && has_child(node, child_idx)){
            hit.comp_time += 0.1;
            stack[scale_exp >> 1u] = node_idx;
            node_idx = node_child_ptr(node) + popcnt_mask(node, child_idx);
            node = node_pool[node_idx];

            scale_exp -=2u;
            child_idx = get_node_cell_index(pos, scale_exp) ^ mirror_mask;
        }
        if (node_is_leaf(node) && has_child(node, child_idx)) {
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
        side_dist = (cell_min - origin) * inv_dir;

        let tmax = min(min(side_dist.x, side_dist.y), side_dist.z);

        let neighbor_max = vec3_as_i32(cell_min) + select(
            vec3<i32>((1i << adv_scale_exp) - 1), 
            vec3<i32>(-1), 
            vec3<f32>(tmax) == side_dist);
        pos = min(origin - abs(dir) * tmax, vec3_as_f32_from_i32(neighbor_max));

        let diff_pos = vec3_as_u32(pos) ^ vec3_as_u32(cell_min);
        let diff_exp = first_bit_high_u32((diff_pos.x | diff_pos.y | diff_pos.z) & 0xFFAAAAAAu);
        if diff_exp > scale_exp {
            scale_exp = diff_exp;
            if diff_exp > 21u {
                break;
            }

            node_idx = stack[scale_exp >> 1u];
            node = node_pool[node_idx];
        }
    }

    if node_is_leaf(node) && scale_exp <= 21u{
        pos = get_mirrored_pos(pos, dir, false);
        
        hit.hit = true;
        hit.pos = pos;

        let tmax = min(min(side_dist.x, side_dist.y), side_dist.z);
        let side_mask = vec3<f32>(tmax) >= side_dist;
        if !any(side_mask){
            hit.comp_time = vec3<f32>(1.0, 0.0, 0.0);
        }
        //hit.comp_time = side_dist - vec3<f32>(tmax);
        hit.comp_time = pos - 1.0;

        hit.normal = select(vec3<f32>(0.0), -sign(dir), side_mask);
        //hit.comp_time = (hit.normal + 1.0) / 2.0;

        let child_idx = get_node_cell_index(pos, scale_exp);
        let leaf_idx = node_child_ptr(node) + popcnt_mask(node, child_idx);
        hit.material_idx = get_voxel_data(leaf_idx);

        //hit.comp_time = vec3<f32>(side_dist);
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
    if range_check && (any(pos < vec3<f32>(1.0)) || any(pos >= vec3<f32>(2.0))) {mirrored = 3.0 - pos;}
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

struct Material {
    color: vec4<f32>,
    emmision: vec4<f32>,
    roughness: f32,
}


struct HitInfo{
    hit: bool,
    material_idx: u32,
    comp_time: vec3<f32>,
    normal: vec3<f32>,
    pos: vec3<f32>
}

struct SceneParams {
    cam_pos: vec3<f32>,
    proj_mat: mat4x4<f32>
}

struct SvtNode64 {
    bits: u32,
    child_mask_1: u32,
    child_mask_2: u32,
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

fn get_voxel_data(i: u32) -> u32{
    let coarse = i >> 2u;
    let in_id = i % 4u;
    let data_raw = leaf_pool[coarse];
    let data = (data_raw >> (in_id * 8u)) & 0xFFu;
    return data;
}
