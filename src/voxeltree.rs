use std::collections::HashMap;
use std::fmt::Display;

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use cgmath::vec3;
use noise::{NoiseFn, Simplex};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Debug)]
pub struct SvtNode64 {
    bits: u32,      // Combines IsLeaf and ChildPtr
    child_mask_1: u32,
    child_mask_2: u32,
    _pad:u32,
}

impl SvtNode64 {
    // Getters and setters for IsLeaf (1 bit)
    fn is_leaf(&self) -> bool {
        (self.bits & 1) != 0
    }

    fn set_is_leaf(&mut self, is_leaf: bool) {
        if is_leaf {
            self.bits |= 1;
        } else {
            self.bits &= !1;
        }
    }
    fn empty() -> Self{
        Self { bits: 0, child_mask_1: 0, child_mask_2: 0 , _pad:0}
    }

    // Getters and setters for ChildPtr (31 bits)
    pub fn child_ptr(&self) -> u32 {
        self.bits >> 1
    }

    pub fn set_child_ptr(&mut self, ptr: u32) {
        self.bits = (self.bits & 1) | (ptr << 1);
    }

    // ChildMask accessors (64 bits)
    fn child_mask(&self) -> u64 {
        (self.child_mask_1 as u64) << 32 | self.child_mask_2 as u64 
    }

    fn set_child_mask(&mut self, mask: u64) {
        self.child_mask_1 = (mask >> 32) as u32;
        self.child_mask_2 = (mask & !0u32 as u64) as u32;
        

    }
}

impl std::fmt::Display for SvtNode64 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SvtNode64 {{ is_leaf: {}, child_ptr: {}, bitmask: {:#b} }}", self.is_leaf(), self.child_ptr(), self.child_mask())
    }
}

pub struct LinearIndexer3D {
    shift_xz: i32,
    shift_y: i32,
    size_xz: i32,
    size_y: i32,
    mask_xz: i32,
    mask_y: i32,
    signed: bool,
    max_area: usize,
}

impl LinearIndexer3D {
    #[inline(always)]
    pub const fn new(shift_xz: i32, shift_y: i32, signed: bool) -> Self {
        let size_xz = 1_i32 << shift_xz;
        let size_y = 1_i32 << shift_y;
        Self {
            shift_xz,
            shift_y,
            size_xz,
            size_y,
            mask_xz: size_xz - 1,
            mask_y: size_y - 1,
            max_area: (1usize << (shift_xz * 2 + shift_y)),
            signed,
        }
    }

    #[inline]
    pub const fn size(&self) -> Vector3<i32> {
        vec3(self.size_xz, self.size_y, self.size_xz)
    }

    #[inline]
    pub const fn shift(&self) -> Vector3<i32> {
        vec3(self.shift_xz, self.shift_y, self.shift_xz)
    }

    #[inline]
    pub const fn min_pos(&self) -> Vector3<i32>{
        if self.signed {
            vec3(
                -(self.size_xz >> 1),
                -(self.size_y >> 1),
                -(self.size_xz >> 1),
            )
        } else {
            vec3(0, 0, 0)
        }
    }

    #[inline]
    pub const fn max_pos(&self) -> Vector3<i32> {
        if self.signed {
            vec3(
                (self.size_xz >> 1) - 1,
                (self.size_y >> 1) - 1,
                (self.size_xz >> 1) - 1,
            )
        } else {
            vec3(self.size_xz, self.size_y, self.size_xz)
        }
    }

    #[inline]
    pub fn check_in_bounds(&self, mut pos: Vector3<i32>) -> bool {
        if self.signed {
            pos += self.size() / 2;
        }
        (pos.x >= 0 && pos.x < self.size_xz) &&
        (pos.y >= 0 && pos.y < self.size_y) &&
        (pos.z >= 0 && pos.z < self.size_xz)
    }

    #[inline]
    pub fn get_index(&self, pos: Vector3<i32>) -> usize {
        let x_part = (pos.x & self.mask_xz) as usize;
        let z_part = ((pos.z & self.mask_xz) as usize) << self.shift_xz;
        let y_part = ((pos.y & self.mask_y) as usize) << (self.shift_xz * 2);
        x_part | z_part | y_part
    }

    #[inline]
    pub fn get_pos(&self, index: usize) -> Vector3<i32>{
        let x = (index & self.mask_xz as usize) as i32;
        let z = ((index >> self.shift_xz) & self.mask_xz as usize) as i32;
        let y = ((index >> (self.shift_xz * 2)) & self.mask_y as usize) as i32;

        if self.signed {
            vec3(
                Self::sign_extend(x, self.shift_xz),
                Self::sign_extend(y, self.shift_y),
                Self::sign_extend(z, self.shift_xz),
            )
        } else {
            vec3(x, y, z)
        }
    }

    #[inline]
    fn sign_extend(val: i32, bits: i32) -> i32 {
        let sign_mask = 1_i32 << (bits - 1);
        (val ^ sign_mask) - sign_mask
    }
    #[inline]
    fn max_area(&self) -> usize{
        self.max_area
    }
}


#[derive(Debug)]
pub struct Brick{
    voxels: [u8; 8*8*8]
}

pub struct World {
    bricks: HashMap<usize, Brick>,
    world_indexer: LinearIndexer3D,
    brick_indexer: LinearIndexer3D,
}
impl World {
    pub fn new() -> Self{
        let world_indexer = LinearIndexer3D::new(12, 4, false);
        let brick_indexer = LinearIndexer3D::new(3, 3, false);
        let bricks = HashMap::new();
        //let bricks = Vec::new();

        Self { 
            bricks ,
            world_indexer,
            brick_indexer
        }
    }
    pub fn generate_default(&mut self) {
        println!("Scaling up to 'unreasonable' territory. Don't blame me if this is slow.");

        let noise_generator = Simplex::new(1337);

        // --- YOUR NEW TOY ---
        let world_size_in_bricks = 100;
        // -------------------

        let world_size_in_voxels = world_size_in_bricks * 8;

        // --- Parameters are now relative to the world size ---
        let island_center = vec3(
            world_size_in_voxels / 2,
            world_size_in_voxels / 3, // Let's not put it in the middle of the Y axis
            world_size_in_voxels / 2
        );
        let island_size = vec3(
            (world_size_in_voxels as f32 * 0.4) as i32,
            (world_size_in_voxels as f32 * 0.15) as i32,
            (world_size_in_voxels as f32 * 0.4) as i32,
        );
        
        let crater_center = vec3(
            island_center.x + island_size.x / 4,
            island_center.y + island_size.y / 3,
            island_center.z
        );
        let crater_radius = (island_size.x as f32 * 0.4) as i32;
        let crater_radius_sq = crater_radius * crater_radius;
        // ----------------------------------------------------

        let noise_scale = 0.05;

        for brick_x in 1..world_size_in_bricks {
            for brick_y in 1..world_size_in_bricks {
                for brick_z in 1..world_size_in_bricks {
                    let mut brick = Brick { voxels: [0u8; 512] };
                    let mut brick_is_not_empty = false;

                    for lx in 0..8 {
                        for ly in 0..8 {
                            for lz in 0..8 {
                                let world_pos = vec3(
                                    (brick_x * 8 + lx) as i32,
                                    (brick_y * 8 + ly) as i32,
                                    (brick_z * 8 + lz) as i32,
                                );

                                // --- Carve out the crater first ---
                                let dist_sq =
                                    (world_pos.x - crater_center.x).pow(2) +
                                    (world_pos.y - crater_center.y).pow(2) +
                                    (world_pos.z - crater_center.z).pow(2);

                                if dist_sq < crater_radius_sq {
                                    continue;
                                }

                                // --- Generate the island shape ---
                                // Wat?
                                let normalized_dist = vec3(
                                    ((world_pos.x - island_center.x) as f32 / island_size.x as f32),
                                    ((world_pos.y - island_center.y) as f32 / island_size.y as f32),
                                    ((world_pos.z - island_center.z) as f32 / island_size.z as f32),
                                );
                                
                                let falloff = normalized_dist.x.powi(2) +
                                              normalized_dist.y.powi(2) +
                                              normalized_dist.z.powi(2);
                                if falloff > 1.0 {
                                    continue;
                                }
                                
                                let noise_val = noise_generator.get([
                                    world_pos.x as f64 * noise_scale,
                                    world_pos.y as f64 * noise_scale,
                                    world_pos.z as f64 * noise_scale,
                                ]);

                                if noise_val > (falloff.sqrt() as f64 * 0.8 - 0.2) {
                                    let idx = self.brick_indexer.get_index(vec3(lx, ly, lz));
                                    brick.voxels[idx] = 1;
                                    brick_is_not_empty = true;
                                }
                            }
                        }
                    }

                    if brick_is_not_empty {
                        let brick_world_pos = vec3(brick_x, brick_y, brick_z);
                        let pos_idx = self.world_indexer.get_index(brick_world_pos);
                        self.bricks.insert(pos_idx, brick);
                    }
                }
            }
        }
        println!("Generated a 50x50x50 brick volume. Hope you have a fire extinguisher nearby.");    
    }


    pub fn mock_world(&mut self){
        let mut brick = Brick {voxels: [0;512]};
        brick.voxels[2] = 1;
        self.set(vec3(0, 0, 1), brick);
    }
    pub fn get(&self, pos: Vector3<i32>) -> Option<&Brick>{
        self.bricks.get(&self.world_indexer.get_index(pos))
        
    }
    pub fn set(&mut self, pos: Vector3<i32>, brick: Brick){
        self.bricks.insert(self.world_indexer.get_index(pos), brick);
        
    }
}

#[repr(align(64))]
struct AlignedTemp([u8;64]);

fn pack_bits64(children: &[u8; 64]) -> u64 {
    let mut mask = 0u64;
    #[allow(clippy::needless_range_loop)]
    for i in 0..64{
        if children[i] != 0{
            mask |= 1u64<<i;
        }
    }
    mask
}
fn left_pack(temp: &mut AlignedTemp, mask: u64) -> usize{
    let mut pos = 0;
    for i in 0..64 {
        if mask & (1u64 << i) != 0 {
            temp.0[pos] = temp.0[i];
            pos += 1;
        }
    }
    #[allow(clippy::needless_range_loop)]
    for i in pos..64{
        temp.0[i] = 0;
    }
    pos
}

pub fn generate_tree(node_pool: &mut Vec<SvtNode64>, leaf_data: &mut Vec<u8>, world: &World, mut scale: i32, pos: Vector3<i32>) -> SvtNode64{
    let mut node = SvtNode64::empty();
    if scale == 2{
        assert!((pos.x | pos.y | pos.z) % 4 == 0);
        let shifted = vec3(pos.x>>3, pos.y>>3, pos.z>>3);
        let brick_opt = world.get(shifted);
        if let Some(brick) = brick_opt {
            let mut temp = AlignedTemp([0;64]);
            for i in (0..64).step_by(4) {
                let ofset = world.brick_indexer.get_index(vec3(pos.x, pos.y + (i>>4 & 3), pos.z + (i>>2 & 3)));
                temp.0[i as usize..i as usize +4].copy_from_slice(&brick.voxels[ofset..ofset+4]);
            }
            println!("idx: {}, brick_pos: {:?}", world.world_indexer.get_index(shifted), shifted);
            node.set_is_leaf(true);
            node.set_child_mask(pack_bits64(&temp.0));
            let end = left_pack(&mut temp, node.child_mask());
            println!("{end}");
            node.set_child_ptr(leaf_data.len().try_into().unwrap());
            leaf_data.extend_from_slice(&temp.0[0..end]);
            println!("{node}");
            return node;
        }
        else {
            return node;
        }
    }
    scale -= 2;
    let child_ptr_start = node_pool.len();
    let mut children: Vec<SvtNode64> = Vec::new();

    for i in 0..64 {
        #[allow(clippy::identity_op)]
        let child_pos = vec3(
            (i >> 0) & 3,
            (i >> 4) & 3,
            (i >> 2) & 3,
        );
        let shifted = vec3(child_pos.x<<scale, child_pos.y<<scale, child_pos.z<<scale);
        if pos.y + shifted.y > 1 << world.world_indexer.shift_y { continue;}
        let child = generate_tree(node_pool, leaf_data, world, scale, pos + (shifted));
        if child.child_mask() != 0 {
            node.set_child_mask(node.child_mask() | 1u64 << i);
    println!("{node}");
            children.push(child);
        }
    }
    node.set_child_ptr((node_pool.len() + 1).try_into().unwrap());
    node_pool.append(&mut children);

    node
}

#[cfg(test)]
mod tests {
    use super::*;
    fn mock_world() -> World{
        let mut brick = Brick {voxels: [0;512]};
        brick.voxels[2] = 1;
        let mut world = World::new();
        world.set(vec3(0, 0, 1), brick);
        world
    }

    #[test]
    fn test_simple_tree() {
        let mut node_pool = vec![];
        let mut leaf_pool = vec![];
        let mut world = World::new();
        world.generate_default();
        let root = generate_tree(&mut node_pool, &mut leaf_pool, &world, 8, vec3(0, 0,0));
        node_pool.insert(0, root);
        println!("nodes:");
        for node in &node_pool{
            println!("{node}");
        }
        assert_eq!(node_pool.len(), 8);
    }

}
