use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use cgmath::vec3;

#[repr(packed, C)]
#[derive(Copy, Clone, Pod, Zeroable, Debug)]
pub struct SvtNode64 {
    bits: u32,      // Combines IsLeaf and ChildPtr
    child_mask: u64,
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
        Self { bits: 0, child_mask: 0 }
    }

    // Getters and setters for ChildPtr (31 bits)
    fn child_ptr(&self) -> u32 {
        self.bits >> 1
    }

    fn set_child_ptr(&mut self, ptr: u32) {
        self.bits = (self.bits & 1) | (ptr << 1);
    }

    // ChildMask accessors (64 bits)
    fn child_mask(&self) -> u64 {
        self.child_mask
    }

    fn set_child_mask(&mut self, mask: u64) {
        self.child_mask = mask;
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
struct Brick{
    voxels: [u8; 8*8*8]
}

pub struct World {
    bricks: HashMap<usize, Brick>,
    world_indexer: LinearIndexer3D,
    brick_indexer: LinearIndexer3D,
}
impl World {
    pub fn new() -> Self{
        let world_indexer = LinearIndexer3D::new(8, 4, false);
        let brick_indexer = LinearIndexer3D::new(3, 3, false);
        let bricks = HashMap::new();
        //let bricks = Vec::new();

        Self { 
            bricks ,
            world_indexer,
            brick_indexer
        }
    }
    pub fn generate_default(&mut self){
        let mut brick1 = Brick { 
            voxels: [0u8; 512]
        };
        
        // Fill a 4x4x4 corner pattern in the 8x8x8 brick
        // This will create a predictable child mask: first 16 bits set (4x4 base layer)
        for y in 0..4 {
            for x in 0..4 {
                for z in 0..4 {
                    let idx = self.brick_indexer.get_index(vec3(x, y, z));
                    brick1.voxels[idx] = 42; // some non-zero value
                }
            }
        }

        println!("{brick1:?}");
        // The rest stays 0 - this will test your mask and left_pack properly
        
        // Brick at world pos (8,0,0) - sparse pattern for mask testing
        let mut brick2 = Brick { 
            voxels: [0u8; 512]
        };
        
        // Just a few scattered voxels to get a non-contiguous mask
        brick2.voxels[0] = 1;      // (0,0,0)
        brick2.voxels[63] = 2;     // (7,0,7) - edge case
        brick2.voxels[256] = 3;    // (0,4,0) - middle layer
        brick2.voxels[511] = 4;    // (7,7,7) - opposite corner
        
        println!("{brick2:?}");
        // Convert world positions to hashmap keys
        let pos1_idx = self.world_indexer.get_index(vec3(0, 0, 0));
        let pos2_idx = self.world_indexer.get_index(vec3(1, 0, 0));
        
        self.bricks.insert(pos1_idx, brick1);
        self.bricks.insert(pos2_idx, brick2);
    }
    fn get(&self, pos: Vector3<i32>) -> Option<&Brick>{
        self.bricks.get(&self.world_indexer.get_index(pos))
        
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
        let shifted = vec3(pos.x<<3, pos.y<<3, pos.z<<3);

        let brick_opt = world.get(shifted);
        if let Some(brick) = brick_opt {
            let mut temp = AlignedTemp([0;64]);
            for i in (0..64).step_by(4) {
                let ofset = world.brick_indexer.get_index(vec3(pos.x, pos.y + (i>>4 & 3), pos.z + (i>>2 & 3)));
                temp.0[i as usize..i as usize +4].copy_from_slice(&brick.voxels[ofset..ofset+4]);
            }
            node.set_is_leaf(true);
            node.set_child_mask(pack_bits64(&temp.0));
            let end = left_pack(&mut temp, node.child_mask());
            node.set_child_ptr(leaf_data.len().try_into().unwrap());
            leaf_data.extend_from_slice(&temp.0[0..end]);
            return node;
        }
        else {
            return node;
        }
    }
    scale -= 2;
    let mut children: Vec<SvtNode64> = Vec::new();

    for i in 0..64 {
        let child_pos = vec3(
            (i) & 3,
            (i >> 4) & 3,
            (i >> 2) & 3,
        );
        let shifted = vec3(child_pos.x<<scale, child_pos.y<<scale, child_pos.z<<scale);
        let child = generate_tree(node_pool, leaf_data, world, scale, pos + (shifted));
        if child.child_mask() != 0 {
            node.set_child_mask(node.child_mask() | 1u64 << i);
            children.push(child);
        }
    }
    node.set_child_ptr(node_pool.len().try_into().unwrap());
    node_pool.append(&mut children);

    node
}

pub fn test_tree_builder() {
    let mut node_pool = Vec::new();
    let mut leaf_data = Vec::new();
    let mut world = World::new();
    world.generate_default();

    // Test first brick leaf
    let leaf_node1 = generate_tree(&mut node_pool, &mut leaf_data, &world, 4, vec3(0,0,0));
    println!("{:#?}", leaf_data);

    // Should have mask with exactly 16 bits set, leaf_data.len() == 16
    //assert_eq!(leaf_data.len(), 16);
    //assert_eq!(leaf_node1.child_mask().count_ones(), 16u32);

    // Test second brick
    //leaf_data.clear();
    //let leaf_node2 = generate_tree(&mut node_pool, &mut leaf_data, &world, 2, IVec3::new(8,0,0));
    //println!("Leaf 2 - mask: {:b}, ptr: {}, is_leaf: {}", 
    //    leaf_node2.child_mask(), leaf_node2.child_ptr(), leaf_node2.is_leaf());

    // Should have exactly 4 bits set, leaf_data.len() == 4
    //assert_eq!(leaf_data.len(), 4);
    //assert_eq!(leaf_node2.child_mask().count_ones(), 4u32);
}
