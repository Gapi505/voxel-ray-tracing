use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use cgmath::vec3;

use crate::world;
use crate::world::World;

#[derive(serde::Serialize, serde::Deserialize)]
pub struct TreePools {
    pub node_pool: Vec<SvtNode64>,
    pub leaf_pool: Vec<u8>,
    pub mat: Vec<world::MaterialGPU>,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable, Debug, serde::Deserialize, serde::Serialize)]
pub struct SvtNode64 {
    bits: u32,      // Combines IsLeaf and ChildPtr
    child_mask_1: u32,
    child_mask_2: u32,
}

impl SvtNode64 {
    // Getters and setters for IsLeaf (1 bit)
    #[inline(always)]
    fn is_leaf(&self) -> bool {
        (self.bits & 1) != 0
    }

    #[inline(always)]
    fn set_is_leaf(&mut self, is_leaf: bool) {
        if is_leaf {
            self.bits |= 1;
        } else {
            self.bits &= !1;
        }
    }
    fn empty() -> Self{
        Self { bits: 0, child_mask_1: 0, child_mask_2: 0}
    }

    // Getters and setters for ChildPtr (31 bits)
    #[inline(always)]
    pub fn child_ptr(&self) -> u32 {
        self.bits >> 1
    }

    #[inline(always)]
    pub fn set_child_ptr(&mut self, ptr: u32) {
        self.bits = (self.bits & 1) | (ptr << 1);
    }

    // ChildMask accessors (64 bits)
    #[inline(always)]
    fn child_mask(&self) -> u64 {
        (self.child_mask_1 as u64) << 32 | self.child_mask_2 as u64 
    }
    #[inline(always)]
    fn is_child_mask_empty(&self) -> bool{
        self.child_mask_1 == 0 && self.child_mask_2 == 0
    }

    #[inline(always)]
    fn set_child_mask(&mut self, mask: u64) {
        self.child_mask_1 = (mask >> 32) as u32;
        self.child_mask_2 = (mask & !0u32 as u64) as u32;
    }
}

#[inline(always)]
pub fn pack_vec_u8_vec_u32(data: &[u8]) -> Vec<u32> {
    let mut padded_data = data.to_vec();
    padded_data.extend(0..(4 - padded_data.len()%4) as u8);
    let mut packed_u32 = Vec::new();
    for chunk in padded_data.chunks_exact(4){
        let val = 
        (chunk[0] as u32)|
        ((chunk[1] as u32) << 8) |
        ((chunk[2] as u32) << 16) |
        ((chunk[3] as u32) << 24);
        packed_u32.push(val);
    }
    packed_u32
}

impl std::fmt::Display for SvtNode64 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SvtNode64 {{ is_leaf: {}, child_ptr: {}, bitmask: {:#b} }}", self.is_leaf(), self.child_ptr(), self.child_mask())
    }
}

#[allow(unused)]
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

#[allow(unused)]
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
fn left_pack(temp: &mut [u8; 64], mask: u64) -> usize{
    let mut pos = 0;
    for i in 0..64 {
        if mask & (1u64 << i) != 0 {
            temp[pos] = temp[i];
            pos += 1;
        }
    }
    #[allow(clippy::needless_range_loop)]
    for i in pos..64{
        temp[i] = 0;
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
            let mut temp = [0;64];
            for i in (0..64).step_by(4) {
                let ofset = world.brick_indexer.get_index(vec3(pos.x, pos.y + (i>>4 & 3), pos.z + (i>>2 & 3)));
                temp[i as usize..i as usize +4].copy_from_slice(&brick.voxels[ofset..ofset+4]);
            }
            node.set_is_leaf(true);
            node.set_child_mask(pack_bits64(&temp));
            let end = left_pack(&mut temp, node.child_mask());
            node.set_child_ptr(leaf_data.len().try_into().unwrap());
            leaf_data.extend_from_slice(&temp[0..end]);
            return node;
        }
        else {
            return node;
        }
    }
    scale -= 2;
    let mut children: Vec<SvtNode64> = Vec::new();

    for i in 0..64 {
        #[allow(clippy::identity_op)]
        let child_pos = vec3(
            (i >> 0) & 3,
            (i >> 4) & 3,
            (i >> 2) & 3,
        );
        let shifted = vec3(child_pos.x<<scale, child_pos.y<<scale, child_pos.z<<scale);
        if (pos.y) + shifted.y > world.world_indexer.max_pos().y { break;}
        let child = generate_tree(node_pool, leaf_data, world, scale, pos + (shifted));
        if !child.is_child_mask_empty() {
            node.set_child_mask(node.child_mask() | 1u64 << i);
            println!("tree node: #{}; scale: {}", node_pool.len() + 1, scale);
            children.push(child);
        }
    }
    if children.is_empty() {return node;}
    node.set_child_ptr((node_pool.len() + 1).try_into().unwrap());
    node_pool.append(&mut children);

    node
}

