use std::{collections::HashMap, sync::{Arc, Mutex}};

use bytemuck::{Pod, Zeroable};
use cgmath::{vec3, Vector3};
use fastnoise_lite::{FastNoiseLite, NoiseType};

use rayon::prelude::*;
use serde::Serialize;

use crate::{voxelizer, voxeltree::LinearIndexer3D};
use crate::color::*;



#[derive(Clone, Copy, Debug)]
pub struct Material {
    color: ColorRGB,
    emmision: ColorRGB,
    roughness: f32,
}
impl Material {
    pub fn new() -> Self{
        Self{
            color: ColorRGB::new(1.0, 0.0, 1.0),
            emmision: ColorRGB::new(0.0, 0.0, 0.0),
            roughness: 1.0
        }
    }

    pub fn with_color(&mut self, color: ColorRGB) -> Self{
        self.color = color;
        *self
    }
    pub fn with_emmision(&mut self, color: ColorRGB, strength: f32) -> Self{
        self.emmision = color * strength;
        self.color = ColorRGB::new(1.0, 1.0, 1.0);
        *self
    }
    pub fn with_roughness(&mut self, roughness: f32) -> Self{
        self.roughness = roughness;
        *self
    }

    fn from_gpu(gpu: &MaterialGPU) -> Self{
        Self{
            color: ColorRGB::new(gpu.color[0], gpu.color[1], gpu.color[2]),
            emmision: ColorRGB::new(gpu.emmision[0], gpu.emmision[1], gpu.emmision[2]),
            roughness: gpu.roughness
        }
    }

}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable, Serialize, serde::Deserialize)]
pub struct MaterialGPU {
    color: [f32;4],
    emmision: [f32;4],
    roughness: f32,
    _pad: [f32;3]
}
impl From<Material> for MaterialGPU{
    fn from(value: Material) -> Self {
        Self {
            color: value.color.as_gpu(),
            emmision: value.emmision.as_gpu(),
            roughness: value.roughness,
            _pad: [0.;3]
        }
    }
}

pub struct PaletteBuilder{
    palette: HashMap<u8, Material>
}
impl PaletteBuilder {
    fn new() -> Self{
        Self { palette: HashMap::new() }
    }
    pub fn add_saved_tree(&mut self, pal: &[MaterialGPU]) {
        for (i, mat) in pal.iter().take(256).enumerate(){
            self.add(i as u8, Material::from_gpu(mat));

        }

    }

    pub fn add(&mut self, i: u8, mat: Material) {
        self.palette.insert(i, mat);
    }

    pub fn get(&self, i: u8) -> Option<&Material>{
        self.palette.get(&i)
    }
    pub fn find_closest(&self, col: ColorOkLab) -> u8 {
        let mut closest = (f32::INFINITY, 1);
        for (i, mat) in self.palette.iter(){
            let p_col = ColorOkLab::from(mat.color);
            let dist = (p_col - col).magnitude_squared();
            if dist <= closest.0{
                closest = (dist, *i);
            }
        }
        closest.1
    }


    pub fn build(&self) -> [MaterialGPU; 256]{
        let mut arr = [MaterialGPU::from(Material::new()); 256];
        for i in 0..=255{
            if let Some(mat) = self.get(i){
                arr[i as usize] = MaterialGPU::from(*mat);
            }
        }
        arr
    }
}


#[derive(Debug, Clone, Copy)]
pub struct Brick{
    pub(crate) voxels: [u8; 8*8*8]
}

pub struct World {
    pub bricks: HashMap<usize, Brick>,
    pub palette: PaletteBuilder,
    pub world_indexer: LinearIndexer3D,
    pub brick_indexer: LinearIndexer3D,
    pub file_path: Option<String>,
    pub max_scale: i32
}
#[allow(unused)]
impl World {
    pub fn new() -> Self{
        let world_indexer = LinearIndexer3D::new(12, 12, false);
        let brick_indexer = LinearIndexer3D::new(3, 3, false);
        let bricks = HashMap::new();
        let palette = PaletteBuilder::new();
        
        //let bricks = Vec::new();

        Self { 
            bricks,
            palette,
            world_indexer,
            brick_indexer,
            max_scale: super::TREE_MAX_SCALE,
            file_path: None
        }
    }
    pub fn generate_default(&mut self) {
        println!("Scaling up to 'unreasonable' territory. Don't blame me if this is slow.");

        let mut noise_generator = FastNoiseLite::new();
        // Set the noise type and seed
        noise_generator.set_noise_type(Some(NoiseType::OpenSimplex2S)); // Or Simplex, Perlin, Worley, etc.
        noise_generator.set_seed(Some(1337));

        self.palette.add(1, Material::new().with_color(ColorRGB::new(0.7, 0.7, 0.7)));
        self.palette.add( 2,Material::new().with_emmision(ColorRGB::new(0.5, 1.0, 1.0), 0.8));


        // This replaces noise_scale. FastNoiseLite's frequency is more intuitive.
        noise_generator.set_frequency(Some(0.05)); // Adjust this value to control detail/scale

        // --- YOUR NEW TOY ---
        let world_size_in_bricks = 40;
        // -------------------

        let world_size_in_voxels = world_size_in_bricks * 8;

        // --- Parameters are now relative to the world size ---
        let island_center = vec3(
            world_size_in_voxels / 2,
            world_size_in_voxels / 8, // Let's not put it in the middle of the Y axis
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


        let bricks_to_be_inserted = Arc::new(Mutex::new(Vec::new()));

        (0..world_size_in_bricks).into_par_iter().for_each(|brick_y| {
            let mut plane_bricks = Vec::new();
            for brick_x in 0..world_size_in_bricks {
                for brick_z in 0..world_size_in_bricks {
                    let mut brick = Brick { voxels: [0u8; 512] };
                    let mut brick_is_not_empty = false;

                    for lx in 0..8 {
                        for ly in 0..8 {
                            for lz in 0..8 {
                                let world_pos = vec3(
                                    brick_x * 8 + lx,
                                    brick_y * 8 + ly,
                                    brick_z * 8 + lz,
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
                                
                                let noise_val = noise_generator.get_noise_3d(
                                    world_pos.x as f32,
                                    world_pos.y as f32 ,
                                    world_pos.z as f32 
                                );

                                if (noise_val + 1.0)/2.0 > (falloff.sqrt() as f32 * 0.9 - 0.1) {
                                    let idx = self.brick_indexer.get_index(vec3(lx, ly, lz));
                                    let mat = if world_pos.x % 16 == 0 && world_pos.z % 31 == 0{
                                        2
                                    }else {
                                            1
                                        };
                                    brick.voxels[idx] = mat;
                                    brick_is_not_empty = true;
                                }
                            }
                        }
                    }

                    if brick_is_not_empty {
                        let brick_world_pos = vec3(brick_x, brick_y, brick_z);
                        let pos_idx = self.world_indexer.get_index(brick_world_pos);
                        plane_bricks.push((pos_idx, brick));
                    }
                }
            }
            bricks_to_be_inserted.lock().unwrap().extend_from_slice(&plane_bricks);
        });

        for (k, v) in bricks_to_be_inserted.lock().unwrap().iter() {
            self.bricks.insert(*k, *v);
        }
        println!("Generated a 50x50x50 brick volume. Hope you have a fire extinguisher nearby.");    
    }


    pub fn mock_world(&mut self){
        let mut brick = Brick {voxels: [0;512]};
        brick.voxels[2] = 1;
        self.set(vec3(0, 0, 1), brick);
    }
    #[inline(always)]
    pub fn get(&self, pos: Vector3<i32>) -> Option<&Brick>{
        self.bricks.get(&self.world_indexer.get_index(pos))
        
    }
    #[inline(always)]
    pub fn set(&mut self, pos: Vector3<i32>, brick: Brick){
        self.bricks.insert(self.world_indexer.get_index(pos), brick);
        
    }
    #[inline(always)]
    pub fn add_singular_voxel(&mut self, pos: Vector3<i32>, voxel: u8){
        let brick_pos = pos / 8;
        let in_brick_pos = pos % 8;
        let idx = self.world_indexer.get_index(brick_pos);
        let in_brick_idx = self.brick_indexer.get_index(in_brick_pos);
        if let Some(brick) = self.bricks.get_mut(&idx) {
            brick.voxels[in_brick_idx] = voxel;
        }
        else {
            let mut brick = Brick { voxels: [0;512] };
            brick.voxels[in_brick_idx] = voxel;
            self.bricks.insert(idx, brick);
        }
    }

    pub fn get_palette(&self) -> [MaterialGPU; 256] {
        self.palette.build()
    }

    pub fn load_from_gltf(&mut self, path: &str){
        self.file_path = Some(path.to_string());
        self.palette.add(1, Material::new().with_color(ColorRGB::new(0.7, 0.7, 0.7)));
        self.palette.add(2, Material::new().with_emmision(ColorRGB::new(0.7, 1.0, 1.0), 5.0));
        voxelizer::iter_through_model(self);
    }
}
