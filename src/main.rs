mod renderer;
mod voxeltree;
mod world;
mod voxelizer;
mod color;
const USE_SAVED: bool = true;
const MODEL_PATH: &str = "models/Tank/Untitled.gltf";
const TREE_MAX_SCALE: i32 = 10;
fn main() {
    renderer::run().unwrap();
}
