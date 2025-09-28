mod renderer;
mod voxeltree;
mod world;
mod voxelizer;
fn main() {
    voxelizer::iter_through_model("models/Sponza/Sponza.gltf");
    renderer::run().unwrap();
}
