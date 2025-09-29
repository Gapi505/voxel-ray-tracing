use cgmath::{vec2, vec3, EuclideanSpace, InnerSpace, Matrix4, Point3, SquareMatrix, Transform, Vector2, Vector3};
use gltf::{mesh::Mode, Gltf};

use crate::world::World;

// http://research.michael-schwarz.com/publ/files/vox-siga10.pdf
fn voxelize_triangle_surface(v: [Vector3<f32>; 3], world: &mut World) {
    let e = [v[1] - v[0], v[2] - v[1], v[0] - v[2]];

    let norm = e[0].cross(e[1]).normalize();
    let c = vec3(
        norm.x.signum().max(0.0),
        norm.y.signum().max(0.0),
        norm.z.signum().max(0.0),
    );
    let d1 = norm.dot(c - v[0]);
    let d2 = norm.dot((vec3(1.0, 1.0, 1.0) - c) - v[0]);
    let mut ne: [[Vector2<f32>; 3]; 3] = [[vec2(0.0, 0.0); 3]; 3];
    let mut de: [[f32; 3]; 3] = [[0.0; 3]; 3];
    for i in 0..3 {
        ne[0][i] = vec2(-e[i].y, e[i].x) * if norm.z < 0.0 { -1.0 } else { 1.0 };
        de[0][i] =
            -ne[0][i].dot(vec2(v[i].x, v[i].y)) + 0.0f32.max(ne[0][i].x) + 0.0f32.max(ne[0][i].y);

        ne[1][i] = vec2(-e[i].x, e[i].z) * if norm.y < 0.0 { -1.0 } else { 1.0 };
        de[1][i] =
            -ne[1][i].dot(vec2(v[i].z, v[i].x)) + 0.0f32.max(ne[1][i].x) + 0.0f32.max(ne[1][i].y);

        ne[2][i] = vec2(-e[i].z, e[i].y) * if norm.x < 0.0 { -1.0 } else { 1.0 };
        de[2][i] =
            -ne[2][i].dot(vec2(v[i].y, v[i].z)) + 0.0f32.max(ne[2][i].x) + 0.0f32.max(ne[2][i].y);
    }

    let bound_min = vec3(
        v[0].x.min(v[1].x).min(v[2].x),
        v[0].y.min(v[1].y).min(v[2].y),
        v[0].z.min(v[1].z).min(v[2].z),
    );
    let bound_max = vec3(
        v[0].x.max(v[1].x).max(v[2].x),
        v[0].y.max(v[1].y).max(v[2].y),
        v[0].z.max(v[1].z).max(v[2].z),
    );

    for y in (bound_min.y as i32)..=bound_max.y as i32 {
        for z in (bound_min.z as i32)..=bound_max.z as i32 {
            for x in (bound_min.x as i32)..=bound_max.x as i32 {
                let p = vec3(x as f32, y as f32, z as f32);
                let n_dot_p = norm.dot(p);
                if (n_dot_p + d1) * (n_dot_p + d2) > 0.0 { continue }

                let mut overlaps = true;
                for i in 0..3 {
                    overlaps &= ne[0][i].dot(vec2(p.x, p.y)) + de[0][i] >= 0.0;
                    overlaps &= ne[1][i].dot(vec2(p.z, p.x)) + de[1][i] >= 0.0;
                    overlaps &= ne[2][i].dot(vec2(p.y, p.z)) + de[2][i] >= 0.0;
                    if !overlaps {break;}
                }
                let p_i = vec3(p.x as i32, p.y as i32, p.z as i32);
                let mat = 1;
                if overlaps {
                    world.add_singular_voxel(p_i, mat);
                }
            }
        }
    }
}

pub fn iter_through_model(src: &str, world: &mut World) {
    let current_dir = std::env::current_dir().unwrap();
    println!("Current working directory: {:?}", current_dir);
    let (asset, buffers, _) = gltf::import(src).unwrap_or_else(|e| {
        eprintln!("Error importing GLTF from {src}: {e}");
        panic!("Failed to load GLTF.");
    });

    println!("Loaded GLTF: {}", src);


    for scene in asset.scenes() {
        println!("\n--- Scene: {} ---", scene.name().unwrap_or("<unnamed>"));
        for node in scene.nodes() {
            process_node(&asset, &buffers, &node, Matrix4::identity(), world);
        }
    }
}

fn process_node(_asset: &gltf::Document, buffers: &[gltf::buffer::Data], node: &gltf::Node, parent_transform: Matrix4<f32>, world: &mut World) {
    let node_local_transform: Matrix4<f32> = node.transform().matrix().into(); // gltf::Transform uses array, cgmath::Matrix4 from it
    
    let node_world_transform = parent_transform * node_local_transform;

    if let Some(mesh) = node.mesh() {
        println!("\n  --- Mesh: {} (Node: {}) ---", mesh.name().unwrap_or("<unnamed>"), node.name().unwrap_or("<unnamed>"));

        for prim in mesh.primitives() {
            if prim.mode() != Mode::Triangles {
                println!("    Skipping primitive (not triangles): {:?}", prim.mode());
                continue;
            }

            let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));
            let positions = reader.read_positions().expect("Failed to read positions");

            let vertex_data: Vec<Vector3<f32>> = positions.map(|p| vec3(p[0], p[1], p[2])).collect();
            println!("    Read {} vertices.", vertex_data.len());

            let indices = reader.read_indices().expect("Failed to read indices");

            let mut current_triangle_indices: Vec<u32> = Vec::with_capacity(3);
            let mut triangle_count = 0;

            for index in indices.into_u32() {
                current_triangle_indices.push(index);
                if current_triangle_indices.len() == 3 {
                    let v0_local = vertex_data[current_triangle_indices[0] as usize];
                    let v1_local = vertex_data[current_triangle_indices[1] as usize];
                    let v2_local = vertex_data[current_triangle_indices[2] as usize];

                    let v0_world = node_world_transform.transform_point(Point3::from_vec(v0_local)).to_vec();
                    let v1_world = node_world_transform.transform_point(Point3::from_vec(v1_local)).to_vec();
                    let v2_world = node_world_transform.transform_point(Point3::from_vec(v2_local)).to_vec();

                    let world_space_triangle: [Vector3<f32>; 3] = [v0_world, v1_world, v2_world];
                    
                    println!(
                        "      Triangle {}: v0: {:?}, v1: {:?}, v2: {:?}",
                        triangle_count, world_space_triangle[0], world_space_triangle[1], world_space_triangle[2]
                    );
                    voxelize_triangle_surface(world_space_triangle, world);
                    triangle_count += 1;
                    current_triangle_indices.clear();
                }
            }
            println!("    Extracted {} triangles.", triangle_count);
        }
    }

    for child in node.children() {
        process_node(_asset, buffers, &child, node_world_transform, world);
    }
}
