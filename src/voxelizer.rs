use cgmath::{
    vec2, vec3, EuclideanSpace, InnerSpace, Matrix4, Point3, SquareMatrix, Transform, Vector2,
    Vector3,
};
use gltf::mesh::Mode;
use image::{DynamicImage, GenericImageView};
use rand::Rng;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::world::{Material, World};
use crate::color::*;

// http://research.michael-schwarz.com/publ/files/vox-siga10.pdf
fn voxelize_triangle_surface(tri: [Vert; 3], world: &mut World, textures: &[DynamicImage], img_uv_pair: Vec<ImgUvPair>) {
    let v = [tri[0].pos, tri[1].pos, tri[2].pos];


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
                if (n_dot_p + d1) * (n_dot_p + d2) > 0.0 {
                    continue;
                }

                let mut overlaps = true;
                for i in 0..3 {
                    overlaps &= ne[0][i].dot(vec2(p.x, p.y)) + de[0][i] >= 0.0;
                    overlaps &= ne[1][i].dot(vec2(p.z, p.x)) + de[1][i] >= 0.0;
                    overlaps &= ne[2][i].dot(vec2(p.y, p.z)) + de[2][i] >= 0.0;
                    if !overlaps {
                        break;
                    }
                }
                let p_i = vec3(p.x as i32, p.y as i32, p.z as i32);
                let mut mat = 1;
                if overlaps {
                    for i_i in 0..img_uv_pair.len(){
                        let tex_u = vec3(img_uv_pair[i_i].uv[0].x, img_uv_pair[i_i].uv[1].x, img_uv_pair[i_i].uv[2].x);
                        let tex_v = vec3(img_uv_pair[i_i].uv[0].y, img_uv_pair[i_i].uv[1].y, img_uv_pair[i_i].uv[2].y);
                        // println!("tri: {:?}", v);
                        // println!("tex_uv: {:?}, {:?}", tex_u, tex_v);
                        // println!("test_point: {:?}", p);
                        let bary = project_point_on_tri(p, v);
                        // println!("barry: {:?}", bary);
                        let u_tex = tex_u.dot(bary);
                        let v_tex = tex_v.dot(bary);
                        let u = u_tex - u_tex.floor();
                        let v = v_tex - v_tex.floor();

                        //v = 1.0 - v;

                        #[allow(clippy::single_match)]
                        match i_i {
                            0 => {
                                let img = &textures[img_uv_pair[i_i].image_idx];
                                let (width, height) = (img.width() as f32, img.height() as f32);
                                let px = (u * (width - 1.0)).round() as u32;
                                let py = (v * (height - 1.0)).round() as u32;
                                let rez = ColorRGB::from_rgba_u8(img.get_pixel(px, py).0);
                                mat = world.palette.find_closest(ColorOkLab::from(rez));

                            }
                            _ => {}
                        }
                    }


                    world.add_singular_voxel(p_i, mat);
                }
            }
        }
    }
}

fn project_point_on_tri(p: Vector3<f32>, vtx: [Vector3<f32>; 3]) -> Vector3<f32> {
    let u = vtx[1] - vtx[0];
    let v = vtx[2] - vtx[0];
    let n = u.cross(v);
    let w = p - vtx[0];

    let gamma = u.cross(w).dot(n) / n.dot(n);
    let beta = w.cross(v).dot(n) / n.dot(n);
    let alpha = 1.0 - gamma - beta;
    vec3(alpha, beta, gamma)
}

fn sample_pixels(img: &DynamicImage, num: usize) -> Vec<ColorRGB>{
    let mut rng = rand::rng();
    let mut pixels = Vec::new();
    for _i in 0..num{
        let x = rng.random_range(0..img.width());
        let y = rng.random_range(0..img.height());
        let px = ColorRGB::from_rgba_u8(img.get_pixel(x, y).0);
        println!("{:?}", px);
        pixels.push(px);
    }
    pixels
}

fn quantize_lab(color: ColorOkLab, step: f32) -> [i32; 3]{
    [
        (color.l / step).round() as i32,
        (color.a / step).round() as i32,
        (color.b / step).round() as i32,
    ]
}

fn mean_shift(points: &[ColorOkLab], bandwidth: f32) -> Vec<ColorOkLab>{
    let step = bandwidth/2.0;
    let mut bins: HashMap<[i32;3], Vec<ColorOkLab>> = HashMap::new();
    for &p in points{
        bins.entry(quantize_lab(p, step)).or_default().push(p);
    }
    points.iter()
        .map(|&p| {
            let mut pos = p;
            for _ in 0..10{
                let mut num = ColorOkLab::new(0.0, 0.0, 0.0);
                let mut denom = 0.0;
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        for dz in -1..=1{
                            let key = quantize_lab(pos + ColorOkLab::new(
                                dx as f32 * step, 
                                dy as f32 *step, 
                                dz as f32 *step), step);
                            if let Some(neighbours) = bins.get(&key) {
                                for &q in neighbours {
                                    let dist2 = (pos - q).magnitude_squared();
                                    if dist2 < bandwidth * bandwidth {
                                        let weight = (-dist2 / (2.0 * bandwidth *bandwidth)).exp();
                                        num = num + q * weight;
                                        denom += weight;
                                    }
                                }
                            }

                        }
                    }
                }
                if denom >0.0{
                    pos = num / denom;
                }
            }
            pos
        })
    .collect()
}

fn deduplicate_centroids(points: &[ColorOkLab], epsilon: f32) -> Vec<ColorOkLab>{
    let mut set = HashSet::new();
    for &p in points{
        let key = quantize_lab(p, epsilon);
        set.insert(key);
    }
    set.into_iter()
        .map(|p| {
            ColorOkLab::new(
                p[0] as f32 * epsilon,
                p[1] as f32 * epsilon,
                p[2] as f32 * epsilon
            )
        }).collect()
}

pub fn iter_through_model(world: &mut World) {
    let binding = world.file_path.clone().expect("No file path provided");
    let path = Path::new(&binding);
    let parent_folder = if let Some(p) = path.parent(){
        p
    }else {
        Path::new("")
    };
    let current_dir = std::env::current_dir().unwrap();
    println!("Current working directory: {:?}", current_dir);
    let (gltf, buffers, _images) = gltf::import(path).unwrap_or_else(|e| {
        eprintln!("Error importing GLTF from {path:?}: {e}");
        panic!("Failed to load GLTF.");
    });

    let mut textures = Vec::new();

    for image in gltf.images(){
        let source = image.source();
        match source {
            gltf::image::Source::Uri {uri, ..} => {
                let img_path = parent_folder.join(uri);
                println!("Image path: {img_path:?}");
                let img = image::open(img_path).expect("image could not be loaded");
                textures.push(img);
            }
            gltf::image::Source::View { view, mime_type} => {
                let parent_buf = &buffers[view.buffer().index()];
                let bytes = &parent_buf[view.offset()..view.offset() + view.length()];
                // Decode from memory based on mime_type
                let img = image::load_from_memory_with_format(
                    bytes,
                    match mime_type {
                        "image/png" => image::ImageFormat::Png,
                        "image/jpeg" => image::ImageFormat::Jpeg,
                        other => panic!("Unsupported image type: {}", other),
                    },
                )
                .expect("image decoding failed");
                textures.push(img);           
            }
        }
    }
    let samples: Vec<_> = textures.iter()
        .flat_map(|img| sample_pixels(img, 10_000))
        .map(ColorOkLab::from).collect();
    println!("num samples: {}", samples.len());
    let clusters = mean_shift(&samples, 0.05);
    let centroids = deduplicate_centroids(&clusters, 0.001);
    println!("num cntroids: {}", centroids.len());
    for (i, c) in centroids.iter().take(100).enumerate() {
        let mat = Material::new().with_color(ColorRGB::from(*c)).with_roughness(0.8);
        println!("{:?}", mat);
        world.palette.add(i as u8 + 1, mat);
    }
    //panic!();



    println!("Loaded GLTF: {:?}", path);

    for scene in gltf.scenes() {
        println!("\n--- Scene: {} ---", scene.name().unwrap_or("<unnamed>"));
        for node in scene.nodes() {
            process_node(&gltf, &buffers, &textures, &node, Matrix4::identity(), world);
        }
    }
}

fn process_node(
    _asset: &gltf::Document,
    buffers: &[gltf::buffer::Data],
    textures: &[DynamicImage],
    node: &gltf::Node,
    parent_transform: Matrix4<f32>,
    world: &mut World,
) {
    let node_local_transform: Matrix4<f32> = node.transform().matrix().into(); // gltf::Transform uses array, cgmath::Matrix4 from it

    let node_world_transform = parent_transform * node_local_transform;

    if let Some(mesh) = node.mesh() {
        println!(
            "\n  --- Mesh: {} (Node: {}) ---",
            mesh.name().unwrap_or("<unnamed>"),
            node.name().unwrap_or("<unnamed>")
        );

        for prim in mesh.primitives() {
            if prim.mode() != Mode::Triangles {
                println!("    Skipping primitive (not triangles): {:?}", prim.mode());
                continue;
            }
            let material = prim.material();
            let base_color_tex = material.pbr_metallic_roughness().base_color_texture();

            let reader = prim.reader(|buffer| Some(&buffers[buffer.index()]));
            let positions = reader.read_positions().expect("Failed to read positions");


            let vertex_data: Vec<Vector3<f32>> =
                positions.map(|p| vec3(p[0], p[1], p[2])).collect();
            println!("    Read {} vertices.", vertex_data.len());

            let indices = reader.read_indices().expect("Failed to read indices");
            let tex_coords: Option<Vec<_>> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().map(|uv| vec2(uv[0], uv[1])).collect());

            let mut current_triangle_indices: Vec<u32> = Vec::with_capacity(3);
            let mut triangle_count = 0;

            for index in indices.into_u32() {
                current_triangle_indices.push(index);
                if current_triangle_indices.len() == 3 {
                    let v0_local = vertex_data[current_triangle_indices[0] as usize];
                    let v1_local = vertex_data[current_triangle_indices[1] as usize];
                    let v2_local = vertex_data[current_triangle_indices[2] as usize];

                    let (uv0, uv1, uv2) = if let Some(tex_coords) = &tex_coords {
                        let uv0 = tex_coords[current_triangle_indices[0] as usize];
                        let uv1 = tex_coords[current_triangle_indices[1] as usize];
                        let uv2 = tex_coords[current_triangle_indices[2] as usize];
                        (uv0, uv1, uv2)
                    } else {
                        (vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(0.0, 1.0))
                    };

                    let v0_world = node_world_transform
                        .transform_point(Point3::from_vec(v0_local))
                        .to_vec();
                    let v1_world = node_world_transform
                        .transform_point(Point3::from_vec(v1_local))
                        .to_vec();
                    let v2_world = node_world_transform
                        .transform_point(Point3::from_vec(v2_local))
                        .to_vec();

                    let world_space_triangle: [Vert; 3] = [
                        Vert {
                            pos: v0_world
                        },
                        Vert {
                            pos: v1_world
                        },
                        Vert {
                            pos: v2_world
                        }
                    ];

                    println!(
                        "      Triangle {}: v0: {:?}, v1: {:?}, v2: {:?}",
                        triangle_count,
                        world_space_triangle[0].pos,
                        world_space_triangle[1].pos,
                        world_space_triangle[2].pos
                    );
                    let mut img_uv_pair = vec![];

                    if let Some(mat) = &base_color_tex {
                        let idx = mat.texture().index();
                        let pair = ImgUvPair {
                            image_idx: idx,
                            uv: [uv0, uv1, uv2],
                        };
                        img_uv_pair.push(pair);
                    }
                    voxelize_triangle_surface(world_space_triangle, world, textures, img_uv_pair);
                    triangle_count += 1;
                    current_triangle_indices.clear();
                }
            }
            println!("    Extracted {} triangles.", triangle_count);
        }
    }

    for child in node.children() {
        process_node(_asset, buffers, textures, &child, node_world_transform, world);
    }
}

#[derive(Debug)]
struct ImgUvPair{
    image_idx: usize,
    uv: [Vector2<f32>;3],
}
#[derive(Debug)]
struct Vert {
    pos: Vector3<f32>
}
