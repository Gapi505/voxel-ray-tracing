use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cgmath::{vec2, vec3, EuclideanSpace, InnerSpace, Rotation3, Vector3, VectorSpace};
use serde::Serialize;
use wgpu::{util::DeviceExt, Buffer};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalPosition,
    event::{DeviceEvent, KeyEvent, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use crate::voxeltree;
use crate::world;
use std::time::Instant;
use super::{USE_SAVED, MODEL_PATH};

struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    is_surface_configured: bool,
    is_tree_generated: bool,

    compute_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::RenderPipeline,

    world: world::World,
    tree_pools: voxeltree::TreePools,
    node_pool_buffer: Buffer,
    leaf_pool_buffer: Buffer,
    camera: Camera,

    last_frame_time: Instant,

    frame_info: FrameInfo,

    prev_texture: wgpu::Texture,
    prev_cam: Camera,

    window: Arc<Window>,
}

impl State {
    pub async fn new(window: Arc<Window>) -> anyhow::Result<Self> {
        let size = window.inner_size();

        // The instance is a handle to our GPU
        // BackendBit::PRIMARY => Vulkan + Metal + DX12 + Browser WebGPU
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });

        let surface = instance.create_surface(window.clone()).unwrap();

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await?;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features: wgpu::Features::empty(),
                // WebGL doesn't support all of wgpu's features, so if
                // we're building for the web we'll have to disable some.
                required_limits: wgpu::Limits::default(),
                memory_hints: Default::default(),
                trace: wgpu::Trace::Off,
            })
            .await?;
        let surface_caps = surface.get_capabilities(&adapter);
        // Shader code in this tutorial assumes an sRGB surface texture. Using a different
        // one will result in all the colors coming out darker. If you want to support non
        // sRGB surfaces, you'll need to account for that when drawing to the frame.
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width: size.width,
            height: size.height,
            present_mode: surface_caps.present_modes[0],
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        let compute_shader = device.create_shader_module(wgpu::include_wgsl!("compute.wgsl"));
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compute Pipeline"),
            layout: None,
            module: &compute_shader,
            entry_point: None,
            compilation_options: Default::default(),
            cache: Default::default(),
        });

        let render_shader = device.create_shader_module(wgpu::include_wgsl!("to_screen.wgsl"));
        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Render Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"), // 1.
                buffers: &[],                 // 2.
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                // 3.
                module: &render_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    // 4.
                    format: config.format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList, // 1.
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw, // 2.
                cull_mode: Some(wgpu::Face::Back),
                polygon_mode: wgpu::PolygonMode::Fill,
                unclipped_depth: false,
                conservative: false,
            },
            depth_stencil: None, // 1.
            multisample: wgpu::MultisampleState {
                count: 1,                         // 2.
                mask: !0,                         // 3.
                alpha_to_coverage_enabled: false, // 4.
            },
            multiview: None, // 5.
            cache: None,     // 6.
        });

        let world = world::World::new();
        let node_pool = Vec::new();
        let leaf_pool = Vec::new();
        let mat = Vec::new();
        let tree_pools = voxeltree::TreePools {
            node_pool,
            leaf_pool,
            mat,
        };

        let node_pool_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Node pool"),
            contents: bytemuck::cast_slice(tree_pools.node_pool.as_slice()),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let leaf_pool_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Node pool"),
            contents: bytemuck::cast_slice(tree_pools.leaf_pool.as_slice()),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let camera = Camera::new(
            Vector3::new(1.0, 1.0, 1.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            std::f32::consts::PI / 3.0, // Now clearly degrees
            0.01,
        );
        let _ = window.set_cursor_grab(winit::window::CursorGrabMode::Locked);
        let c = vec2(config.width as f64, config.height as f64) / 2.0;
        let _ = window.set_cursor_position(PhysicalPosition::new(c.x, c.y));

        let last_frame_time = Instant::now();

        let frame_info = FrameInfo {
            screen_size: [config.width as f32, config.height as f32],
            frame: 0,
            frames_since_move: 0,
        };

        let prev_texture = device.create_texture(&wgpu::wgt::TextureDescriptor {
            label: Some("Previous frame texture"),
            size: wgpu::Extent3d {
                width: config.width,
                height: config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        Ok(Self {
            surface,
            device,
            queue,
            config,

            is_surface_configured: true,
            is_tree_generated: false,

            compute_pipeline,
            render_pipeline,

            world,
            tree_pools,
            node_pool_buffer,
            leaf_pool_buffer,
            camera,

            last_frame_time,
            frame_info,
            prev_texture,
            prev_cam: camera,

            window,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.frame_info.screen_size = [width as f32, height as f32];
            self.surface.configure(&self.device, &self.config);
            self.prev_texture = self.device.create_texture(&wgpu::wgt::TextureDescriptor {
                label: Some("Previous frame texture"),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            self.is_surface_configured = true;
        }
    }

    pub fn render(&mut self) -> Result<(), wgpu::SurfaceError> {
        self.window.request_redraw();
        if !self.is_surface_configured || !self.is_tree_generated {
            return Ok(());
        }

        let output = self.surface.get_current_texture()?;
        let output_view = output
            .texture
            .create_view(&wgpu::wgt::TextureViewDescriptor::default());

        let mut encoder =
            self.device
                .create_command_encoder(&wgpu::wgt::CommandEncoderDescriptor {
                    label: Some("Render Encoder"),
                });

        let compute_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Output Texture"),
            size: wgpu::Extent3d {
                width: self.config.width,
                height: self.config.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let compute_tex_view = compute_texture.create_view(&wgpu::wgt::TextureViewDescriptor {
            label: Some("Texture View"),
            ..Default::default()
        });
        let prev_frame_tex_view =
            self.prev_texture
                .create_view(&wgpu::wgt::TextureViewDescriptor {
                    label: Some("Prev frame tex view"),
                    ..Default::default()
                });

        let scene_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Scene Params"),
                contents: bytemuck::cast_slice(&[self.camera.as_shader_data()]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let palette = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Palette"),
                contents: bytemuck::cast_slice(&self.world.get_palette()),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let scene_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Scene Bind group"),
            layout: &self.compute_pipeline.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(
                        scene_params.as_entire_buffer_binding(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(palette.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Buffer(
                        self.node_pool_buffer.as_entire_buffer_binding(),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Buffer(
                        self.leaf_pool_buffer.as_entire_buffer_binding(),
                    ),
                },
            ],
        });

        let frame_info = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Screen Size Buffer"),
                contents: bytemuck::cast_slice(&[self.frame_info]),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let compute_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Compute bind group"),
            layout: &self.compute_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&compute_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&prev_frame_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(frame_info.as_entire_buffer_binding()),
                },
            ],
        });

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Compute Pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &compute_bind_group, &[]);
            pass.set_bind_group(1, &scene_bind_group, &[]);
            let (wgs_x, wgs_y) = (8, 8);
            let (wg_x, wg_y) = (
                self.config.width / wgs_x + 1,
                self.config.height / wgs_y + 1,
            );
            pass.dispatch_workgroups(wg_x, wg_y, 1);
        }

        let sampler = self
            .device
            .create_sampler(&wgpu::wgt::SamplerDescriptor::default());
        let render_bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Texture Bind Group"),
            layout: &self.render_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&compute_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        {
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Render Pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &output_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.1,
                            g: 0.2,
                            b: 0.3,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            render_pass.set_pipeline(&self.render_pipeline);
            render_pass.set_bind_group(0, &render_bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }

        encoder.copy_texture_to_texture(
            compute_texture.as_image_copy(),
            self.prev_texture.as_image_copy(),
            self.prev_texture.size(),
        );

        self.queue.submit(std::iter::once(encoder.finish()));
        self.frame_info.frame += 1;

        output.present();
        Ok(())
    }
    fn handle_key(&mut self, event_loop: &ActiveEventLoop, code: KeyCode, is_pressed: bool) {
        let mut move_input = self.camera.move_input;
        #[allow(clippy::single_match)]
        match (code, is_pressed) {
            (KeyCode::Escape, true) => event_loop.exit(),
            (KeyCode::KeyW, true) => move_input.z += 1.0,
            (KeyCode::KeyW, false) => move_input.z -= 1.0,
            (KeyCode::KeyS, true) => move_input.z -= 1.0,
            (KeyCode::KeyS, false) => move_input.z += 1.0,
            (KeyCode::KeyA, true) => move_input.x -= 1.0,
            (KeyCode::KeyA, false) => move_input.x += 1.0,
            (KeyCode::KeyD, true) => move_input.x += 1.0,
            (KeyCode::KeyD, false) => move_input.x -= 1.0,
            (KeyCode::ShiftLeft, true) => move_input.y -= 1.0,
            (KeyCode::ShiftLeft, false) => move_input.y += 1.0,
            (KeyCode::Space, true) => move_input.y += 1.0,
            (KeyCode::Space, false) => move_input.y -= 1.0,
            (KeyCode::KeyF, true) => self
                .window
                .set_cursor_grab(winit::window::CursorGrabMode::None)
                .unwrap(),
            _ => {}
        }
        self.camera.move_input = vec3(
            move_input.x.clamp(-1.0, 1.0),
            move_input.y.clamp(-1.0, 1.0),
            move_input.z.clamp(-1.0, 1.0),
        );
    }
    fn handle_mouse(&mut self, dx: f64, dy: f64) {
        let sensitivity = 0.005; // Tune for your sim—rads per pixel
        let yaw = -(dx as f32) * sensitivity;
        let pitch = -(dy as f32) * sensitivity; // Negative for natural look-up
        self.camera.rotate_free(yaw, pitch);
    }

    fn update(&mut self) {
        let now = Instant::now();
        let dt = now - self.last_frame_time;
        self.last_frame_time = now;

        if !self.is_tree_generated {
            let save_exists = std::fs::exists("saved/voxeltree.vt").unwrap();

            if save_exists && USE_SAVED {
                let buf = std::fs::read("saved/voxeltree.vt").unwrap();
                self.tree_pools = rmp_serde::from_slice(&buf).unwrap();
                self.world.palette.add_saved_tree(&self.tree_pools.mat);
            } else {
                self.world.load_from_gltf(MODEL_PATH);
                let root = voxeltree::generate_tree(
                    &mut self.tree_pools.node_pool,
                    &mut self.tree_pools.leaf_pool,
                    &self.world,
                    self.world.max_scale,
                    vec3(0, 0, 0),
                );
                //root.set_child_ptr(root.child_ptr()+1);
                self.tree_pools.node_pool.insert(0, root);
            }

            let mut buf = Vec::new();
            self.tree_pools.mat = self.world.get_palette().to_vec();
            self.tree_pools
                .serialize(&mut rmp_serde::Serializer::new(&mut buf))
                .unwrap();
            std::fs::write("saved/voxeltree.vt", buf).unwrap();

            self.node_pool_buffer =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("Node pool"),
                        contents: bytemuck::cast_slice(self.tree_pools.node_pool.as_slice()),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
            self.leaf_pool_buffer =
                self.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("Leaf pool"),
                        contents: bytemuck::cast_slice(
                            voxeltree::pack_vec_u8_vec_u32(&self.tree_pools.leaf_pool).as_slice(),
                        ),
                        usage: wgpu::BufferUsages::STORAGE,
                    });

            self.is_tree_generated = true;
        }
        self.camera.update(dt.as_secs_f32());
        if self.prev_cam.origin == self.camera.origin
            && self.prev_cam.forward == self.camera.forward
            && self.prev_cam.focal_length == self.camera.focal_length
        {
            self.frame_info.frames_since_move += 1;
        } else {
            self.frame_info.frames_since_move = 0;
        }
        self.prev_cam = self.camera;
        println!("{:?}", self.frame_info)
    }
    pub fn handle_mouse_scroll(&mut self, y: f32) {
        self.camera.focal_length += self.camera.focal_length * y * 0.1;
    }
}

pub struct App {
    state: Option<State>,
}

impl App {
    pub fn new() -> Self {
        Self { state: None }
    }
}

impl ApplicationHandler<State> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        #[allow(unused_mut)]
        let mut window_attributes = Window::default_attributes();
        let window = Arc::new(event_loop.create_window(window_attributes).unwrap());
        {
            self.state = Some(pollster::block_on(State::new(window)).unwrap());
        }
    }
    #[allow(unused_mut)]
    fn user_event(&mut self, _event_loop: &ActiveEventLoop, mut event: State) {
        self.state = Some(event);
    }
    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let state = match &mut self.state {
            Some(canvas) => canvas,
            None => return,
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => state.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                state.update();
                match state.render() {
                    Ok(_) => {}
                    // Reconfigure the surface if it's lost or outdated
                    Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                        let size = state.window.inner_size();
                        state.resize(size.width, size.height);
                    }
                    Err(e) => {
                        log::error!("Unable to render {}", e);
                    }
                }
            }
            #[allow(clippy::single_match)]
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(code),
                        state: key_state,
                        ..
                    },
                ..
            } => state.handle_key(event_loop, code, key_state.is_pressed()),
            WindowEvent::Focused(focused) => match focused {
                true => {
                    let _ = state
                        .window
                        .set_cursor_grab(winit::window::CursorGrabMode::Locked);
                    state.window.set_cursor_visible(false);
                    let c = vec2(state.config.width as f64, state.config.height as f64) / 2.0;
                    let _ = state
                        .window
                        .set_cursor_position(PhysicalPosition::new(c.x, c.y));
                }

                false => {
                    state.window.set_cursor_visible(true);
                    let _ = state
                        .window
                        .set_cursor_grab(winit::window::CursorGrabMode::None);
                }
            },
            WindowEvent::MouseWheel {
                delta: MouseScrollDelta::LineDelta(_x, y),
                ..
            } => {
                state.handle_mouse_scroll(y);
            }
            _ => {}
        }
    }
    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        let state = match &mut self.state {
            Some(canvas) => canvas,
            None => return,
        };
        #[allow(clippy::single_match)]
        match event {
            DeviceEvent::MouseMotion { delta: (dx, dy) } => {
                state.handle_mouse(dx, dy);
            }
            _ => {}
        }
    }
}

#[derive(Copy, Clone, PartialEq)]

pub struct Camera {
    origin: Vector3<f32>,
    forward: Vector3<f32>,
    right: Vector3<f32>,
    up: Vector3<f32>,
    focal_length: f32,
    move_input: Vector3<f32>,
    velocity: Vector3<f32>,
    accel: f32,
    move_speed: f32,
    fov: f32,
}

impl Camera {
    pub fn new(
        eye: Vector3<f32>,
        target: Vector3<f32>,
        up_vec: Vector3<f32>, // Renamed 'up' to 'up_vec' to avoid clash
        fov: f32,
        focal_distance: f32,
    ) -> Self {
        // Renamed input

        let forward = (target - eye).normalize();
        let right = forward.cross(up_vec.normalize()).normalize();
        let up = right.cross(forward).normalize(); // Recompute 'up' to be perfectly orthogonal to 'forward' and 'right'
        let focal_length = focal_distance;
        let zero_vec = vec3(0.0, 0.0, 0.0);

        Self {
            origin: eye,
            forward,
            right,
            up,
            focal_length, // Directly using focal_distance as focal_length
            move_input: zero_vec,
            velocity: zero_vec,
            accel: 1.0,
            move_speed: 0.05,
            fov,
        }
    }
    pub fn update(&mut self, dt: f32) {
        let forward_move = self.forward * self.move_input.z * self.move_speed;
        let right_move = self.right * self.move_input.x * self.move_speed;
        let up_move = self.up * self.move_input.y * self.move_speed;

        let target_velocity = forward_move + right_move + up_move;

        let accel_this_frame = self.accel * dt;
        self.velocity = self.velocity.lerp(target_velocity, accel_this_frame);

        self.origin += self.velocity * dt;

        let input_magnitude = self.move_input.magnitude();
        const NO_INPUT_EXP_DECAY_BASE: f32 = 0.01; // The aggressive exponential decay base (e.g., 0.01 for fast)
        const LINEAR_DECAY_THRESHOLD: f32 = 0.5; // Velocity magnitude below which linear-like decay kicks in.
        const LINEAR_DECAY_RATE_FACTOR: f32 = 5.0; // Multiplier for how aggressive linear decay is (adjust this!)

        if input_magnitude == 0.0 {
            // Or, `input_magnitude < 0.5` for robustness.
            let current_magnitude = self.velocity.magnitude();

            if current_magnitude > LINEAR_DECAY_THRESHOLD {
                self.velocity *= NO_INPUT_EXP_DECAY_BASE.powf(dt);
            } else {
                let decay_amount = LINEAR_DECAY_RATE_FACTOR * current_magnitude * dt;

                if decay_amount >= current_magnitude {
                    self.velocity *= 0.0;
                } else {
                    let direction = self.velocity.normalize(); // Get current direction
                    self.velocity = direction * (current_magnitude - decay_amount);
                }
            }

            // Final check for very small velocities to catch any floating point noise.
            // This is still a good failsafe.
            if self.velocity.magnitude() < 0.0001 {
                self.velocity *= 0.0;
            }
        }
        println!("{:?}", self.velocity);
    }
    pub fn rotate_free(&mut self, yaw: f32, pitch: f32) {
        // Yaw around current UP (full 3D rotation)
        let yaw_quat = cgmath::Quaternion::from_axis_angle(self.up, cgmath::Rad(yaw));
        let forward = (yaw_quat * self.forward).normalize();

        // Pitch around current RIGHT (your local X)
        let pitch_quat = cgmath::Quaternion::from_axis_angle(self.right, cgmath::Rad(pitch));
        self.forward = (pitch_quat * forward).normalize();

        // Recompute keeps everything orthogonal
        self.recompute_basis();
    }

    fn recompute_basis(&mut self) {
        // Re-orthonormalize the frame after movement
        // This prevents drift/rounding errors
        self.forward = self.forward.normalize();
        self.right = self.forward.cross(self.up).normalize();
        self.up = self.right.cross(self.forward).normalize();
    }

    #[allow(private_interfaces)]
    pub fn as_shader_data(&self) -> CameraUniform {
        // 5 vec3<f32> = 15 + padding to 16-byte align
        CameraUniform::from_camera(self)
    }
}

/*
struct CameraParams {
    origin: vec3<f32>,      4
    forward: vec3<f32>,     4
    right: vec3<f32>,       4
    up: vec3<f32>,          4
    focal_length: f32,      1
}
*/
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct CameraUniform {
    origin: [f32; 4],
    forward: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    focal_length: f32,
    fov: f32,
    pad: [f32; 2],
}
impl CameraUniform {
    fn from_camera(camera: &Camera) -> Self {
        Self {
            origin: camera.origin.extend(0.0).into(),
            forward: camera.forward.extend(0.0).into(),
            right: camera.right.extend(0.0).into(),
            up: camera.up.extend(0.0).into(),
            focal_length: camera.focal_length,
            fov: camera.fov,
            pad: [0.0; 2],
        }
    }
}

pub fn run() -> anyhow::Result<()> {
    env_logger::init();

    let event_loop = EventLoop::with_user_event().build()?;
    let mut app = App::new();
    event_loop.run_app(&mut app)?;

    Ok(())
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct FrameInfo {
    screen_size: [f32; 2],
    frame: u32,
    frames_since_move: u32,
}
