use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use cgmath::{perspective, vec3, Deg, EuclideanSpace, InnerSpace, Matrix4, Point3, Rad, SquareMatrix, Vector3, Vector4};
use wgpu::util::DeviceExt;
use winit::{
    application::ApplicationHandler,
    event::{KeyEvent, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use crate::voxeltree;

struct State {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    is_surface_configured: bool,
    is_tree_generated: bool,

    compute_pipeline: wgpu::ComputePipeline,
    render_pipeline: wgpu::RenderPipeline,

    world: voxeltree::World,
    node_pool: Vec<voxeltree::SvtNode64>,
    leaf_pool: Vec<u8>,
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

        let world = voxeltree::World::new();
        let node_pool = Vec::new();
        let leaf_pool = Vec::new();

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
            node_pool,
            leaf_pool,
            window,
        })
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        if width > 0 && height > 0 {
            self.config.width = width;
            self.config.height = height;
            self.surface.configure(&self.device, &self.config);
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
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let compute_tex_view = compute_texture.create_view(&wgpu::wgt::TextureViewDescriptor {
            label: Some("Texture View"),
            ..Default::default()
        });

        let mut camera = Camera::new(
            Vector3::new(0.0, 5.0, 10.0),
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(0.0, 1.0, 0.0),
            60.0,  // Now clearly degrees
            self.config.width as f32 / self.config.height as f32,
            0.1, 
            1000.0
        );

        let scene_params = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Scene Params"),
                contents: bytemuck::cast_slice(&camera.as_shader_data()),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let node_pool = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Node pool"),
                contents: bytemuck::cast_slice(self.node_pool.as_slice()),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let leaf_pool = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Node pool"),
                contents: bytemuck::cast_slice(self.leaf_pool.as_slice()),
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
                    resource: wgpu::BindingResource::Buffer(node_pool.as_entire_buffer_binding()),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Buffer(leaf_pool.as_entire_buffer_binding()),
                },
            ],
        });

        let screen_size = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Screen Size Buffer"),
                contents: bytemuck::cast_slice(&[
                    self.config.width as f32,
                    self.config.height as f32,
                ]),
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
                    resource: wgpu::BindingResource::Buffer(screen_size.as_entire_buffer_binding()),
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
            let (wgs_x, wgs_y) = (16, 16);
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

        self.queue.submit(std::iter::once(encoder.finish()));

        output.present();
        Ok(())
    }
    fn handle_key(&self, event_loop: &ActiveEventLoop, code: KeyCode, is_pressed: bool) {
        #[allow(clippy::single_match)]
        match (code, is_pressed) {
            (KeyCode::Escape, true) => event_loop.exit(),
            _ => {}
        }
    }
    fn update(&mut self) {
        if !self.is_tree_generated {
            self.world.generate_default();
            voxeltree::generate_tree(
                &mut self.node_pool,
                &mut self.leaf_pool,
                &self.world,
                4,
                vec3(0, 0, 0),
            );
            self.is_tree_generated = true;
        }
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
            _ => {}
        }
    }
}


#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Point3<f32>,        // World position
    pub target: Point3<f32>,     // Look-at point
    pub up: Vector3<f32>,        // Up vector  
    pub fov_y: f32,              // Vertical FOV in radians
    pub aspect: f32,             // Width/height ratio
    pub near: f32,               // Near plane
    pub far: f32,                // Far plane (less relevant for rays)
    
    // Precomputed matrices for shader
    pub view_mat: Matrix4<f32>,
    pub proj_mat: Matrix4<f32>, 
    pub view_proj_mat: Matrix4<f32>,
    pub inv_view_mat: Matrix4<f32>,
    pub inv_proj_mat: Matrix4<f32>,
    pub inv_view_proj_mat: Matrix4<f32>,
}

impl Camera {
    pub fn new(eye: Vector3<f32>, target: Vector3<f32>, up: Vector3<f32>, 
               fov_y: f32, aspect: f32, near: f32, far: f32) -> Self {
        let eye_pt = Point3::new(eye.x, eye.y, eye.z);
        let target_pt = Point3::new(target.x, target.y, target.z);
        
        // View matrix: eye -> world
        let view_mat = Matrix4::look_at_rh(eye_pt, target_pt, up);
        
        // Projection matrix  
        let proj_mat = perspective(Rad::from(Deg(90.0)), aspect, near, far);
        
        // Combined view-projection (world -> NDC)
        let view_proj_mat = proj_mat * view_mat;
        
        // Inverses (NDC -> world)
        let inv_view_mat = view_mat.invert().expect("Singular view matrix");
        let inv_proj_mat = proj_mat.invert().expect("Singular projection matrix");
        let inv_view_proj_mat = view_proj_mat.invert().expect("Singular view-proj matrix");
        
        Self {
            eye: eye_pt,
            target: target_pt,
            up,
            fov_y,
            aspect,
            near,
            far,
            view_mat,
            proj_mat,
            view_proj_mat,
            inv_view_mat,
            inv_proj_mat,
            inv_view_proj_mat,
        }
    }
    
    // Update if camera moves (recompute matrices)
    pub fn update(&mut self, eye: Vector3<f32>, target: Vector3<f32>) {
        self.eye = Point3::new(eye.x, eye.y, eye.z);
        self.target = Point3::new(target.x, target.y, target.z);
        self.view_mat = Matrix4::look_at_rh(self.eye, self.target, self.up);
        self.view_proj_mat = self.proj_mat * self.view_mat;
        self.inv_view_mat = self.view_mat.invert().unwrap();
        self.inv_view_proj_mat = self.view_proj_mat.invert().unwrap();
    }
    
    // For your WGSL: pack matrices as arrays
    pub fn as_shader_data(&self) -> [f32; 64] {  // 4x4x4 matrices flattened
        let mut data = [0.0f32; 64];
        let mut idx = 0;
        
        // InvProj (first 16)
        for i in 0..4 {
            for j in 0..4 {
                data[idx] = self.inv_proj_mat[i][j];
                idx += 1;
            }
        }
        
        // InvView (next 16) 
        for i in 0..4 {
            for j in 0..4 {
                data[idx] = self.inv_view_mat[i][j];
                idx += 1;
            }
        }
        
        // ViewProj if needed, etc.
        data
    }
    
    // CPU-side ray generation (for testing)
    pub fn generate_primary_ray(&self, screen_pos: (u32, u32), screen_size: (u32, u32)) -> (Point3<f32>, Vector3<f32>) {
        let (width, height) = screen_size;
        let (x, y) = screen_pos;
        
        // NDC: [-1,1] screen space
        let ndc_x = (2.0 * (x as f32 + 0.5) / width as f32) - 1.0;
        let ndc_y = 1.0 - (2.0 * (y as f32 + 0.5) / height as f32);  // Y flip for Vulkan
        
        // Unproject far plane (z=1 in clip space) 
        let ndc = Vector4::new(ndc_x, ndc_y, 1.0, 1.0);  // Far plane
        let eye_space = self.inv_proj_mat * ndc;
        let dir_eye = Vector3::new(eye_space.x, eye_space.y, eye_space.z).normalize() / eye_space.w;
        
        // Transform to world space
        let dir_world = (self.inv_view_mat * Vector4::new(dir_eye.x, dir_eye.y, dir_eye.z, 0.0)).truncate();
        let pos_world = self.eye.to_vec();  // Camera position for primary rays
        
        (self.eye, dir_world.normalize())
    }
}

pub fn run() -> anyhow::Result<()> {
    env_logger::init();

    let event_loop = EventLoop::with_user_event().build()?;
    let mut app = App::new();
    event_loop.run_app(&mut app)?;

    Ok(())
}
