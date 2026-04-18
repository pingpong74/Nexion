use nexion::{utils::taskgraph::*, *};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::EventLoop,
    window::{Window, WindowAttributes},
};

struct FrameData {
    size: PhysicalSize<u32>,
}

struct Resources {
    pipeline: Pipeline,
    swapchain_img: TaskGraphImageId,
}

struct VulkanApp {
    device: Device,
    swapchain: Swapchain,
    task_graph: ExecutableTaskGraph<FrameData, Resources>,
}

fn main_pass(ti: &mut TaskGraphInterface, frame_data: &FrameData, resources: &Resources) {
    let swapchain_img_view =
        ti.image_view(resources.swapchain_img, ImageViewDescription::default());

    ti.recorder.begin_rendering(&RenderingBeginInfo {
        render_area: RenderArea {
            offset: Offset2D { x: 0, y: 0 },
            extent: Extent2D {
                width: frame_data.size.width,
                height: frame_data.size.height,
            },
        },
        rendering_flags: RenderingFlags::NONE,
        view_mask: 0,
        layer_count: 1,
        color_attachments: &[RenderingAttachment {
            image_view: swapchain_img_view,
            image_layout: ImageLayout::ColorAttachment,
            clear_value: ClearValue::ColorFloat([0.2, 0.2, 0.4, 1.0]),
            ..Default::default()
        }],
        depth_attachment: None,
        stencil_attachment: None,
    });

    ti.recorder.bind_pipeline(resources.pipeline);
    ti.recorder
        .set_viewport_and_scissor(frame_data.size.width, frame_data.size.height);
    ti.recorder.draw(6, 1, 0, 0);

    ti.recorder.end_rendering();
}

impl VulkanApp {
    fn new(window: &Window) -> VulkanApp {
        let size = window.inner_size();

        let instance = Instance::new(
            &window,
            &InstanceDescription {
                api_version: ApiVersion::VkApi1_3,
                enable_validation_layers: true,
            },
        );

        let device = instance.create_device(&DeviceDescription::default());

        let swapchain = device.create_swapchain(
            &window,
            &SwapchainDescription {
                image_count: 5,
                frames_in_flight: 1,
                width: size.width,
                height: size.height,
            },
        );

        let raster_pipeline =
            device.create_rasterization_pipeline(&RasterizationPipelineDescription {
                geometry: GeometryStage::Classic {
                    vertex_input: VertexInputDescription::default(),
                    topology: InputTopology::TriangleList,
                    vertex_shader: "shaders/vertex_shader.slang",
                },
                fragment_shader_path: "shaders/fragment_shader.slang",
                outputs: PipelineOutputs {
                    color: &[Format::Rgba16Float],
                    depth: None,
                    stencil: None,
                },
                ..Default::default()
            });

        let mut task_graph_builder = TaskGraphBuilder::new(&device);

        let swapchain_img = task_graph_builder.add_external_image(ImageId::null());

        task_graph_builder.add_task(
            TaskDescription {
                name: "Main pass",
                queue_type: QueueType::Graphics,
                attachments: vec![Attachment::Image {
                    image: swapchain_img,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::COLOR_ATTACHMENT_OUTPUT,
                    access: AccessType::COLOR_ATTACHMENT_WRITE,
                    layout: ImageLayout::ColorAttachment,
                }],
            },
            main_pass,
        );

        task_graph_builder.present(swapchain_img, &swapchain);

        let task_graph = task_graph_builder.compile(Resources {
            pipeline: raster_pipeline,
            swapchain_img: swapchain_img,
        });

        return VulkanApp {
            device: device,
            swapchain: swapchain,
            task_graph: task_graph,
        };
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        self.device.wait_idle();
        self.swapchain.recreate_swapchain(size.width, size.height);
        self.task_graph.resize(&self.swapchain);
    }

    fn render(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }

        let acquired_img = self.swapchain.acquire_image();

        self.task_graph.set_swapchain_image(&acquired_img);
        self.task_graph.execute(&FrameData { size });
    }
}

pub struct Runner {
    app: Option<VulkanApp>,
    window: Option<Window>,
}

impl Runner {
    pub fn new() -> Runner {
        return Runner {
            app: None,
            window: None,
        };
    }
}

impl ApplicationHandler for Runner {
    fn resumed(&mut self, event_loop: &winit::event_loop::ActiveEventLoop) {
        let window = event_loop
            .create_window(
                WindowAttributes::default()
                    .with_inner_size(winit::dpi::LogicalSize::new(1280.0, 720.0)),
            )
            .expect("Failed to create window");

        window
            .set_cursor_grab(winit::window::CursorGrabMode::Locked)
            .expect(":(");
        window.set_cursor_visible(false);

        self.app = Some(VulkanApp::new(&window));
        self.window = Some(window);
    }

    fn window_event(
        &mut self,
        event_loop: &winit::event_loop::ActiveEventLoop,
        _: winit::window::WindowId,
        event: winit::event::WindowEvent,
    ) {
        if self.window.is_none() || self.app.is_none() {
            return;
        }

        let window = self.window.as_ref().unwrap();
        let app = self.app.as_mut().unwrap();

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                app.render(window.inner_size());
                window.request_redraw();
            }
            WindowEvent::Resized(size) => {
                app.resize(size);
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().unwrap();

    let mut runner = Runner::new();

    event_loop.run_app(&mut runner).unwrap();
}
