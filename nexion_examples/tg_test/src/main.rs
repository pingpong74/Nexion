use nexion::{utils::taskgraph::*, *};
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::WindowEvent,
    event_loop::EventLoop,
    window::{Window, WindowAttributes},
};

struct FrameData {}

struct Resources {}

struct VulkanApp {
    device: Device,
    swapchain: Swapchain,
}

fn test_pass(_: &mut TaskGraphInterface, _: &FrameData, _: &Resources) {}

fn test_tg(device: &Device, swapchain: &Swapchain) {
    let mut builder = TaskGraphBuilder::<FrameData, Resources>::new(device);

    let a = builder.add_transient_buffer(BufferDescription {
        usage: BufferUsage::all(),
        size: 128,
        memory_type: MemoryType::DeviceLocal,
        create_mapped: false,
    });

    let b = builder.add_transient_buffer(BufferDescription {
        usage: BufferUsage::all(),
        size: 128,
        memory_type: MemoryType::DeviceLocal,
        create_mapped: false,
    });

    let c = builder.add_external_buffer(BufferId::null());

    builder.add_task(
        TaskDescription {
            name: "A",
            queue_type: QueueType::Graphics,
            attachments: vec![Attachment::Buffer {
                buffer: a,
                stage: PipelineStage::VERTEX_SHADER,
                access: AccessType::SHADER_WRITE,
            }],
        },
        |_, _, _| {},
    );

    builder.add_task(
        TaskDescription {
            name: "B",
            queue_type: QueueType::Graphics,
            attachments: vec![Attachment::Buffer {
                buffer: a,
                stage: PipelineStage::VERTEX_SHADER,
                access: AccessType::SHADER_READ,
            }],
        },
        |_, _, _| {},
    );

    builder.add_task(
        TaskDescription {
            name: "C",
            queue_type: QueueType::Graphics,
            attachments: vec![Attachment::Buffer {
                buffer: b,
                stage: PipelineStage::TOP_OF_PIPE,
                access: AccessType::SHADER_WRITE,
            }],
        },
        |_, _, _| {},
    );

    builder.add_task(
        TaskDescription {
            name: "D",
            queue_type: QueueType::Graphics,
            attachments: vec![Attachment::Buffer {
                buffer: b,
                stage: PipelineStage::VERTEX_SHADER,
                access: AccessType::SHADER_READ,
            }],
        },
        |_, _, _| {},
    );

    let _ = builder.compile(Resources {});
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

        test_tg(&device, &swapchain);

        return VulkanApp {
            device: device,
            swapchain: swapchain,
        };
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {}

    fn render(&mut self, size: PhysicalSize<u32>) {}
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
                //app.render(window.inner_size());
                //window.request_redraw();
            }
            WindowEvent::Resized(size) => {
                //app.resize(size);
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
