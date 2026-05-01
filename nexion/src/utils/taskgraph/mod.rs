mod builder;
mod executable;
mod resources;

use ash::vk;
pub use builder::*;
pub use executable::*;
use gpu_allocator::{MemoryLocation, vulkan::Allocation};

use crate::{
    utils::taskgraph::resources::{ImageViewPool, TaskGraphResourcePool},
    *,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TaskGraphImageId {
    pub(crate) index: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TaskGraphBufferId {
    pub(crate) index: u32,
}

pub enum Attachment {
    Image {
        image: TaskGraphImageId,
        image_view_desc: ImageViewDescription,
        stage: PipelineStage,
        access: AccessType,
        layout: ImageLayout,
    },
    Buffer {
        buffer: TaskGraphBufferId,
        stage: PipelineStage,
        access: AccessType,
    },
}

pub struct TaskDescription {
    pub name: &'static str,
    pub queue_type: QueueType,
    pub attachments: Vec<Attachment>,
}

pub struct TaskGraphInterface<'s> {
    pub recorder: &'s mut CommandRecorder,
    pub device: &'s Device,
    pub(crate) resource_pool: &'s TaskGraphResourcePool,
    pub(crate) image_view_pool: &'s ImageViewPool,
    pub(crate) curr_frame: usize,
}

impl<'s> TaskGraphInterface<'s> {
    pub fn image(&self, id: TaskGraphImageId) -> ImageId {
        self.resource_pool.image(&id).images[self.curr_frame]
    }

    pub fn buffer(&self, id: TaskGraphBufferId) -> BufferId {
        self.resource_pool.buffer(&id).buffers[self.curr_frame]
    }

    pub fn image_view(&self, id: TaskGraphImageId, view_desc: ImageViewDescription) -> ImageViewId {
        let image = self.resource_pool.image(&id).images[self.curr_frame];
        self.image_view_pool.get(image, view_desc).expect("image view not found, was it registered as an attachment?")
    }
}

#[derive(Debug)]
pub(crate) struct TimelineWait {
    pub(crate) signal: u64,
    pub(crate) pipeline_stage: PipelineStage,
    pub(crate) queue_type: QueueType,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct TaskImageBarrier {
    pub(crate) image_id: TaskGraphImageId,
    pub(crate) old_layout: ImageLayout,
    pub(crate) new_layout: ImageLayout,
    pub(crate) src_stage: PipelineStage,
    pub(crate) dst_stage: PipelineStage,
    pub(crate) src_access: AccessType,
    pub(crate) dst_access: AccessType,
    pub(crate) subresources: ImageSubresources,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResourceKind {
    Image,
    Buffer,
}

pub(crate) struct TransientMemoryBlock {
    memory: Allocation,
    size: u64,
    mem_type: MemoryLocation,
}

impl Default for TransientMemoryBlock {
    fn default() -> Self {
        return TransientMemoryBlock {
            memory: Allocation::default(),
            size: 0,
            mem_type: MemoryLocation::Unknown,
        };
    }
}

#[derive(Debug, Clone)]
pub(crate) struct TransientMemoryInfo {
    requirements: vk::MemoryRequirements,
    res_kind: ResourceKind,
    offset: u64,
    res_idx: usize,
    start_step: u32,
    end_step: u32,
}

impl Default for TransientMemoryInfo {
    fn default() -> Self {
        return TransientMemoryInfo {
            requirements: vk::MemoryRequirements::default(),
            res_kind: ResourceKind::Buffer,
            offset: 0,
            res_idx: 0,
            start_step: 0,
            end_step: 0,
        };
    }
}

#[derive(Debug)]
pub(crate) struct CompiledBatch {
    tasks: Vec<usize>,
    img_barriers: Vec<TaskImageBarrier>,
    memory_barriers: Vec<MemoryBarrier>,
}

#[derive(Debug)]
pub(crate) struct SubmitScope {
    pub(crate) batches: Vec<CompiledBatch>,
    pub(crate) signals: u64,
    pub(crate) signal_stage: PipelineStage,
    pub(crate) waits: Vec<TimelineWait>,
    pub(crate) wait_acquire: bool,
    pub(crate) signal_present: bool,
}

pub(crate) struct PresentInfo {
    pub(crate) swapchain_img: TaskGraphImageId,
    pub(crate) pre_signal_present_barrier: TaskImageBarrier,
    pub(crate) present_semaphore: Semaphore,
    pub(crate) wait_semaphore: Semaphore,
    pub(crate) fence: Fence,
}

pub(crate) struct PerFrameData {
    pub(crate) command_recorders: [CommandRecorder; 3],
    pub(crate) transient_memory_blocks: [Option<TransientMemoryBlock>; 3],
    pub(crate) last_signaled_values: [u64; 3],
    pub(crate) queue_semaphores: [Semaphore; 3],
}

fn queue_from_index(i: usize) -> QueueType {
    return match i {
        0 => QueueType::Graphics,
        1 => QueueType::Transfer,
        2 => QueueType::Compute,
        _ => panic!(),
    };
}
