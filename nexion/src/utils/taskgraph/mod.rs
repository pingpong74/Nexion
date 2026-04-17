mod builder;
mod executable;
mod resources;

pub use builder::*;

use crate::*;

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
}

pub(crate) struct TaskImageBarrier {
    pub(crate) task_image: TaskGraphImageId,
    pub(crate) old_layout: ImageLayout,
    pub(crate) new_layout: ImageLayout,
    pub(crate) src_stage: PipelineStage,
    pub(crate) dst_stage: PipelineStage,
    pub(crate) src_access: AccessType,
    pub(crate) dst_access: AccessType,
    pub(crate) subresources: ImageSubresources,
}

#[derive(Debug)]
pub(crate) struct SubmitScope {
    pub(crate) tasks: Vec<Vec<usize>>,
    //pub(crate) barriers: Vec<(Vec<TaskImageBarrier>, Vec<MemoryBarrier>)>,
    pub(crate) signals: u64,
    pub(crate) waits: Vec<TimelineWait>,
}

pub(crate) struct PresentInfo {
    //pub(crate) swapchain: Swapchain,
    pub(crate) swapchain_img: TaskGraphImageId,
}
