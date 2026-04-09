mod builder;
mod resources;

use crate::{AccessType, CommandRecorder, ImageLayout, ImageViewDescription, PipelineStage, QueueType};

pub use builder::TaskGraphBuilder;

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
