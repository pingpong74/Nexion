mod builder;
mod resources;

use crate::{AccessType, ImageLayout, ImageView, PipelineStage, QueueType};

pub use builder::TaskGraphBuilder;

pub struct TaskGraphImageId {
    pub(crate) index: u32,
}

pub struct TaskGraphBufferId {
    pub(crate) index: u32,
}

pub enum Attachment {
    Image {
        image: TaskGraphImageId,
        image_view: ImageView,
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

pub struct TaskGraphInterface {}
