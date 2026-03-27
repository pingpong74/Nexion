use crate::{BufferId, ImageId};

pub struct TaskGraphImage {}

pub struct TaskGraphBuffer {}

pub struct Attachment {}

pub(crate) struct TaskGraphResourcePool {
    images: Vec<ImageId>,
    buffers: Vec<BufferId>,
}

impl TaskGraphResourcePool {}
