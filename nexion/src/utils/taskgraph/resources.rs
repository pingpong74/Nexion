use super::{TaskGraphBufferId, TaskGraphImageId};
use crate::{Buffer, Image};

pub(crate) struct InnerTaskGraphImage {
    pub(crate) image: Image,
    pub(crate) is_external: bool,
}

pub(crate) struct InnerTaskGraphBuffer {
    pub(crate) buffer: Buffer,
    pub(crate) is_external: bool,
}

pub(crate) struct TaskGraphResourcePool {
    images: Vec<InnerTaskGraphImage>,
    buffers: Vec<InnerTaskGraphBuffer>,
}

impl TaskGraphResourcePool {
    pub(crate) fn add_external_image(&mut self, image: Image) -> TaskGraphImageId {
        let id = self.images.len();
        self.images.push(InnerTaskGraphImage {
            image: image,
            is_external: true,
        });

        return TaskGraphImageId {
            index: id as u32,
        };
    }

    pub(crate) fn add_transient_image(&mut self) -> TaskGraphImageId {
        let id = self.images.len();
        self.images.push(InnerTaskGraphImage {
            image: Image::null(),
            is_external: false,
        });

        return TaskGraphImageId {
            index: id as u32,
        };
    }

    pub(crate) fn add_external_buffer(&mut self, buffer: Buffer) -> TaskGraphBufferId {
        let id = self.buffers.len();
        self.buffers.push(InnerTaskGraphBuffer {
            buffer: buffer,
            is_external: true,
        });

        return TaskGraphBufferId {
            index: id as u32,
        };
    }

    pub(crate) fn add_transient_buffer(&mut self) -> TaskGraphBufferId {
        let id = self.buffers.len();
        self.buffers.push(InnerTaskGraphBuffer {
            buffer: Buffer::null(),
            is_external: false,
        });

        return TaskGraphBufferId {
            index: id as u32,
        };
    }

    pub(crate) fn image(&self, id: &TaskGraphImageId) -> &InnerTaskGraphImage {
        return &self.images[id.index as usize];
    }

    pub(crate) fn image_mut(&mut self, id: &TaskGraphImageId) -> &mut InnerTaskGraphImage {
        return &mut self.images[id.index as usize];
    }

    pub(crate) fn buffer(&self, id: &TaskGraphBufferId) -> &InnerTaskGraphBuffer {
        return &self.buffers[id.index as usize];
    }

    pub(crate) fn buffer_mut(&mut self, id: &TaskGraphBufferId) -> &mut InnerTaskGraphBuffer {
        return &mut self.buffers[id.index as usize];
    }
}
