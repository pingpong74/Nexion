use std::collections::HashMap;

use super::{TaskGraphBufferId, TaskGraphImageId};
use crate::{AccessType, Buffer, BufferDescription, Image, ImageDescription, ImageLayout, ImageUsage, ImageView, ImageViewDescription, PipelineStage};

#[derive(Clone, Copy)]
pub(crate) struct ExternalSyncState {
    pub(crate) stage: PipelineStage,
    pub(crate) access: AccessType,
    pub(crate) layout: ImageLayout, // only meaningful for images
}

impl ExternalSyncState {
    pub(crate) fn uninitialised() -> Self {
        Self {
            stage: PipelineStage::TOP_OF_PIPE,
            access: AccessType::NONE,
            layout: ImageLayout::Undefined,
        }
    }
}

pub(crate) struct InnerTaskGraphImage {
    pub(crate) image: Image,
    pub(crate) transient_desc: Option<ImageDescription>,
    pub(crate) sync_state: ExternalSyncState,
    pub(crate) usage_flags: ImageUsage,
}

impl InnerTaskGraphImage {
    pub(crate) fn is_external(&self) -> bool {
        self.transient_desc.is_none()
    }
}

pub(crate) struct InnerTaskGraphBuffer {
    pub(crate) buffer: Buffer,
    pub(crate) transient_desc: Option<BufferDescription>,
    pub(crate) sync_state: ExternalSyncState,
}

impl InnerTaskGraphBuffer {
    pub(crate) fn is_external(&self) -> bool {
        self.transient_desc.is_none()
    }
}

pub(crate) struct TaskGraphResourcePool {
    pub(crate) images: Vec<InnerTaskGraphImage>,
    pub(crate) buffers: Vec<InnerTaskGraphBuffer>,
}

impl TaskGraphResourcePool {
    pub(crate) fn new() -> TaskGraphResourcePool {
        return TaskGraphResourcePool {
            images: vec![],
            buffers: vec![],
        };
    }

    pub(crate) fn add_external_image(&mut self, image: Image) -> TaskGraphImageId {
        let index = self.images.len() as u32;
        self.images.push(InnerTaskGraphImage {
            image,
            transient_desc: None,
            sync_state: ExternalSyncState::uninitialised(),
            usage_flags: ImageUsage::empty(),
        });
        TaskGraphImageId { index }
    }

    pub(crate) fn add_transient_image(&mut self, desc: ImageDescription) -> TaskGraphImageId {
        let index = self.images.len() as u32;
        self.images.push(InnerTaskGraphImage {
            image: Image::null(),
            transient_desc: Some(desc),
            sync_state: ExternalSyncState::uninitialised(),
            usage_flags: ImageUsage::empty(),
        });
        TaskGraphImageId { index }
    }

    pub(crate) fn add_external_buffer(&mut self, buffer: Buffer) -> TaskGraphBufferId {
        let index = self.buffers.len() as u32;
        self.buffers.push(InnerTaskGraphBuffer {
            buffer,
            transient_desc: None,
            sync_state: ExternalSyncState::uninitialised(),
        });
        TaskGraphBufferId { index }
    }

    pub(crate) fn add_transient_buffer(&mut self, desc: BufferDescription) -> TaskGraphBufferId {
        let index = self.buffers.len() as u32;
        self.buffers.push(InnerTaskGraphBuffer {
            buffer: Buffer::null(),
            transient_desc: Some(desc),
            sync_state: ExternalSyncState::uninitialised(),
        });
        TaskGraphBufferId { index }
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

pub(crate) struct ImageViewPool {
    views: HashMap<(Image, ImageViewDescription), ImageView>,
}

impl ImageViewPool {
    pub(crate) fn new() -> ImageViewPool {
        return ImageViewPool {
            views: HashMap::new(),
        };
    }

    pub(crate) fn add(&mut self, image: Image, view_desc: ImageViewDescription, view: ImageView) {
        self.views.insert((image, view_desc), view);
    }

    pub(crate) fn get(&self, image: Image, view_desc: ImageViewDescription) -> ImageView {
        *self.views.get(&(image, view_desc)).unwrap()
    }
}
