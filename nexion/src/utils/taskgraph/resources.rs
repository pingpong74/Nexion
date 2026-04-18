use std::collections::HashMap;

use super::{TaskGraphBufferId, TaskGraphImageId};
use crate::*;

pub(crate) struct InnerTaskGraphImage {
    pub(crate) image: ImageId,
    pub(crate) transient_desc: Option<ImageDescription>,
}

impl InnerTaskGraphImage {
    pub(crate) fn is_external(&self) -> bool {
        self.transient_desc.is_none()
    }
}

pub(crate) struct InnerTaskGraphBuffer {
    pub(crate) buffer: BufferId,
    pub(crate) transient_desc: Option<BufferDescription>,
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

    pub(crate) fn add_external_image(&mut self, image: ImageId) -> TaskGraphImageId {
        let index = self.images.len() as u32;
        self.images.push(InnerTaskGraphImage {
            image,
            transient_desc: None,
        });
        TaskGraphImageId { index }
    }

    pub(crate) fn add_transient_image(&mut self, desc: ImageDescription) -> TaskGraphImageId {
        let index = self.images.len() as u32;
        self.images.push(InnerTaskGraphImage {
            image: ImageId::null(),
            transient_desc: Some(desc),
        });
        TaskGraphImageId { index }
    }

    pub(crate) fn add_external_buffer(&mut self, buffer: BufferId) -> TaskGraphBufferId {
        let index = self.buffers.len() as u32;
        self.buffers.push(InnerTaskGraphBuffer {
            buffer,
            transient_desc: None,
        });
        TaskGraphBufferId { index }
    }

    pub(crate) fn add_transient_buffer(&mut self, desc: BufferDescription) -> TaskGraphBufferId {
        let index = self.buffers.len() as u32;
        self.buffers.push(InnerTaskGraphBuffer {
            buffer: BufferId::null(),
            transient_desc: Some(desc),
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
    views: HashMap<(ImageId, ImageViewDescription), ImageViewId>,
}

impl ImageViewPool {
    pub(crate) fn new() -> ImageViewPool {
        return ImageViewPool {
            views: HashMap::new(),
        };
    }

    pub(crate) fn add(&mut self, image: ImageId, view_desc: ImageViewDescription, view: ImageViewId) {
        self.views.insert((image, view_desc), view);
    }

    pub(crate) fn get(&self, image: ImageId, view_desc: ImageViewDescription) -> Option<ImageViewId> {
        self.views.get(&(image, view_desc)).map(|v| *v)
    }

    pub(crate) fn add_swapchain_img(&mut self, image: ImageId, image_view: ImageViewId) {
        self.views.entry((image, ImageViewDescription::default())).or_insert(image_view);
    }
}
