use std::collections::HashMap;

use super::{TaskGraphBufferId, TaskGraphImageId};
use crate::{utils::taskgraph::TransientMemoryInfo, *};

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Lifetime {
    Transient,
    Persistent,
    External,
}

pub(crate) struct InnerTaskGraphImage {
    pub(crate) images: Vec<ImageId>,
    pub(crate) lifetime: Lifetime,
    // only valid of Lifetime::Transient
    pub(crate) transient_desc: ImageDescription,
    pub(crate) transient_mem: TransientMemoryInfo,
}

pub(crate) struct InnerTaskGraphBuffer {
    pub(crate) buffers: Vec<BufferId>,
    pub(crate) lifetime: Lifetime,
    // only valid of Lifetime::Transient
    pub(crate) transient_desc: BufferDescription,
    pub(crate) transient_mem: TransientMemoryInfo,
}

pub(crate) struct TaskGraphResourcePool {
    pub(crate) images: Vec<InnerTaskGraphImage>,
    pub(crate) buffers: Vec<InnerTaskGraphBuffer>,
    pub(crate) frames_in_flight: usize,
}

impl TaskGraphResourcePool {
    pub(crate) fn new(frames_in_flight: usize) -> TaskGraphResourcePool {
        return TaskGraphResourcePool {
            images: vec![],
            buffers: vec![],
            frames_in_flight: frames_in_flight,
        };
    }

    pub(crate) fn add_persistent_buffer(&mut self, buffers: Vec<BufferId>) -> TaskGraphBufferId {
        let id = self.buffers.len();

        self.buffers.push(InnerTaskGraphBuffer {
            buffers,
            lifetime: Lifetime::Persistent,
            transient_desc: BufferDescription::default(),
            transient_mem: TransientMemoryInfo::default(),
        });

        return TaskGraphBufferId {
            index: id as u32,
        };
    }

    pub(crate) fn add_persistent_image(&mut self, images: Vec<ImageId>) -> TaskGraphImageId {
        let id = self.images.len();

        self.images.push(InnerTaskGraphImage {
            images,
            lifetime: Lifetime::Persistent,
            transient_desc: ImageDescription::default(),
            transient_mem: TransientMemoryInfo::default(),
        });

        return TaskGraphImageId {
            index: id as u32,
        };
    }

    pub(crate) fn add_per_frame_external_image(&mut self, images: &[ImageId]) -> TaskGraphImageId {
        assert!(images.len() == self.frames_in_flight);
        let index = self.images.len();

        self.images.push(InnerTaskGraphImage {
            images: Vec::from(images),
            lifetime: Lifetime::External,
            transient_desc: ImageDescription::default(),
            transient_mem: TransientMemoryInfo::default(),
        });

        return TaskGraphImageId {
            index: index as u32,
        };
    }

    pub(crate) fn add_per_frame_external_buffer(&mut self, buffers: &[BufferId]) -> TaskGraphBufferId {
        assert!(buffers.len() == self.frames_in_flight);
        let index = self.buffers.len();

        self.buffers.push(InnerTaskGraphBuffer {
            buffers: Vec::from(buffers),
            lifetime: Lifetime::External,
            transient_desc: BufferDescription::default(),
            transient_mem: TransientMemoryInfo::default(),
        });

        return TaskGraphBufferId {
            index: index as u32,
        };
    }

    pub(crate) fn add_external_image(&mut self, image: ImageId) -> TaskGraphImageId {
        let index = self.images.len() as u32;

        let images = vec![image; self.frames_in_flight];

        self.images.push(InnerTaskGraphImage {
            images: images,
            lifetime: Lifetime::External,
            transient_desc: ImageDescription::default(),
            transient_mem: TransientMemoryInfo::default(),
        });
        TaskGraphImageId { index }
    }

    pub(crate) fn add_transient_image(&mut self, desc: ImageDescription) -> TaskGraphImageId {
        let index = self.images.len() as u32;

        self.images.push(InnerTaskGraphImage {
            images: vec![ImageId::null(); self.frames_in_flight],
            lifetime: Lifetime::Transient,
            transient_desc: desc,
            transient_mem: TransientMemoryInfo::default(),
        });
        TaskGraphImageId { index }
    }

    pub(crate) fn add_external_buffer(&mut self, buffer: BufferId) -> TaskGraphBufferId {
        let index = self.buffers.len() as u32;
        let buffers = vec![buffer; self.frames_in_flight];

        self.buffers.push(InnerTaskGraphBuffer {
            buffers: buffers,
            lifetime: Lifetime::External,
            transient_desc: BufferDescription::default(),
            transient_mem: TransientMemoryInfo::default(),
        });
        TaskGraphBufferId { index }
    }

    pub(crate) fn add_transient_buffer(&mut self, desc: BufferDescription) -> TaskGraphBufferId {
        let index = self.buffers.len() as u32;

        self.buffers.push(InnerTaskGraphBuffer {
            buffers: vec![BufferId::null(); self.frames_in_flight],
            lifetime: Lifetime::Transient,
            transient_desc: desc,
            transient_mem: TransientMemoryInfo::default(),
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
    pub(crate) views: HashMap<(ImageId, ImageViewDescription), ImageViewId>,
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
