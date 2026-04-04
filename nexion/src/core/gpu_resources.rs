use ash::vk;

use crate::backend::{gpu_resources::AllocationId, pipelines::PipelineSlot};

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Buffer {
    pub(crate) handle: vk::Buffer,
    pub(crate) address: vk::DeviceAddress,
    pub(crate) allocation: AllocationId,
}

impl Buffer {
    pub const fn null() -> Buffer {
        return Buffer {
            handle: vk::Buffer::null(),
            address: 0,
            allocation: AllocationId::null(),
        };
    }

    pub fn get_device_address(&self) -> vk::DeviceSize {
        return self.address;
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Image {
    pub(crate) handle: vk::Image,
    pub(crate) format: vk::Format,
    pub(crate) allocation: AllocationId,
}

impl Image {
    pub const fn null() -> Image {
        return Image {
            handle: vk::Image::null(),
            format: vk::Format::R16G16B16_UINT,
            allocation: AllocationId::null(),
        };
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct Sampler {
    pub(crate) handle: vk::Sampler,
}

impl Sampler {
    pub const fn null() -> Sampler {
        return Sampler { handle: vk::Sampler::null() };
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct ImageView {
    pub(crate) handle: vk::ImageView,
    pub(crate) image: vk::Image,
}

impl ImageView {
    pub const fn null() -> ImageView {
        return ImageView {
            handle: vk::ImageView::null(),
            image: vk::Image::null(),
        };
    }
}

// pipelines

#[derive(Copy, Clone, Eq, PartialEq)]
pub enum Pipeline {
    Rasterization(PipelineSlot),
    Compute(PipelineSlot),
}

impl Pipeline {
    pub(crate) fn get_slot(&self) -> PipelineSlot {
        return match self {
            Pipeline::Compute(id) => *id,
            Pipeline::Rasterization(id) => *id,
        };
    }
}
