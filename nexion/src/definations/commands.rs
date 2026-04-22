use ash::vk;
use std::u64;

use crate::*;

use crate::{BufferId, ExecutableCommandBuffer, Fence, ImageId, ImageViewId, Semaphore};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QueueType {
    Graphics,
    Transfer,
    Compute,
    None,
}

#[derive(Debug, Clone, Copy)]
pub enum CommandBufferUsage {
    OneTimeSubmit,
    RenderPassContinue,
    SimultaneousUse,
}

impl CommandBufferUsage {
    pub(crate) const fn to_vk_flags(&self) -> vk::CommandBufferUsageFlags {
        match self {
            Self::OneTimeSubmit => vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            Self::RenderPassContinue => vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE,
            Self::SimultaneousUse => vk::CommandBufferUsageFlags::SIMULTANEOUS_USE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IndexType {
    Uint32,
    Uint16,
}

impl IndexType {
    pub(crate) const fn to_vk_flag(&self) -> vk::IndexType {
        match self {
            Self::Uint32 => vk::IndexType::UINT32,
            Self::Uint16 => vk::IndexType::UINT16,
        }
    }
}

// Render begin info
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderArea {
    pub offset: Offset2D,
    pub extent: Extent2D,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadOp {
    Load,
    Clear,
    DontCare,
}

impl LoadOp {
    #[inline]
    pub(crate) const fn to_vk(&self) -> vk::AttachmentLoadOp {
        match self {
            Self::Load => vk::AttachmentLoadOp::LOAD,
            Self::Clear => vk::AttachmentLoadOp::CLEAR,
            Self::DontCare => vk::AttachmentLoadOp::DONT_CARE,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StoreOp {
    Store,
    DontCare,
    None,
}

impl StoreOp {
    #[inline]
    pub(crate) const fn to_vk(&self) -> vk::AttachmentStoreOp {
        match self {
            Self::Store => vk::AttachmentStoreOp::STORE,
            Self::DontCare => vk::AttachmentStoreOp::DONT_CARE,
            Self::None => vk::AttachmentStoreOp::NONE,
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum ResolveMode {
    None,
    SampleZero,
    Average,
    Min,
    Max,
}

impl ResolveMode {
    #[inline]
    pub(crate) const fn to_vk(&self) -> vk::ResolveModeFlags {
        match self {
            Self::None => vk::ResolveModeFlags::NONE,
            Self::SampleZero => vk::ResolveModeFlags::SAMPLE_ZERO,
            Self::Average => vk::ResolveModeFlags::AVERAGE,
            Self::Min => vk::ResolveModeFlags::MIN,
            Self::Max => vk::ResolveModeFlags::MAX,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ClearValue {
    ColorFloat([f32; 4]),
    ColorInt([i32; 4]),
    ColorUint([u32; 4]),
    DepthStencil {
        depth: f32,
        stencil: u32,
    },
}

impl ClearValue {
    #[inline]
    pub(crate) const fn to_vk(&self) -> vk::ClearValue {
        match self {
            Self::ColorFloat(v) => vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: *v,
                },
            },
            Self::ColorInt(v) => vk::ClearValue {
                color: vk::ClearColorValue { int32: *v },
            },
            Self::ColorUint(v) => vk::ClearValue {
                color: vk::ClearColorValue { uint32: *v },
            },
            Self::DepthStencil {
                depth,
                stencil,
            } => vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: *depth,
                    stencil: *stencil,
                },
            },
        }
    }

    /// Common helper for zero clear
    pub const fn black() -> Self {
        Self::ColorFloat([0.0, 0.0, 0.0, 1.0])
    }

    /// Common helper for white clear
    pub const fn white() -> Self {
        Self::ColorFloat([1.0, 1.0, 1.0, 1.0])
    }

    /// Common helper for depth clear
    pub const fn depth_one() -> Self {
        Self::DepthStencil {
            depth: 1.0,
            stencil: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RenderingAttachment {
    pub image_view: ImageViewId,
    pub image_layout: ImageLayout,
    pub resolve_mode: ResolveMode,
    pub resolve_image_view: Option<ImageViewId>,
    pub resolve_image_layout: ImageLayout,
    pub load_op: LoadOp,
    pub store_op: StoreOp,
    pub clear_value: ClearValue,
}

impl Default for RenderingAttachment {
    fn default() -> Self {
        Self {
            image_view: ImageViewId {
                id: u64::max_value(),
            },
            image_layout: ImageLayout::Undefined,
            resolve_image_view: None,
            resolve_image_layout: ImageLayout::Undefined,
            load_op: LoadOp::Clear,
            store_op: StoreOp::Store,
            resolve_mode: ResolveMode::None,
            clear_value: ClearValue::ColorFloat([0.0, 0.0, 0.0, 0.0]),
        }
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct RenderingFlags: u32 {
        const NONE = 0;
        const CONTENTS_SECONDARY_COMMAND_BUFFERS = vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS.as_raw();
        const SUSPENDING = vk::RenderingFlags::SUSPENDING.as_raw();
        const RESUMING = vk::RenderingFlags::RESUMING.as_raw();
    }
}

impl RenderingFlags {
    pub const fn to_vk(self) -> vk::RenderingFlags {
        vk::RenderingFlags::from_raw(self.bits())
    }
}
pub struct RenderingBeginInfo<'a> {
    pub render_area: RenderArea,
    pub rendering_flags: RenderingFlags,
    pub view_mask: u32,
    pub layer_count: u32,
    pub color_attachments: &'a [RenderingAttachment],
    pub depth_attachment: Option<RenderingAttachment>,
    pub stencil_attachment: Option<RenderingAttachment>,
}

impl<'a> Default for RenderingBeginInfo<'a> {
    fn default() -> Self {
        Self {
            render_area: RenderArea {
                offset: Offset2D { x: 0, y: 0 },
                extent: Extent2D {
                    width: 0,
                    height: 0,
                },
            },
            rendering_flags: RenderingFlags::NONE,
            view_mask: 0,
            layer_count: 0,
            color_attachments: &[],
            depth_attachment: None,
            stencil_attachment: None,
        }
    }
}

// Indirect draw

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DrawIndirectCommand {
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DrawIndexedIndirectCommand {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: u32,
    pub first_instance: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawIndirectInfo {
    pub buffer: BufferId,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawIndexedIndirectInfo {
    pub buffer: BufferId,
    pub offset: u64,
    pub draw_count: u32,
    pub stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawIndirectCountInfo {
    pub buffer: BufferId,
    pub offset: u64,
    pub count_buffer: BufferId,
    pub count_offset: u64,
    pub max_draw_count: u32,
    pub stride: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawIndexedIndirectCountInfo {
    pub buffer: BufferId,
    pub offset: u64,
    pub count_buffer: BufferId,
    pub count_offset: u64,
    pub max_draw_count: u32,
    pub stride: u32,
}

// Compute
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DispatchInfo {
    pub group_count_x: u32,
    pub group_count_y: u32,
    pub group_count_z: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DispatchIndirectInfo {
    pub buffer: BufferId,
    pub offset: u64,
}

// Copy commands
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CopyRegion {
    pub src_offset: u64,
    pub dst_offset: u64,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BufferCopyInfo<'a> {
    pub src_buffer: BufferId,
    pub dst_buffer: BufferId,
    pub regions: &'a [CopyRegion],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BufferFillInfo {
    pub buffer: BufferId,
    pub offset: u64,
    pub size: u64,
    pub data: u32,
}

pub struct BufferUpdateInfo<'a, T: Copy> {
    pub buffer: BufferId,
    pub offset: u64,
    pub data: &'a [T],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BufferImageCopyInfo<'s> {
    pub buffer: BufferId,
    pub image: ImageId,
    pub dst_image_layout: ImageLayout,
    pub region: &'s [BufferImageCopyRegion],
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BufferImageCopyRegion {
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: ImageSubresources,
    pub image_offset: Offset3D,
    pub image_extent: Extent3D,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageCopyInfo {
    pub src_image: ImageId,
    pub src_image_layout: ImageLayout,
    pub dst_image: ImageId,
    pub dst_image_layout: ImageLayout,
    pub region: ImageCopyRegion,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageCopyRegion {
    pub src_subresource: ImageSubresources,
    pub src_offset: Offset3D,
    pub dst_subresource: ImageSubresources,
    pub dst_offset: Offset3D,
    pub extent: Extent3D,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlitInfo<'a> {
    pub src_image: ImageId,
    pub src_layout: ImageLayout,
    pub dst_image: ImageId,
    pub dst_layout: ImageLayout,
    pub regions: &'a [BlitRegion],
    pub filter: Filter,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlitRegion {
    pub src_subresource: ImageSubresources,
    pub src_offsets: [Offset3D; 2],
    pub dst_subresource: ImageSubresources,
    pub dst_offsets: [Offset3D; 2],
}

// Memory barriers
bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct PipelineStage: u64 {
        const NONE = 0;

        const TOP_OF_PIPE = vk::PipelineStageFlags2::TOP_OF_PIPE.as_raw();
        const BOTTOM_OF_PIPE = vk::PipelineStageFlags2::BOTTOM_OF_PIPE.as_raw();
        const DRAW_INDIRECT = vk::PipelineStageFlags2::DRAW_INDIRECT.as_raw();
        const VERTEX_INPUT = vk::PipelineStageFlags2::VERTEX_INPUT.as_raw();
        const VERTEX_SHADER = vk::PipelineStageFlags2::VERTEX_SHADER.as_raw();
        const TESSELLATION_CONTROL_SHADER = vk::PipelineStageFlags2::TESSELLATION_CONTROL_SHADER.as_raw();
        const TESSELLATION_EVALUATION_SHADER = vk::PipelineStageFlags2::TESSELLATION_EVALUATION_SHADER.as_raw();
        const GEOMETRY_SHADER = vk::PipelineStageFlags2::GEOMETRY_SHADER.as_raw();
        const FRAGMENT_SHADER = vk::PipelineStageFlags2::FRAGMENT_SHADER.as_raw();
        const EARLY_FRAGMENT_TESTS = vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS.as_raw();
        const LATE_FRAGMENT_TESTS = vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS.as_raw();
        const COLOR_ATTACHMENT_OUTPUT = vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT.as_raw();
        const COMPUTE_SHADER = vk::PipelineStageFlags2::COMPUTE_SHADER.as_raw();

        const ALL_TRANSFER = vk::PipelineStageFlags2::ALL_TRANSFER.as_raw();
        const TRANSFER = vk::PipelineStageFlags2::TRANSFER.as_raw();
        const COPY = vk::PipelineStageFlags2::COPY.as_raw();
        const RESOLVE = vk::PipelineStageFlags2::RESOLVE.as_raw();
        const BLIT = vk::PipelineStageFlags2::BLIT.as_raw();
        const CLEAR = vk::PipelineStageFlags2::CLEAR.as_raw();

        const RAY_TRACING_SHADER = vk::PipelineStageFlags2::RAY_TRACING_SHADER_KHR.as_raw();
        const ACCELERATION_STRUCTURE_BUILD = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw();
        const ACCELERATION_STRUCTURE_COPY = vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_COPY_KHR.as_raw();

        const HOST = vk::PipelineStageFlags2::HOST.as_raw();
        const ALL_GRAPHICS = vk::PipelineStageFlags2::ALL_GRAPHICS.as_raw();
        const ALL_COMMANDS = vk::PipelineStageFlags2::ALL_COMMANDS.as_raw();
    }
}

impl PipelineStage {
    #[inline]
    pub const fn to_vk(self) -> vk::PipelineStageFlags2 {
        vk::PipelineStageFlags2::from_raw(self.bits())
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct AccessType: u64 {
        const NONE = 0;

        const INDIRECT = vk::AccessFlags2::INDIRECT_COMMAND_READ.as_raw();
        const INDEX_READ = vk::AccessFlags2::INDEX_READ.as_raw();
        const VERTEX_READ = vk::AccessFlags2::VERTEX_ATTRIBUTE_READ.as_raw();
        const UNIFORM_READ = vk::AccessFlags2::UNIFORM_READ.as_raw();
        const SHADER_READ = vk::AccessFlags2::SHADER_READ.as_raw();
        const SHADER_WRITE = vk::AccessFlags2::SHADER_WRITE.as_raw();
        const COLOR_ATTACHMENT_READ = vk::AccessFlags2::COLOR_ATTACHMENT_READ.as_raw();
        const COLOR_ATTACHMENT_WRITE = vk::AccessFlags2::COLOR_ATTACHMENT_WRITE.as_raw();
        const DEPTH_STENCIL_READ = vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ.as_raw();
        const DEPTH_STENCIL_WRITE = vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw();
        const TRANSFER_READ = vk::AccessFlags2::TRANSFER_READ.as_raw();
        const TRANSFER_WRITE = vk::AccessFlags2::TRANSFER_WRITE.as_raw();
    }
}

impl AccessType {
    #[inline]
    pub const fn to_vk(self) -> vk::AccessFlags2 {
        vk::AccessFlags2::from_raw(self.bits())
    }

    pub fn is_read(self) -> bool {
        self.intersects(Self::INDIRECT | Self::INDEX_READ | Self::VERTEX_READ | Self::UNIFORM_READ | Self::SHADER_READ | Self::COLOR_ATTACHMENT_READ | Self::DEPTH_STENCIL_READ | Self::TRANSFER_READ)
    }

    pub fn is_write(self) -> bool {
        self.intersects(Self::SHADER_WRITE | Self::COLOR_ATTACHMENT_WRITE | Self::DEPTH_STENCIL_WRITE | Self::TRANSFER_WRITE)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryBarrier {
    pub src_stage: PipelineStage,
    pub dst_stage: PipelineStage,
    pub src_access: AccessType,
    pub dst_access: AccessType,
}

impl Default for MemoryBarrier {
    fn default() -> Self {
        return MemoryBarrier {
            src_stage: PipelineStage::NONE,
            dst_stage: PipelineStage::NONE,
            src_access: AccessType::NONE,
            dst_access: AccessType::NONE,
        };
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageBarrier {
    pub image: ImageId,
    pub old_layout: ImageLayout,
    pub new_layout: ImageLayout,
    pub src_stage: PipelineStage,
    pub dst_stage: PipelineStage,
    pub src_access: AccessType,
    pub dst_access: AccessType,
    pub src_queue: QueueType,
    pub dst_queue: QueueType,
    pub subresources: ImageSubresources,
}

impl Default for ImageBarrier {
    fn default() -> Self {
        return ImageBarrier {
            image: ImageId::null(),
            old_layout: ImageLayout::Undefined,
            new_layout: ImageLayout::Undefined,
            src_stage: PipelineStage::NONE,
            dst_stage: PipelineStage::NONE,
            src_access: AccessType::NONE,
            dst_access: AccessType::NONE,
            src_queue: QueueType::None,
            dst_queue: QueueType::None,
            subresources: ImageSubresources::default(),
        };
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BufferBarrier {
    pub buffer: BufferId,
    pub src_stage: PipelineStage,
    pub dst_stage: PipelineStage,
    pub src_access: AccessType,
    pub dst_access: AccessType,
    pub src_queue: QueueType,
    pub dst_queue: QueueType,
    pub offset: u64,
    pub size: u64,
}

impl Default for BufferBarrier {
    fn default() -> Self {
        return BufferBarrier {
            buffer: BufferId {
                id: u64::MAX,
            },
            src_stage: PipelineStage::NONE,
            dst_stage: PipelineStage::NONE,
            src_access: AccessType::NONE,
            dst_access: AccessType::NONE,
            src_queue: QueueType::None,
            dst_queue: QueueType::None,
            offset: 0,
            size: vk::WHOLE_SIZE,
        };
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Barrier {
    Memory(MemoryBarrier),
    Image(ImageBarrier),
    Buffer(BufferBarrier),
}

// Mesh shaders

pub struct DrawMeshTasksIndirect {}

//Submit info
#[derive(Debug)]
pub struct SemaphoreInfo {
    pub semaphore: Semaphore,
    pub pipeline_stage: PipelineStage,
    pub value: Option<u64>,
}

#[derive(Debug)]
pub struct SubmitInfo<'a> {
    pub command_buffers: &'a [ExecutableCommandBuffer],
    pub wait_semaphores: &'a [SemaphoreInfo],
    pub signal_semaphores: &'a [SemaphoreInfo],
}

pub struct QueueSubmitInfo<'a> {
    pub fence: Option<Fence>,
    pub submits: &'a [SubmitInfo<'a>],
}
