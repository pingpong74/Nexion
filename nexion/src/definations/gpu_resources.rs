use ash::vk;

use crate::Extent3D;

use gpu_allocator::MemoryLocation;

/// Specifies the desired properties for a memory allocation.
///
/// These variants typically correspond to strategies for choosing
/// the best available Vulkan memory type on the device.
/// Maps to vulkan memory allocator
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryType {
    /// Memory that resides on the **GPU** (Device).
    ///
    /// This memory is typically the fastest for the GPU to access for operations
    /// like rendering or compute, but it is often **inaccessible to the CPU**.
    /// Used for resources like render targets and high-performance buffers.
    DeviceLocal,

    /// Memory that prefers properties making it efficiently **accessible by the Host (CPU)**,
    /// while still allowing the Device (GPU) to use it.
    PreferHost,

    HostVisible,

    /// Allows the allocator to **automatically select** the most appropriate
    /// memory type based on the resource's usage flags and desired properties.
    Auto,
}

impl MemoryType {
    pub(crate) const fn to_vk_flag(&self) -> MemoryLocation {
        match self {
            Self::DeviceLocal => MemoryLocation::GpuOnly,
            Self::PreferHost => MemoryLocation::CpuToGpu,
            Self::HostVisible => MemoryLocation::GpuToCpu,
            Self::Auto => MemoryLocation::Unknown,
        }
    }
}

bitflags::bitflags! {
    /// A wrapper struct for Vulkan's buffer usage flags (`vk::BufferUsageFlags`).
    ///
    /// Can be combined using Bitwise Or (|)
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct BufferUsage: u32 {
        const STORAGE = vk::BufferUsageFlags::STORAGE_BUFFER.as_raw();
        const VERTEX = vk::BufferUsageFlags::VERTEX_BUFFER.as_raw();
        const INDEX = vk::BufferUsageFlags::INDEX_BUFFER.as_raw();
        const UNIFORM = vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw();
        const INDIRECT = vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw();
        const TRANSFER_SRC = vk::BufferUsageFlags::TRANSFER_SRC.as_raw();
        const TRANSFER_DST = vk::BufferUsageFlags::TRANSFER_DST.as_raw();
    }
}

impl BufferUsage {
    #[inline]
    pub const fn to_vk(self) -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::from_raw(self.bits())
    }
}

/// Buffer descriptions, create mapped works only for perfer host memory type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDescription {
    pub usage: BufferUsage,
    pub size: vk::DeviceSize,
    pub memory_type: MemoryType,
}

impl Default for BufferDescription {
    fn default() -> Self {
        return BufferDescription {
            usage: BufferUsage::STORAGE,
            size: 10,
            memory_type: MemoryType::Auto,
        };
    }
}

//IMAGE DESCRIPTION
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageType {
    Type1D,
    Type2D,
    Type3D,
}

impl ImageType {
    pub(crate) fn to_vk(&self) -> vk::ImageType {
        match self {
            Self::Type1D => vk::ImageType::TYPE_1D,
            Self::Type2D => vk::ImageType::TYPE_2D,
            Self::Type3D => vk::ImageType::TYPE_3D,
        }
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ImageUsage: u32 {
        const TRANSFER_SRC = vk::ImageUsageFlags::TRANSFER_SRC.as_raw();
        const TRANSFER_DST = vk::ImageUsageFlags::TRANSFER_DST.as_raw();
        const SAMPLED = vk::ImageUsageFlags::SAMPLED.as_raw();
        const STORAGE = vk::ImageUsageFlags::STORAGE.as_raw();
        const COLOR_ATTACHMENT = vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw();
        const DEPTH_STENCIL_ATTACHMENT = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT.as_raw();
    }
}

impl ImageUsage {
    #[inline]
    pub const fn to_vk(self) -> vk::ImageUsageFlags {
        vk::ImageUsageFlags::from_raw(self.bits())
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ImageCreateFlags: u32 {
        const NONE = 0;
        const CUBE_COMPATIBLE = vk::ImageCreateFlags::CUBE_COMPATIBLE.as_raw();
        const ARRAY_2D_COMPATIBLE = vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE.as_raw();
        const MUTABLE_FORMAT = vk::ImageCreateFlags::MUTABLE_FORMAT.as_raw();
        const ALIAS = vk::ImageCreateFlags::ALIAS.as_raw();
        const SPARSE_BINDING = vk::ImageCreateFlags::SPARSE_BINDING.as_raw();
        const SPARSE_RESIDENCY = vk::ImageCreateFlags::SPARSE_RESIDENCY.as_raw();
        const SPARSE_ALIASED = vk::ImageCreateFlags::SPARSE_ALIASED.as_raw();
        const BLOCK_TEXEL_VIEW_COMPATIBLE = vk::ImageCreateFlags::BLOCK_TEXEL_VIEW_COMPATIBLE.as_raw();
        const EXTENDED_USAGE = vk::ImageCreateFlags::EXTENDED_USAGE.as_raw();
        const PROTECTED = vk::ImageCreateFlags::PROTECTED.as_raw();
        const DISJOINT = vk::ImageCreateFlags::DISJOINT.as_raw();
        const CORNER_SAMPLED_NV = vk::ImageCreateFlags::CORNER_SAMPLED_NV.as_raw();
    }
}

impl ImageCreateFlags {
    #[inline]
    pub const fn to_vk(self) -> vk::ImageCreateFlags {
        vk::ImageCreateFlags::from_raw(self.bits())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    // --- Unsigned Normalized (UNORM) Formats - Standard Color & Textures ---
    Rgba8Unorm,
    Bgra8Unorm,
    Rgb565Unorm,

    // --- Signed/Unsigned Integers (SINT/UINT) ---
    R32Uint,
    Rgba8Uint,
    Rgba32Sint,

    // --- Float Formats (SFLOAT) - High Precision & Data ---
    Rgba16Float,
    Rg32Float,
    Rgb32Float,
    Rgba32Float,
    R32Float,

    // --- Depth and Stencil Formats ---
    D32Float,
    D24UnormS8Uint,
    D16Unorm,

    // --- Block Compressed (Slightly less common but essential for assets) ---
    BC1RgbaUnorm,
    BC7Unorm,
}

impl Format {
    pub(crate) const fn to_vk_format(&self) -> vk::Format {
        return match self {
            // Unsigned Normalized (UNORM)
            Self::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
            Self::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
            Self::Rgb565Unorm => vk::Format::R5G6B5_UNORM_PACK16,

            // Signed/Unsigned Integers (SINT/UINT)
            Self::R32Uint => vk::Format::R32_UINT,
            Self::Rgba8Uint => vk::Format::R8G8B8A8_UINT,
            Self::Rgba32Sint => vk::Format::R32G32B32A32_SINT,

            // Float Formats (SFLOAT)
            Self::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
            Self::Rg32Float => vk::Format::R32G32_SFLOAT,
            Self::Rgb32Float => vk::Format::R32G32B32_SFLOAT,
            Self::Rgba32Float => vk::Format::R32G32B32A32_SFLOAT,
            Self::R32Float => vk::Format::R32_SFLOAT,

            // Depth and Stencil
            Self::D32Float => vk::Format::D32_SFLOAT,
            Self::D24UnormS8Uint => vk::Format::D24_UNORM_S8_UINT,
            Self::D16Unorm => vk::Format::D16_UNORM,

            // Block Compressed
            Self::BC1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
            Self::BC7Unorm => vk::Format::BC7_UNORM_BLOCK,
        };
    }
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleCount {
    Type1,
    Type2,
    Type4,
    Type8,
    Type16,
    Type32,
    Type64,
}

impl SampleCount {
    pub(crate) const fn to_vk_flags(&self) -> vk::SampleCountFlags {
        return match self {
            Self::Type1 => vk::SampleCountFlags::TYPE_1,
            Self::Type2 => vk::SampleCountFlags::TYPE_2,
            Self::Type4 => vk::SampleCountFlags::TYPE_4,
            Self::Type8 => vk::SampleCountFlags::TYPE_8,
            Self::Type16 => vk::SampleCountFlags::TYPE_16,
            Self::Type32 => vk::SampleCountFlags::TYPE_32,
            Self::Type64 => vk::SampleCountFlags::TYPE_64,
        };
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum ImageLayout {
    Undefined,
    General,
    ColorAttachment,
    DepthStencilAttachment,
    DepthStencilReadOnly,
    ShaderReadOnly,
    TransferSrc,
    TransferDst,
    PresentSrc,
}

impl ImageLayout {
    #[inline]
    pub(crate) const fn to_vk_layout(self) -> vk::ImageLayout {
        match self {
            ImageLayout::Undefined => vk::ImageLayout::UNDEFINED,
            ImageLayout::General => vk::ImageLayout::GENERAL,
            ImageLayout::ColorAttachment => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            ImageLayout::DepthStencilAttachment => vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            ImageLayout::DepthStencilReadOnly => vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            ImageLayout::ShaderReadOnly => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            ImageLayout::TransferSrc => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            ImageLayout::TransferDst => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            ImageLayout::PresentSrc => vk::ImageLayout::PRESENT_SRC_KHR,
        }
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct ImageDescription {
    pub create_flags: ImageCreateFlags,
    pub usage: ImageUsage,
    pub format: Format,
    pub image_type: ImageType,
    pub extent: Extent3D,
    pub memory_type: MemoryType,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: SampleCount,
}

impl Default for ImageDescription {
    fn default() -> Self {
        return Self {
            create_flags: ImageCreateFlags::NONE,
            usage: ImageUsage::SAMPLED,
            format: Format::Rgba16Float,
            image_type: ImageType::Type2D,
            extent: Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
            memory_type: MemoryType::Auto,
            mip_levels: 1,
            array_layers: 1,
            samples: SampleCount::Type1,
        };
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageSubresources {
    pub aspect: ImageAspect,
    pub mip_level: u32,
    // this only matters for Subresource range
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

impl ImageSubresources {
    pub(crate) const fn to_vk_subresource_layers(&self) -> vk::ImageSubresourceLayers {
        return vk::ImageSubresourceLayers {
            aspect_mask: self.aspect.to_vk(),
            mip_level: self.mip_level,
            base_array_layer: self.base_array_layer,
            layer_count: self.layer_count,
        };
    }

    pub(crate) const fn to_vk_subresource_range(&self) -> vk::ImageSubresourceRange {
        return vk::ImageSubresourceRange {
            aspect_mask: self.aspect.to_vk(),
            base_mip_level: self.mip_level,
            level_count: self.level_count,
            base_array_layer: self.base_array_layer,
            layer_count: self.layer_count,
        };
    }
}

impl Default for ImageSubresources {
    fn default() -> Self {
        return ImageSubresources {
            aspect: ImageAspect::COLOR,
            mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
        };
    }
}

// Image View Description
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageViewType {
    Type1D,
    Type2D,
    Type3D,
    Cube,
    Type1DArray,
    Type2DArray,
    CubeArray,
}

impl ImageViewType {
    pub(crate) const fn to_vk_type(&self) -> vk::ImageViewType {
        match self {
            Self::Type1D => vk::ImageViewType::TYPE_1D,
            Self::Type2D => vk::ImageViewType::TYPE_2D,
            Self::Type3D => vk::ImageViewType::TYPE_3D,
            Self::Cube => vk::ImageViewType::CUBE,
            Self::Type1DArray => vk::ImageViewType::TYPE_1D_ARRAY,
            Self::Type2DArray => vk::ImageViewType::TYPE_2D_ARRAY,
            Self::CubeArray => vk::ImageViewType::CUBE_ARRAY,
        }
    }
}

bitflags::bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct ImageAspect: u32 {
        const COLOR = vk::ImageAspectFlags::COLOR.as_raw();
        const DEPTH = vk::ImageAspectFlags::DEPTH.as_raw();
        const STENCIL = vk::ImageAspectFlags::STENCIL.as_raw();
    }
}

impl ImageAspect {
    #[inline]
    pub const fn to_vk(self) -> vk::ImageAspectFlags {
        vk::ImageAspectFlags::from_raw(self.bits())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageViewDescription {
    pub view_type: ImageViewType,
    pub subresources: ImageSubresources,
}

impl Default for ImageViewDescription {
    fn default() -> Self {
        return Self {
            view_type: ImageViewType::Type2D,
            subresources: ImageSubresources::default(),
        };
    }
}

//// SAMPLER DESCRIPTION ////
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Filter {
    Nearest,
    Linear,
}

impl Filter {
    pub(crate) fn to_vk(self) -> vk::Filter {
        match self {
            Filter::Nearest => vk::Filter::NEAREST,
            Filter::Linear => vk::Filter::LINEAR,
        }
    }
}

/// Mipmap filter mode
#[derive(Clone, Copy, Debug)]
pub enum SamplerMipmapMode {
    Nearest,
    Linear,
}

impl SamplerMipmapMode {
    pub(crate) fn to_vk(self) -> vk::SamplerMipmapMode {
        match self {
            SamplerMipmapMode::Nearest => vk::SamplerMipmapMode::NEAREST,
            SamplerMipmapMode::Linear => vk::SamplerMipmapMode::LINEAR,
        }
    }
}

/// Addressing (wrap/clamp modes)
#[derive(Clone, Copy, Debug)]
pub enum SamplerAddressMode {
    Repeat,
    MirroredRepeat,
    ClampToEdge,
    ClampToBorder,
}
impl SamplerAddressMode {
    pub(crate) fn to_vk(self) -> vk::SamplerAddressMode {
        match self {
            SamplerAddressMode::Repeat => vk::SamplerAddressMode::REPEAT,
            SamplerAddressMode::MirroredRepeat => vk::SamplerAddressMode::MIRRORED_REPEAT,
            SamplerAddressMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            SamplerAddressMode::ClampToBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
        }
    }
}

/// Border colors for ClampToBorder
#[derive(Clone, Copy, Debug)]
pub enum BorderColor {
    FloatTransparentBlack,
    IntTransparentBlack,
    FloatOpaqueBlack,
    IntOpaqueBlack,
    FloatOpaqueWhite,
    IntOpaqueWhite,
}
impl BorderColor {
    pub(crate) fn to_vk(self) -> vk::BorderColor {
        match self {
            BorderColor::FloatTransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            BorderColor::IntTransparentBlack => vk::BorderColor::INT_TRANSPARENT_BLACK,
            BorderColor::FloatOpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            BorderColor::IntOpaqueBlack => vk::BorderColor::INT_OPAQUE_BLACK,
            BorderColor::FloatOpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            BorderColor::IntOpaqueWhite => vk::BorderColor::INT_OPAQUE_WHITE,
        }
    }
}

/// Optional compare operation for depth samplers
#[derive(Clone, Copy, Debug)]
pub enum CompareOp {
    Never,
    Less,
    Equal,
    LessOrEqual,
    Greater,
    NotEqual,
    GreaterOrEqual,
    Always,
}
impl CompareOp {
    pub(crate) fn to_vk(self) -> vk::CompareOp {
        match self {
            CompareOp::Never => vk::CompareOp::NEVER,
            CompareOp::Less => vk::CompareOp::LESS,
            CompareOp::Equal => vk::CompareOp::EQUAL,
            CompareOp::LessOrEqual => vk::CompareOp::LESS_OR_EQUAL,
            CompareOp::Greater => vk::CompareOp::GREATER,
            CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
            CompareOp::GreaterOrEqual => vk::CompareOp::GREATER_OR_EQUAL,
            CompareOp::Always => vk::CompareOp::ALWAYS,
        }
    }
}

pub struct SamplerDescription {
    pub mag_filter: Filter,
    pub min_filter: Filter,
    pub mipmap_mode: SamplerMipmapMode,
    pub address_mode_u: SamplerAddressMode,
    pub address_mode_v: SamplerAddressMode,
    pub address_mode_w: SamplerAddressMode,
    pub mip_lod_bias: f32,
    pub max_anisotropy: Option<f32>,
    pub compare_op: Option<CompareOp>,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: BorderColor,
    pub unnormalized_coordinates: bool,
}

impl Default for SamplerDescription {
    fn default() -> Self {
        Self {
            mag_filter: Filter::Linear,
            min_filter: Filter::Linear,
            mipmap_mode: SamplerMipmapMode::Linear,
            address_mode_u: SamplerAddressMode::Repeat,
            address_mode_v: SamplerAddressMode::Repeat,
            address_mode_w: SamplerAddressMode::Repeat,
            mip_lod_bias: 0.0,
            max_anisotropy: None,
            compare_op: None,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: BorderColor::IntOpaqueBlack,
            unnormalized_coordinates: false,
        }
    }
}
