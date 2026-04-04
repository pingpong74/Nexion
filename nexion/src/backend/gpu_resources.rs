use std::{cell::UnsafeCell, u64};

use ash::vk;
use gpu_allocator::{vulkan::*, *};

use crate::Buffer;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct AllocationId {
    index: u32,
    generation: u32,
}

impl AllocationId {
    pub(crate) const fn null() -> Self {
        Self { index: u32::MAX, generation: u32::MAX }
    }
    pub(crate) fn is_null(self) -> bool {
        self.index == u32::MAX
    }
}

struct AllocationSlot {
    allocation: Option<Allocation>,
    generation: u32,
}

pub(crate) struct AllocationPool {
    pub(crate) allocator: Allocator,
    slots: Vec<AllocationSlot>,
    free_indices: Vec<u32>,
}

impl AllocationPool {
    pub(crate) fn new(device: &ash::Device, instance: &ash::Instance, physical_device: &vk::PhysicalDevice) -> Self {
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device: *physical_device,
            debug_settings: AllocatorDebugSettings::default(),
            buffer_device_address: true,
            allocation_sizes: AllocationSizes::default(),
        })
        .expect("Failed to create allocator");

        return AllocationPool {
            allocator,
            slots: Vec::new(),
            free_indices: Vec::new(),
        };
    }

    pub(crate) fn allocate(&mut self, alloc_info: AllocationCreateDesc) -> AllocationId {
        let allocation = self.allocator.allocate(&alloc_info).expect("Failed to allocate memory");

        if let Some(index) = self.free_indices.pop() {
            let slot = &mut self.slots[index as usize];
            slot.allocation = Some(allocation);
            AllocationId { index, generation: slot.generation }
        } else {
            let index = self.slots.len() as u32;
            self.slots.push(AllocationSlot { allocation: Some(allocation), generation: 0 });
            AllocationId { index, generation: 0 }
        }
    }

    pub(crate) fn deallocate(&mut self, id: AllocationId) {
        assert!(!id.is_null(), "Attempted to deallocate a null AllocationId");

        let slot = &mut self.slots[id.index as usize];

        assert_eq!(slot.generation, id.generation, "AllocationId is stale — slot has been reallocated since this id was issued");

        let allocation = slot.allocation.take().expect("Double-free: slot is already empty");

        // Bump generation so any surviving copies of `id` become invalid
        slot.generation = slot.generation.wrapping_add(1);

        self.allocator.free(allocation).expect("Failed to free allocation");
        self.free_indices.push(id.index);
    }

    pub(crate) fn get(&self, id: AllocationId) -> Option<&Allocation> {
        if id.is_null() {
            return None;
        }

        let slot = self.slots.get(id.index as usize)?;

        if slot.generation != id.generation {
            return None;
        }
        slot.allocation.as_ref()
    }
}

/// Provides 4 resource types
/// Device Address Buffer        -> binding 0
/// Sampled Image                -> binding 1
/// Storage image                -> binding 2
/// Sampler                      -> binding 3
pub(crate) struct GpuBindlessDescriptorPool {
    pub(crate) pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    pub(crate) layout: vk::DescriptorSetLayout,
    pub(crate) device_address_buffer: Buffer,

    // pending writes
    pub(crate) pending_buffers: UnsafeCell<Vec<u64>>,
}

impl GpuBindlessDescriptorPool {
    pub(crate) fn new(device: &ash::Device, max_storage_images: u32, max_sampled_images: u32, max_samplers: u32) -> GpuBindlessDescriptorPool {
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: max_storage_images,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: max_sampled_images,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: max_samplers,
            },
        ];

        let pool_create_info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND | vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(1)
            .pool_sizes(&pool_sizes);

        let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_create_info, None).expect("Failed to create bindless descriptor pool") };

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(max_sampled_images)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(max_storage_images)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(max_samplers)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];

        let binding_flags = [
            vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND,
            vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT,
        ];

        let mut binding_flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);

        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .push_next(&mut binding_flags_info)
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings);

        let bindless_set_layout = unsafe { device.create_descriptor_set_layout(&layout_info, None).expect("Failed to create bindless descriptor set layout") };

        let variable_counts = [max_samplers];
        let mut variable_count_info = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default().descriptor_counts(&variable_counts);

        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(std::slice::from_ref(&bindless_set_layout))
            .push_next(&mut variable_count_info);

        let bindless_set = unsafe { device.allocate_descriptor_sets(&alloc_info).expect("Failed to create bindless descriptor") }[0];

        return GpuBindlessDescriptorPool {
            pool: descriptor_pool,
            set: bindless_set,
            layout: bindless_set_layout,
            device_address_buffer: Buffer::null(),
            pending_buffers: UnsafeCell::new(vec![0; 100]),
        };
    }

    pub(crate) fn set_device_buffer(&mut self, device: &ash::Device, buffer: Buffer) {
        let buffer_info = [vk::DescriptorBufferInfo {
            buffer: buffer.handle,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }];

        let write_info = [vk::WriteDescriptorSet::default()
            .buffer_info(&buffer_info)
            .dst_set(self.set)
            .dst_binding(0)
            .dst_array_element(0)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)];

        unsafe {
            device.update_descriptor_sets(&write_info, &[]);
        }

        self.device_address_buffer = buffer;
    }

    pub(crate) fn write_buffer(&self, device_address: u64, index: u32) {
        assert!(index < 100);

        unsafe {
            (&mut (*self.pending_buffers.get()))[index as usize] = device_address;
        };
    }

    pub(crate) fn write_sampled_image(&self, device: &ash::Device, image_view: vk::ImageView, index: u32) {
        let sampler_info = [vk::DescriptorImageInfo {
            image_view: image_view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            sampler: vk::Sampler::null(),
        }];

        let write_info = [vk::WriteDescriptorSet::default()
            .image_info(&sampler_info)
            .dst_set(self.set)
            .dst_binding(1)
            .dst_array_element(index)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)];

        unsafe {
            device.update_descriptor_sets(&write_info, &[]);
        }
    }

    pub(crate) fn write_storage_image(&self, device: &ash::Device, image_view: vk::ImageView, index: u32) {
        let sampler_info = [vk::DescriptorImageInfo {
            image_view: image_view,
            image_layout: vk::ImageLayout::GENERAL,
            sampler: vk::Sampler::null(),
        }];

        let write_info = [vk::WriteDescriptorSet::default()
            .image_info(&sampler_info)
            .dst_set(self.set)
            .dst_binding(2)
            .dst_array_element(index)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)];

        let copy_sets = [];

        unsafe {
            device.update_descriptor_sets(&write_info, &copy_sets);
        }
    }

    pub(crate) fn write_sampler(&self, device: &ash::Device, sampler: vk::Sampler, index: u32) {
        let sampler_info = [vk::DescriptorImageInfo {
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
            sampler: sampler,
        }];

        let write_info = [vk::WriteDescriptorSet::default()
            .image_info(&sampler_info)
            .dst_set(self.set)
            .dst_binding(3)
            .dst_array_element(index)
            .descriptor_count(1)
            .descriptor_type(vk::DescriptorType::SAMPLER)];

        let copy_sets = [];

        unsafe {
            device.update_descriptor_sets(&write_info, &copy_sets);
        }
    }

    pub(crate) fn get_addresses(&self) -> &[u8] {
        unsafe {
            let ptr = *(&(*self.pending_buffers.get()).as_ptr()) as *const u8;
            let len = &(*self.pending_buffers.get()).len() * 64;
            return std::slice::from_raw_parts(ptr, len);
        }
    }

    pub(crate) fn cleanup(&mut self, device: &ash::Device) -> Buffer {
        unsafe {
            device.destroy_descriptor_set_layout(self.layout, None);
            device.destroy_descriptor_pool(self.pool, None);

            return self.device_address_buffer;
        }
    }
}
