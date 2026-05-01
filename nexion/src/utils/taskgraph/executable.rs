use smallvec::SmallVec;

use super::{resources::*, *};

use crate::*;

pub struct ExecutableTaskGraph<FD, R> {
    pub(crate) resource_pool: TaskGraphResourcePool,
    pub(crate) image_view_pool: ImageViewPool,
    pub(crate) submits: [Vec<SubmitScope>; 3],
    pub(crate) tasks: Vec<InnerTask<FD, R>>,
    pub(crate) present_info: Option<PresentInfo>,
    pub(crate) resources: R,

    pub(crate) per_frame_data: SmallVec<[PerFrameData; 3]>,
    pub(crate) update_views: bool,
    pub(crate) device: Device,

    pub(crate) curr_frame: usize,
}

#[derive(Debug)]
struct PreSubmitInfo {
    command_buffer: [ExecutableCommandBuffer; 1],
    waits: Vec<SemaphoreInfo>,
    signals: Vec<SemaphoreInfo>,
}

impl<FD, R> ExecutableTaskGraph<FD, R> {
    pub fn get_resources(&mut self) -> &mut R {
        return &mut self.resources;
    }

    pub fn get_image(&self, id: TaskGraphImageId) -> ImageId {
        self.resource_pool.image(&id).images[self.curr_frame]
    }

    pub fn get_buffer(&self, id: TaskGraphBufferId) -> BufferId {
        self.resource_pool.buffer(&id).buffers[self.curr_frame]
    }

    pub fn get_raw_ptr(&self, id: TaskGraphBufferId) -> *mut u8 {
        let buff = self.resource_pool.buffer(&id);

        match buff.lifetime {
            Lifetime::External => panic!("Tried gettting raw ptr of unowned buffer"),
            Lifetime::Transient => {
                let alloc = self.per_frame_data[self.curr_frame].transient_memory_blocks[mem_to_index(buff.transient_desc.memory_type)].as_ref().unwrap();

                return unsafe { (alloc.memory.mapped_ptr().expect("Tried to write to an unmapped buffer").as_ptr() as *mut u8).add(buff.transient_mem.offset as usize) };
            }
            Lifetime::Persistent => {
                return self.device.get_raw_ptr(buff.buffers[self.curr_frame]);
            }
        }
    }

    pub fn set_swapchain_image(&mut self, acquired_image: &AcquiredImage) {
        //assert!(self.curr_frame == acquired_image.curr_frame, "Swapchain not in sync?");
        self.curr_frame = acquired_image.curr_frame;

        if let Some(present_info) = self.present_info.as_mut() {
            let img = self.resource_pool.image_mut(&present_info.swapchain_img);
            img.images[self.curr_frame] = acquired_image.image;
            self.image_view_pool.add_swapchain_img(acquired_image.image, acquired_image.view);

            present_info.present_semaphore = acquired_image.present_semaphore;
            present_info.wait_semaphore = acquired_image.image_semaphore;
            present_info.fence = acquired_image.fence;
        } else {
            panic!("Trying to set swapchain image on a non swapchain taskgraph");
        }
    }

    pub fn set_external_image(&mut self, task_image: TaskGraphImageId, image: ImageId) {
        let img = self.resource_pool.image_mut(&task_image);

        match img.lifetime {
            Lifetime::External => {
                img.images[self.curr_frame] = image;
                self.update_views = true;
            }
            _ => {
                panic!("Tried to set a non external image");
            }
        };
    }

    pub fn set_external_buffer(&mut self, task_buffer: TaskGraphBufferId, buffer: BufferId) {
        let buf = self.resource_pool.buffer_mut(&task_buffer);

        match buf.lifetime {
            Lifetime::External => {
                buf.buffers[self.curr_frame] = buffer;
            }
            _ => {
                panic!("Tried to set a non external buffer");
            }
        };
    }

    pub fn execute(&mut self, frame_data: &FD) {
        if self.update_views {
            self.update_view();
            self.update_views = false;
        }

        let base_offsets = self.per_frame_data[self.curr_frame].last_signaled_values;

        for (q, submits) in self.submits.iter().enumerate() {
            if submits.is_empty() {
                continue;
            }

            let mut pre_submits = Vec::with_capacity(submits.len());

            self.per_frame_data[self.curr_frame].command_recorders[q].reset();

            let mut use_fence = false;

            for submit_scope in submits {
                self.per_frame_data[self.curr_frame].command_recorders[q].begin_recording(CommandBufferUsage::OneTimeSubmit);

                for batch in &submit_scope.batches {
                    // first record all barriers
                    let mut barriers = Vec::with_capacity(batch.img_barriers.len() + batch.memory_barriers.len());

                    for img_barrier in &batch.img_barriers {
                        barriers.push(Barrier::Image(ImageBarrier {
                            image: self.resource_pool.image(&img_barrier.image_id).images[self.curr_frame],
                            old_layout: img_barrier.old_layout,
                            new_layout: img_barrier.new_layout,
                            src_stage: img_barrier.src_stage,
                            dst_stage: img_barrier.dst_stage,
                            src_access: img_barrier.src_access,
                            dst_access: img_barrier.dst_access,
                            subresources: img_barrier.subresources,
                            ..Default::default()
                        }));
                    }

                    for mem_barrier in &batch.memory_barriers {
                        barriers.push(Barrier::Memory(*mem_barrier));
                    }

                    self.per_frame_data[self.curr_frame].command_recorders[q].pipeline_barrier(&barriers);

                    for task in &batch.tasks {
                        let mut interface = TaskGraphInterface {
                            recorder: &mut self.per_frame_data[self.curr_frame].command_recorders[q],
                            device: &self.device,
                            resource_pool: &self.resource_pool,
                            image_view_pool: &self.image_view_pool,
                            curr_frame: self.curr_frame,
                        };

                        (self.tasks[*task].exec)(&mut interface, frame_data, &self.resources);
                    }
                }

                if submit_scope.signal_present {
                    let present_barrier = self.present_info.as_ref().unwrap().pre_signal_present_barrier;

                    self.per_frame_data[self.curr_frame].command_recorders[q].pipeline_barrier(&[Barrier::Image(ImageBarrier {
                        image: self.resource_pool.image(&present_barrier.image_id).images[self.curr_frame],
                        old_layout: present_barrier.old_layout,
                        new_layout: present_barrier.new_layout,
                        src_stage: present_barrier.src_stage,
                        dst_stage: present_barrier.dst_stage,
                        src_access: present_barrier.src_access,
                        dst_access: present_barrier.dst_access,
                        subresources: present_barrier.subresources,
                        ..Default::default()
                    })]);
                }

                let exec_buffer = self.per_frame_data[self.curr_frame].command_recorders[q].end_recording();

                let mut signals = vec![];

                if submit_scope.signals != 0 {
                    signals.push(SemaphoreInfo {
                        semaphore: self.per_frame_data[self.curr_frame].queue_semaphores[q],
                        pipeline_stage: submit_scope.signal_stage,
                        value: Some(submit_scope.signals + base_offsets[q]),
                    });
                }

                if submit_scope.signal_present {
                    use_fence = true;

                    signals.push(SemaphoreInfo {
                        semaphore: self.present_info.as_ref().unwrap().present_semaphore,
                        pipeline_stage: PipelineStage::BOTTOM_OF_PIPE,
                        value: None,
                    });
                }

                let mut waits: Vec<SemaphoreInfo> = submit_scope
                    .waits
                    .iter()
                    .clone()
                    .into_iter()
                    .map(|wait| SemaphoreInfo {
                        semaphore: self.per_frame_data[self.curr_frame].queue_semaphores[wait.queue_type as usize],
                        pipeline_stage: wait.pipeline_stage,
                        value: Some(wait.signal + base_offsets[wait.queue_type as usize]),
                    })
                    .collect();

                if submit_scope.wait_acquire {
                    waits.push(SemaphoreInfo {
                        semaphore: self.present_info.as_ref().unwrap().wait_semaphore,
                        pipeline_stage: PipelineStage::COLOR_ATTACHMENT_OUTPUT,
                        value: None,
                    });
                }

                pre_submits.push(PreSubmitInfo {
                    command_buffer: [exec_buffer],
                    waits: waits,
                    signals: signals,
                });
            }

            if let Some(last_signal) = submits.iter().map(|s| s.signals).filter(|&s| s != 0).last() {
                self.per_frame_data[self.curr_frame].last_signaled_values[q] += last_signal;
            }

            let submit_info: Vec<SubmitInfo> = pre_submits
                .iter()
                .map(|pre_submit| SubmitInfo {
                    command_buffers: &pre_submit.command_buffer,
                    wait_semaphores: &pre_submit.waits,
                    signal_semaphores: &pre_submit.signals,
                })
                .collect();

            self.device.submit(&QueueSubmitInfo {
                fence: if use_fence { Some(self.present_info.as_ref().unwrap().fence) } else { None },
                submits: &submit_info,
            });
        }

        //self.curr_frame = (self.curr_frame + 1) % self.frames_in_flight;
    }

    fn update_view(&mut self) {
        panic!()
    }
}

impl<FD, R> Drop for ExecutableTaskGraph<FD, R> {
    fn drop(&mut self) {
        unsafe {
            for (_, view) in self.image_view_pool.views.iter() {
                self.device.destroy_image_view(*view);
            }

            for buffer in &self.resource_pool.buffers {
                match buffer.lifetime {
                    Lifetime::Transient => buffer.buffers.iter().for_each(|b| self.device.inner_device.destroy_buffer_no_alloc(*b)),
                    Lifetime::Persistent => buffer.buffers.iter().for_each(|b| self.device.destroy_buffer(*b)),
                    _ => continue,
                };
            }

            for image in &self.resource_pool.images {
                match image.lifetime {
                    Lifetime::Transient => image.images.iter().for_each(|i| self.device.inner_device.destroy_image_no_alloc(*i)),
                    Lifetime::Persistent => image.images.iter().for_each(|i| self.device.destroy_image(*i)),
                    _ => continue,
                };
            }

            for frame_data in &mut self.per_frame_data {
                self.device.inner_device.allocator.get().as_mut().unwrap().free(frame_data.transient_memory_blocks[0].take().unwrap().memory).expect("Failed to deallocate transeint memory");
                self.device.inner_device.allocator.get().as_mut().unwrap().free(frame_data.transient_memory_blocks[1].take().unwrap().memory).expect("Failed to deallocate transeint memory");
                self.device.inner_device.allocator.get().as_mut().unwrap().free(frame_data.transient_memory_blocks[2].take().unwrap().memory).expect("Failed to deallocate transeint memory");

                for sem in frame_data.queue_semaphores {
                    self.device.destroy_semaphore(sem);
                }
            }
        }
    }
}

fn mem_to_index(loc: MemoryType) -> usize {
    match loc {
        MemoryType::DeviceLocal => 0,
        MemoryType::PreferHost => 1,
        MemoryType::HostVisible => 2,
        MemoryType::Auto => panic!(),
    }
}
