use super::{resources::*, *};

use crate::*;

pub struct ExecutableTaskGraph<FD, R> {
    pub(crate) resource_pool: TaskGraphResourcePool,
    pub(crate) image_view_pool: ImageViewPool,
    pub(crate) transient_memory_blocks: [Option<TransientMemoryBlock>; 2],
    pub(crate) submits: [Vec<SubmitScope>; 3],
    pub(crate) tasks: Vec<InnerTask<FD, R>>,
    pub(crate) present_info: Option<PresentInfo>,
    pub(crate) resources: R,

    pub(crate) queue_semaphores: [Semaphore; 3],
    pub(crate) semaphore_values: [u64; 3],
    pub(crate) command_recorders: [CommandRecorder; 3],

    pub(crate) update_views: bool,
    pub(crate) device: Device,
}

#[derive(Debug)]
struct PreSubmitInfo {
    command_buffer: [ExecutableCommandBuffer; 1],
    waits: Vec<SemaphoreInfo>,
    signals: Vec<SemaphoreInfo>,
}

impl<FD, R> ExecutableTaskGraph<FD, R> {
    pub fn resize(&mut self, swapchain: &Swapchain) {
        if let Some(present_info) = self.present_info.as_mut() {
            present_info.swapchain = swapchain.clone();
        }
    }

    pub fn set_swapchain_image(&mut self, acquired_image: &AcquiredImage) {
        if let Some(present_info) = self.present_info.as_mut() {
            let img = self.resource_pool.image_mut(&present_info.swapchain_img);
            img.image = acquired_image.image;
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
        if img.is_external() {
            img.image = image;
            self.update_views = true;
        } else {
            panic!("Tried to set a transient image");
        }
    }

    pub fn set_external_buffer(&mut self, task_buffer: TaskGraphBufferId, buffer: BufferId) {
        let buf = self.resource_pool.buffer_mut(&task_buffer);

        if buf.is_external() {
            buf.buffer = buffer
        } else {
            panic!("Tried to set a transient buffer");
        }
    }

    pub fn execute(&mut self, frame_data: &FD) {
        if self.update_views {
            self.update_view();
            self.update_views = false;
        }

        let base_offsets = self.semaphore_values;

        for (q, submits) in self.submits.iter().enumerate() {
            if submits.is_empty() {
                continue;
            }

            let mut pre_submits = Vec::with_capacity(submits.len());

            self.command_recorders[q].reset();

            let mut use_fence = false;

            for submit_scope in submits {
                self.command_recorders[q].begin_recording(CommandBufferUsage::OneTimeSubmit);

                for batch in &submit_scope.batches {
                    // first record all barriers
                    let mut barriers = Vec::with_capacity(batch.img_barriers.len() + batch.memory_barriers.len());

                    for img_barrier in &batch.img_barriers {
                        barriers.push(Barrier::Image(ImageBarrier {
                            image: self.resource_pool.image(&img_barrier.image_id).image,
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

                    self.command_recorders[q].pipeline_barrier(&barriers);

                    for task in &batch.tasks {
                        let mut interface = TaskGraphInterface {
                            recorder: &mut self.command_recorders[q],
                            resource_pool: &self.resource_pool,
                            image_view_pool: &self.image_view_pool,
                        };

                        (self.tasks[*task].exec)(&mut interface, frame_data, &self.resources);
                    }
                }

                if submit_scope.signal_present {
                    let present_barrier = self.present_info.as_ref().unwrap().pre_signal_present_barrier;

                    self.command_recorders[q].pipeline_barrier(&[Barrier::Image(ImageBarrier {
                        image: self.resource_pool.image(&present_barrier.image_id).image,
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

                let exec_buffer = self.command_recorders[q].end_recording();

                let mut signals = vec![];

                if submit_scope.signals != 0 {
                    signals.push(SemaphoreInfo {
                        semaphore: self.queue_semaphores[q],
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
                        semaphore: self.queue_semaphores[wait.queue_type as usize],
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
                self.semaphore_values[q] += last_signal;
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

        if let Some(present_info) = &self.present_info {
            present_info.swapchain.present();
        }
    }

    fn update_view(&mut self) {}
}

impl<FD, R> Drop for ExecutableTaskGraph<FD, R> {
    fn drop(&mut self) {
        unsafe {
            self.device.inner_device.allocator.get().as_mut().unwrap().free(self.transient_memory_blocks[0].take().unwrap().memory).expect("Failed to deallocate transeint memory");
            self.device.inner_device.allocator.get().as_mut().unwrap().free(self.transient_memory_blocks[1].take().unwrap().memory).expect("Failed to deallocate transeint memory");

            for sem in self.queue_semaphores {
                self.device.destroy_semaphore(sem);
            }
        }
    }
}
