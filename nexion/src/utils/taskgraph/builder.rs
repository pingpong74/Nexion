use super::{resources::*, *};
use crate::{Buffer, BufferDescription, Image, ImageDescription};
use std::collections::HashMap;

pub(crate) struct InnerTask {
    pub(crate) name: &'static str,
    pub(crate) attachments: Vec<Attachment>,
    pub(crate) queue_type: QueueType,
    pub(crate) exec: Box<dyn Fn(&mut TaskGraphInterface) + Send + Sync>,
    pub(crate) batch_index: u32,
}

pub struct TaskGraphBuilder {
    tasks: Vec<InnerTask>,
    resources: TaskGraphResourcePool,
    image_views: ImageViewPool,
}

impl TaskGraphBuilder {
    pub fn new() -> TaskGraphBuilder {
        return TaskGraphBuilder {
            tasks: vec![],
            resources: TaskGraphResourcePool::new(),
            image_views: ImageViewPool::new(),
        };
    }

    pub fn add_task<F: Fn(&mut TaskGraphInterface) + Send + Sync + 'static>(&mut self, task_desc: TaskDescription, callback: F) {
        self.tasks.push(InnerTask {
            name: task_desc.name,
            attachments: task_desc.attachments,
            queue_type: task_desc.queue_type,
            exec: Box::new(callback),
            batch_index: 0,
        });
    }

    pub fn add_external_image(&mut self, image: Image) -> TaskGraphImageId {
        return self.resources.add_external_image(image);
    }

    pub fn add_transient_image(&mut self, info: ImageDescription) -> TaskGraphImageId {
        return self.resources.add_transient_image(info);
    }

    pub fn add_external_buffer(&mut self, buffer: Buffer) -> TaskGraphBufferId {
        return self.resources.add_external_buffer(buffer);
    }

    pub fn add_transient_buffer(&mut self, buffer_desc: BufferDescription) -> TaskGraphBufferId {
        return self.resources.add_transient_buffer(buffer_desc);
    }

    fn print_terminal_graph(&self, plans: &[QueuePlan]) {
        println!("\n\x1b[1mExecution Plan\x1b[0m");

        for plan in plans {
            println!("\x1b[34m● {:?}\x1b[0m", plan.queue);

            for (i, batch) in plan.batches.iter().enumerate() {
                let connector = if i == plan.batches.len() - 1 { "└─" } else { "├─" };
                let wait_info = if batch.wait_on.is_empty() {
                    "".to_string()
                } else {
                    let waits: Vec<String> = batch.wait_on.iter().map(|w| format!("{:?}@{}", w.queue, w.value)).collect();
                    format!(" \x1b[31m(Wait: {})\x1b[0m", waits.join(", "))
                };

                println!("  {} \x1b[1mBatch {}\x1b[0m → Signal: {}{}", connector, i, batch.signal_value, wait_info);

                for &task_idx in &batch.tasks {
                    let is_last_task = Some(task_idx) == batch.tasks.last().copied();
                    let task_connector = if is_last_task { "  └─" } else { "  ├─" };
                    println!("  │{} {}", task_connector, self.tasks[task_idx].name);
                }
            }
            println!();
        }
    }
}

#[derive(Clone)]
pub(crate) struct AccessGroup {
    pub(crate) stage: PipelineStage,
    pub(crate) access: AccessType,
    pub(crate) layout: ImageLayout,
    pub(crate) queue: QueueType,
    pub(crate) members: Vec<GroupMember>,
    pub(crate) batch_index: u32,
}

#[derive(Clone, Copy)]
pub(crate) struct GroupMember {
    pub(crate) task_index: usize,
    pub(crate) attachment_index: usize,
}

pub(crate) struct ResourceTimeline {
    pub(crate) kind: TimelineKind,
    pub(crate) resource_index: usize,
    pub(crate) groups: Vec<AccessGroup>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TimelineKind {
    Image,
    Buffer,
}

pub(crate) struct Timelines {
    timelines: Vec<ResourceTimeline>,
    image_to_timeline: Vec<Option<usize>>,
    buffer_tim_timeline: Vec<Option<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TimelineWait {
    pub(crate) queue: QueueType,
    pub(crate) value: u64,
}

#[derive(Default, Clone)]
struct PlanBatch {
    tasks: Vec<usize>,
    signal_value: u64,
    wait_on: Vec<TimelineWait>,
}

#[derive(Clone)]
struct QueuePlan {
    queue: QueueType,
    batches: Vec<PlanBatch>,
}

impl QueuePlan {
    fn new(queue: QueueType) -> Self {
        Self {
            queue,
            batches: Vec::new(),
        }
    }

    fn ensure_batch(&mut self, index: usize) -> &mut PlanBatch {
        while self.batches.len() <= index {
            self.batches.push(PlanBatch::default());
        }

        self.batches[index].signal_value = (index + 1) as u64;
        &mut self.batches[index]
    }
}

// this organizes all the tasks into per resource timelines
// the timelines are the source of all future truths
impl TaskGraphBuilder {
    fn build_access_timelines(&mut self) -> Timelines {
        let mut timelines: Vec<ResourceTimeline> = Vec::new();
        let mut image_to_timeline: Vec<Option<usize>> = vec![None; self.resources.images.len()];
        let mut buffer_to_timeline: Vec<Option<usize>> = vec![None; self.resources.buffers.len()];

        for (task_i, task) in self.tasks.iter().enumerate() {
            for (attach_i, attach) in task.attachments.iter().enumerate() {
                match attach {
                    Attachment::Image {
                        image,
                        stage,
                        access,
                        layout,
                        ..
                    } => {
                        let ri = image.index as usize;

                        let tl_i = if let Some(i) = image_to_timeline[ri] {
                            i
                        } else {
                            let i = timelines.len();
                            timelines.push(ResourceTimeline {
                                kind: TimelineKind::Image,
                                resource_index: ri,
                                groups: Vec::new(),
                            });
                            image_to_timeline[ri] = Some(i);
                            i
                        };

                        let grp_mem = GroupMember {
                            task_index: task_i,
                            attachment_index: attach_i,
                        };

                        Self::push_to_timeline(&mut timelines[tl_i], *stage, *access, *layout, task.queue_type, grp_mem);
                    }

                    Attachment::Buffer {
                        buffer,
                        stage,
                        access,
                    } => {
                        let ri = buffer.index as usize;

                        let tl_i = if let Some(i) = buffer_to_timeline[ri] {
                            i
                        } else {
                            let i = timelines.len();
                            timelines.push(ResourceTimeline {
                                kind: TimelineKind::Buffer,
                                resource_index: ri,
                                groups: Vec::new(),
                            });
                            buffer_to_timeline[ri] = Some(i);
                            i
                        };

                        let grp_mem = GroupMember {
                            task_index: task_i,
                            attachment_index: attach_i,
                        };

                        Self::push_to_timeline(&mut timelines[tl_i], *stage, *access, ImageLayout::Undefined, task.queue_type, grp_mem);
                    }
                }
            }
        }

        return Timelines {
            timelines: timelines,
            image_to_timeline: image_to_timeline,
            buffer_tim_timeline: buffer_to_timeline,
        };
    }

    fn push_to_timeline(timeline: &mut ResourceTimeline, stage: PipelineStage, access: crate::AccessType, layout: ImageLayout, queue: crate::QueueType, member: GroupMember) {
        // I mean, we should just merge even diffrent types of reads too
        let can_merge = timeline.groups.last().map_or(false, |last| {
            let both_readonly = !last.access.is_write() && !access.is_write();
            let same_layout = last.layout == layout;
            let same_queue = last.queue == queue;
            both_readonly && same_layout && same_queue
        });

        if can_merge {
            timeline.groups.last_mut().unwrap().members.push(member);
        } else {
            timeline.groups.push(AccessGroup {
                stage,
                access,
                layout,
                queue,
                members: vec![member],
                batch_index: 0,
            });
        }
    }
}

// create a schedule for the tasks
// multi queue could use a bit of work lol
impl TaskGraphBuilder {
    fn schedule_tasks(&self, timelines: &mut Timelines) -> Vec<QueuePlan> {
        #[derive(Clone, Copy)]
        struct LatestPlacement {
            queue: QueueType,
            batch: u32,
            signal_value: u64,
        }

        let mut task_deps: Vec<Vec<usize>> = vec![Vec::new(); self.tasks.len()];
        for tl in &timelines.timelines {
            for w in tl.groups.windows(2) {
                let prev_group = &w[0];
                let curr_group = &w[1];
                for curr_member in &curr_group.members {
                    for prev_member in &prev_group.members {
                        task_deps[curr_member.task_index].push(prev_member.task_index);
                    }
                }
            }
        }

        let mut task_placement: Vec<Option<LatestPlacement>> = vec![None; self.tasks.len()];
        let mut plan_map: HashMap<QueueType, QueuePlan> = HashMap::new();

        for (task_i, task) in self.tasks.iter().enumerate() {
            let mut min_batch: u32 = 0;
            let mut cross_queue_waits: HashMap<QueueType, u64> = HashMap::new();

            for &prev_task_i in &task_deps[task_i] {
                let prev = task_placement[prev_task_i].expect("Topological dependency violation");
                if prev.queue == task.queue_type {
                    min_batch = min_batch.max(prev.batch + 1);
                } else {
                    let current_wait = cross_queue_waits.entry(prev.queue).or_insert(0);
                    *current_wait = (*current_wait).max(prev.signal_value);
                    min_batch = min_batch.max(prev.batch);
                }
            }

            let plan = plan_map.entry(task.queue_type).or_insert_with(|| QueuePlan::new(task.queue_type));

            let mut target_batch = min_batch;
            loop {
                let batch_exists = plan.batches.len() > target_batch as usize;
                if !batch_exists {
                    break;
                }

                let batch = &plan.batches[target_batch as usize];
                if batch.tasks.is_empty() {
                    break;
                }

                let mut matches = batch.wait_on.len() == cross_queue_waits.len();
                if matches {
                    for wait in &batch.wait_on {
                        if cross_queue_waits.get(&wait.queue) != Some(&wait.value) {
                            matches = false;
                            break;
                        }
                    }
                }

                if matches {
                    break;
                } else {
                    target_batch += 1;
                }
            }

            let batch = plan.ensure_batch(target_batch as usize);
            batch.tasks.push(task_i);

            for (queue, wait_value) in cross_queue_waits {
                if let Some(existing) = batch.wait_on.iter_mut().find(|w| w.queue == queue) {
                    existing.value = existing.value.max(wait_value);
                } else {
                    batch.wait_on.push(TimelineWait {
                        queue,
                        value: wait_value,
                    });
                }
            }

            task_placement[task_i] = Some(LatestPlacement {
                queue: task.queue_type,
                batch: target_batch,
                signal_value: (target_batch + 1) as u64,
            });
        }

        for tl in &mut timelines.timelines {
            for group in &mut tl.groups {
                let mut max_batch = 0;
                for member in &group.members {
                    if let Some(placement) = task_placement[member.task_index] {
                        max_batch = max_batch.max(placement.batch);
                    }
                }
                group.batch_index = max_batch;
            }
        }

        // probably a cello tape ahh patch up
        let mut final_plans: Vec<QueuePlan> = plan_map.into_values().collect();
        for plan in &mut final_plans {
            plan.batches.retain(|batch| !batch.tasks.is_empty());
        }

        final_plans
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test() {
        let mut builder = TaskGraphBuilder::new();

        let shadow_map = builder.add_transient_image(ImageDescription::default());
        let gbuffer_depth = builder.add_transient_image(ImageDescription::default());
        let gbuffer_color = builder.add_transient_image(ImageDescription::default());

        builder.add_task(
            TaskDescription {
                name: "Shadow",
                queue_type: QueueType::Graphics,
                attachments: vec![Attachment::Image {
                    image: shadow_map,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_WRITE,
                    layout: ImageLayout::DepthStencilAttachment,
                }],
            },
            |_| {},
        );

        builder.add_task(
            TaskDescription {
                name: "Depth ",
                queue_type: QueueType::Compute,
                attachments: vec![Attachment::Image {
                    image: gbuffer_depth,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_WRITE,
                    layout: ImageLayout::DepthStencilAttachment,
                }],
            },
            |_| {},
        );

        builder.add_task(
            TaskDescription {
                name: "Main",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    Attachment::Image {
                        image: gbuffer_color,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::DepthStencilAttachment,
                    },
                    Attachment::Image {
                        image: gbuffer_depth,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::DepthStencilAttachment,
                    },
                    Attachment::Image {
                        image: shadow_map,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::DepthStencilAttachment,
                    },
                ],
            },
            |_| {},
        );

        // --- 4. Process and Visualize ---
        let mut timelines = builder.build_access_timelines();
        let plans = builder.schedule_tasks(&mut timelines);
        builder.print_terminal_graph(&plans);
    }

    #[test]
    fn test_hack() {
        let mut builder = TaskGraphBuilder::new();

        // --- 1. Resource Setup ---
        let raw_mesh_data = builder.add_transient_buffer(BufferDescription::default());
        let skinned_mesh = builder.add_transient_buffer(BufferDescription::default()); // Result of Compute Animation
        let shadow_map = builder.add_transient_image(ImageDescription::default());
        let voxel_grid = builder.add_transient_image(ImageDescription::default());
        let depth_pyramid = builder.add_transient_image(ImageDescription::default()); // For Hi-Z culling
        let gbuffer_depth = builder.add_transient_image(ImageDescription::default());
        let gbuffer_color = builder.add_transient_image(ImageDescription::default());
        let light_list = builder.add_transient_buffer(BufferDescription::default());
        let hdr_output = builder.add_transient_image(ImageDescription::default());
        let bloom_mips = builder.add_transient_image(ImageDescription::default());
        let ldr_final = builder.add_transient_image(ImageDescription::default());

        // --- 2. ASYNC COMPUTE: Skinning & Animation ---
        // This should start B0 on COMPUTE immediately.
        builder.add_task(
            TaskDescription {
                name: "MeshSkinning",
                queue_type: QueueType::Compute,
                attachments: vec![
                    Attachment::Buffer {
                        buffer: raw_mesh_data,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_READ,
                    },
                    Attachment::Buffer {
                        buffer: skinned_mesh,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_WRITE,
                    },
                ],
            },
            |_| {},
        );

        // --- 3. GRAPHICS: Depth Pre-pass ---
        // Tests: Graphics starting while Compute is skinning.
        builder.add_task(
            TaskDescription {
                name: "DepthPrePass",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    Attachment::Buffer {
                        buffer: skinned_mesh,
                        stage: PipelineStage::VERTEX_SHADER,
                        access: AccessType::SHADER_READ,
                    },
                    Attachment::Image {
                        image: gbuffer_depth,
                        stage: PipelineStage::EARLY_FRAGMENT_TESTS,
                        access: AccessType::DEPTH_STENCIL_WRITE,
                        layout: ImageLayout::DepthStencilAttachment,
                        image_view_desc: Default::default(),
                    },
                ],
            },
            |_| {},
        );

        // --- 4. COMPUTE: Hi-Z Construction & Voxel Update ---
        // Tests: Compute B1 waiting for Graphics B0 (Depth)
        builder.add_task(
            TaskDescription {
                name: "HiZ_Build",
                queue_type: QueueType::Compute,
                attachments: vec![
                    Attachment::Image {
                        image: gbuffer_depth,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                        image_view_desc: Default::default(),
                    },
                    Attachment::Image {
                        image: depth_pyramid,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::General,
                        image_view_desc: Default::default(),
                    },
                ],
            },
            |_| {},
        );

        builder.add_task(
            TaskDescription {
                name: "VoxelGI_Update",
                queue_type: QueueType::Compute,
                attachments: vec![
                    Attachment::Buffer {
                        buffer: skinned_mesh,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_READ,
                    },
                    Attachment::Image {
                        image: voxel_grid,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::General,
                        image_view_desc: Default::default(),
                    },
                ],
            },
            |_| {},
        );

        // --- 5. GRAPHICS: Shadow & G-Buffer ---
        // Tests: Graphics B1 waiting for Compute B0 (Skinned Mesh)
        builder.add_task(
            TaskDescription {
                name: "ShadowPass",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    Attachment::Buffer {
                        buffer: skinned_mesh,
                        stage: PipelineStage::VERTEX_SHADER,
                        access: AccessType::SHADER_READ,
                    },
                    Attachment::Image {
                        image: shadow_map,
                        stage: PipelineStage::COLOR_ATTACHMENT_OUTPUT,
                        access: AccessType::COLOR_ATTACHMENT_WRITE,
                        layout: ImageLayout::ColorAttachment,
                        image_view_desc: Default::default(),
                    },
                ],
            },
            |_| {},
        );

        builder.add_task(
            TaskDescription {
                name: "MainGBuffer",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    Attachment::Image {
                        image: voxel_grid,
                        stage: PipelineStage::FRAGMENT_SHADER,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                        image_view_desc: Default::default(),
                    },
                    Attachment::Image {
                        image: gbuffer_color,
                        stage: PipelineStage::COLOR_ATTACHMENT_OUTPUT,
                        access: AccessType::COLOR_ATTACHMENT_WRITE,
                        layout: ImageLayout::ColorAttachment,
                        image_view_desc: Default::default(),
                    },
                ],
            },
            |_| {},
        );

        // --- 6. COMPUTE: Light Culling & Deferred Lighting ---
        // Tests: Compute B2 waiting for Graphics B1 (GBuffer/Shadows)
        builder.add_task(
            TaskDescription {
                name: "LightCulling",
                queue_type: QueueType::Compute,
                attachments: vec![
                    Attachment::Image {
                        image: depth_pyramid,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                        image_view_desc: Default::default(),
                    },
                    Attachment::Buffer {
                        buffer: light_list,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_WRITE,
                    },
                ],
            },
            |_| {},
        );

        builder.add_task(
            TaskDescription {
                name: "DeferredLighting",
                queue_type: QueueType::Compute,
                attachments: vec![
                    Attachment::Image {
                        image: gbuffer_color,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                        image_view_desc: Default::default(),
                    },
                    Attachment::Image {
                        image: shadow_map,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                        image_view_desc: Default::default(),
                    },
                    Attachment::Buffer {
                        buffer: light_list,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_READ,
                    },
                    Attachment::Image {
                        image: hdr_output,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::General,
                        image_view_desc: Default::default(),
                    },
                ],
            },
            |_| {},
        );

        // --- 7. COMPUTE: Bloom Downsample/Upsample ---
        // Tests: Intra-queue dependencies. B2 -> B3 -> B4 on COMPUTE.
        builder.add_task(
            TaskDescription {
                name: "BloomDownsample",
                queue_type: QueueType::Compute,
                attachments: vec![
                    Attachment::Image {
                        image: hdr_output,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                        image_view_desc: Default::default(),
                    },
                    Attachment::Image {
                        image: bloom_mips,
                        stage: PipelineStage::COMPUTE_SHADER,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::General,
                        image_view_desc: Default::default(),
                    },
                ],
            },
            |_| {},
        );

        // --- 8. GRAPHICS: Post-Process & UI ---
        builder.add_task(
            TaskDescription {
                name: "PostProcess",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    Attachment::Image {
                        image: hdr_output,
                        stage: PipelineStage::FRAGMENT_SHADER,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                        image_view_desc: Default::default(),
                    },
                    Attachment::Image {
                        image: bloom_mips,
                        stage: PipelineStage::FRAGMENT_SHADER,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                        image_view_desc: Default::default(),
                    },
                    Attachment::Image {
                        image: ldr_final,
                        stage: PipelineStage::COLOR_ATTACHMENT_OUTPUT,
                        access: AccessType::COLOR_ATTACHMENT_WRITE,
                        layout: ImageLayout::ColorAttachment,
                        image_view_desc: Default::default(),
                    },
                ],
            },
            |_| {},
        );

        // --- 4. Process and Visualize ---
        let mut timelines = builder.build_access_timelines();
        let plans = builder.schedule_tasks(&mut timelines);
        builder.print_terminal_graph(&plans);
    }

    #[test]
    fn test_hack_2() {
        let mut builder = TaskGraphBuilder::new();

        let depth_buffer = builder.add_transient_image(ImageDescription::default());
        let shadow_map = builder.add_transient_image(ImageDescription::default());
        let skinning_data = builder.add_transient_image(ImageDescription::default());
        let light_culling_data = builder.add_transient_image(ImageDescription::default());
        let gbuffer = builder.add_transient_image(ImageDescription::default());
        let final_image = builder.add_transient_image(ImageDescription::default());

        // [Graphics] Writes Depth
        builder.add_task(
            TaskDescription {
                name: "DepthPrePass",
                queue_type: QueueType::Graphics,
                attachments: vec![Attachment::Image {
                    image: depth_buffer,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_WRITE,
                    layout: ImageLayout::DepthStencilAttachment,
                }],
            },
            |_| {},
        );

        // [Compute] Independent Compute task. Writes Skinning Data.
        builder.add_task(
            TaskDescription {
                name: "MeshSkinning",
                queue_type: QueueType::Compute,
                attachments: vec![Attachment::Image {
                    image: skinning_data,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_WRITE,
                    layout: ImageLayout::General,
                }],
            },
            |_| {},
        );

        // [Graphics] Writes Shadows (Can run in parallel with DepthPrePass on the same queue)
        builder.add_task(
            TaskDescription {
                name: "ShadowPass",
                queue_type: QueueType::Graphics,
                attachments: vec![Attachment::Image {
                    image: shadow_map,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_WRITE,
                    layout: ImageLayout::DepthStencilAttachment,
                }],
            },
            |_| {},
        );

        // [Compute] Reads Depth. Should trigger Wait on Graphics@1.
        builder.add_task(
            TaskDescription {
                name: "HiZ_and_Cull",
                queue_type: QueueType::Compute,
                attachments: vec![
                    Attachment::Image {
                        image: depth_buffer,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::DepthStencilAttachment,
                    },
                    Attachment::Image {
                        image: light_culling_data,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::General,
                    },
                ],
            },
            |_| {},
        );

        // [Compute] Also reads Depth. MUST coalesce into the same batch as HiZ_and_Cull!
        builder.add_task(
            TaskDescription {
                name: "SSAO",
                queue_type: QueueType::Compute,
                attachments: vec![Attachment::Image {
                    image: depth_buffer,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_READ,
                    layout: ImageLayout::DepthStencilAttachment,
                }],
            },
            |_| {},
        );

        // [Graphics] Reads Skinning Data. Should trigger Wait on Compute@1.
        builder.add_task(
            TaskDescription {
                name: "MainGBuffer",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    Attachment::Image {
                        image: skinning_data,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::General,
                    },
                    Attachment::Image {
                        image: gbuffer,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::ColorAttachment,
                    },
                ],
            },
            |_| {},
        );

        // [Graphics] Complex sync. Needs GBuffer (Self queue), Shadows (Self queue), and Light Data (Wait on Compute@2).
        builder.add_task(
            TaskDescription {
                name: "DeferredLighting",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    Attachment::Image {
                        image: gbuffer,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                    },
                    Attachment::Image {
                        image: shadow_map,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::ShaderReadOnly,
                    },
                    Attachment::Image {
                        image: light_culling_data,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::General,
                    },
                    Attachment::Image {
                        image: final_image,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::ColorAttachment,
                    },
                ],
            },
            |_| {},
        );

        // [Compute] Post Process. Forces a massive jump in the Compute timeline (testing empty batch removal).
        builder.add_task(
            TaskDescription {
                name: "PostProcess",
                queue_type: QueueType::Compute,
                attachments: vec![Attachment::Image {
                    image: final_image,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_READ,
                    layout: ImageLayout::ShaderReadOnly,
                }],
            },
            |_| {},
        );

        // --- 3. Process and Visualize ---
        let mut timelines = builder.build_access_timelines();
        let plans = builder.schedule_tasks(&mut timelines);
        builder.print_terminal_graph(&plans);
    }
}
