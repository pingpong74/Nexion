use super::{executable::TaskGraphInterface, *};
use crate::utils::taskgraph::{TaskDescription, resources::TaskGraphResourcePool};
use std::collections::VecDeque;

pub(crate) struct InnerTask<FD, R> {
    pub(crate) name: &'static str,
    pub(crate) queue_type: QueueType,
    pub(crate) attachments: Vec<Attachment>,
    pub(crate) exec: fn(&mut TaskGraphInterface, &FD, &R),
    pub(crate) global_batch_index: usize,
}

pub struct TaskGraphBuilder<FD, R> {
    tasks: Vec<InnerTask<FD, R>>,
    resources: TaskGraphResourcePool,
    present_info: Option<PresentInfo>,
}

#[derive(Clone)]
struct AccessGroup {
    stage: PipelineStage,
    access: AccessType,
    layout: ImageLayout,
    queue: QueueType,
    members: Vec<GroupMember>,
    batch_index: u32,
}

#[derive(Clone, Copy)]
struct GroupMember {
    pub(crate) task_index: usize,
    pub(crate) attachment_index: usize,
}

struct ResourceTimeline {
    pub(crate) kind: TimelineKind,
    pub(crate) resource_index: usize,
    pub(crate) groups: Vec<AccessGroup>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TimelineKind {
    Image,
    Buffer,
}

struct Timelines {
    timelines: Vec<ResourceTimeline>,
    image_to_timeline: Vec<Option<usize>>,
    buffer_tim_timeline: Vec<Option<usize>>,
}

#[derive(Debug)]
pub(crate) struct TimelineWait {
    pub(crate) signal: u64,
    pub(crate) queue_type: QueueType,
}

#[derive(Debug)]
struct Batch {
    signal: Option<u64>,
    waits: Vec<TimelineWait>,
    tasks: Vec<usize>,
    global_index: usize,

    wait_acquire: bool,
    signal_present: bool,
}

impl Batch {
    fn new(global_index: usize) -> Batch {
        return Batch {
            signal: None,
            waits: vec![],
            tasks: vec![],
            global_index: global_index,
            wait_acquire: false,
            signal_present: false,
        };
    }
}

impl<FD, R> TaskGraphBuilder<FD, R> {
    pub fn new() -> TaskGraphBuilder<FD, R> {
        return TaskGraphBuilder {
            tasks: vec![],
            resources: TaskGraphResourcePool::new(),
            present_info: None,
        };
    }

    pub fn add_task(&mut self, task_desc: TaskDescription, exec: fn(&mut TaskGraphInterface, &FD, &R)) {
        self.tasks.push(InnerTask {
            name: task_desc.name,
            queue_type: task_desc.queue_type,
            attachments: task_desc.attachments,
            exec,
            global_batch_index: 0,
        });
    }

    pub fn present(&mut self, img: TaskGraphImageId) {
        self.present_info = Some(PresentInfo {
            //swapchain: swapchain,
            swapchain_img: img,
        });
    }

    pub fn add_external_image(&mut self, image: ImageId) -> TaskGraphImageId {
        return self.resources.add_external_image(image);
    }

    pub fn add_transient_image(&mut self, info: ImageDescription) -> TaskGraphImageId {
        return self.resources.add_transient_image(info);
    }

    pub fn add_external_buffer(&mut self, buffer: BufferId) -> TaskGraphBufferId {
        return self.resources.add_external_buffer(buffer);
    }

    pub fn add_transient_buffer(&mut self, buffer_desc: BufferDescription) -> TaskGraphBufferId {
        return self.resources.add_transient_buffer(buffer_desc);
    }

    pub fn compile(&mut self) {
        let mut timelines = self.build_access_timelines();

        let mut adj_list: Vec<Vec<usize>> = vec![Vec::new(); self.tasks.len()];
        for tl in &timelines.timelines {
            for w in tl.groups.windows(2) {
                for curr_member in &w[1].members {
                    for prev_member in &w[0].members {
                        adj_list[curr_member.task_index].push(prev_member.task_index);
                    }
                }
            }
        }

        let global_task_ordering = self.topological_sort(&adj_list);
        self.print_batches(&global_task_ordering);

        // assign the global task ordering to access group batch
        let mut task_to_batch = vec![0usize; self.tasks.len()];
        for (batch_i, batch) in global_task_ordering.iter().enumerate() {
            for &task in batch {
                task_to_batch[task] = batch_i;
            }
        }

        for tl in &mut timelines.timelines {
            for group in &mut tl.groups {
                group.batch_index = group.members.iter().map(|m| task_to_batch[m.task_index] as u32).max().unwrap_or(0);
            }
        }

        let mut per_queue_batches = self.get_per_queue_batches(&global_task_ordering, &adj_list);

        if self.present_info.is_some() {
            self.assign_present_flags(&timelines, &mut per_queue_batches);
        }

        self.print_per_batches(&per_queue_batches);

        let submit_scopes = Self::build_submit_scopes(per_queue_batches);
        self.print_submit_scopes(&submit_scopes);
    }

    fn print_batches(&self, batches: &Vec<Vec<usize>>) {
        println!();
        for batch in batches {
            print!("[");

            for i in 0..batch.len() {
                print!("{}", self.tasks[batch[i]].name);
                if i + 1 < batch.len() {
                    print!(", ")
                }
            }

            println!("]");
        }
    }

    fn print_per_batches(&self, per_queue_batches: &[Vec<Batch>; 3]) {
        for q in 0..3 {
            if per_queue_batches[q].is_empty() {
                continue;
            }

            println!("{:?}", queue_from_index(q));

            for batch in &per_queue_batches[q] {
                println!("{:?}", batch);
            }

            println!();
        }
    }

    fn print_submit_scopes(&self, submit_scopes: &[Vec<SubmitScope>; 3]) {
        for q in 0..3 {
            if submit_scopes[q].is_empty() {
                continue;
            }

            println!("{:?}", queue_from_index(q));

            for scope in &submit_scopes[q] {
                println!("{:?}", scope);
            }

            println!();
        }
    }

    // looks at lifetimes and gruops tasks wtogther per resources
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

    // kahns algorithm for a topological sort
    fn topological_sort(&mut self, adj_list: &Vec<Vec<usize>>) -> Vec<Vec<usize>> {
        let mut in_degree = vec![0; adj_list.len()];
        let mut forward_adj = vec![Vec::new(); adj_list.len()];

        // calculate the indegree
        for (u, predecessors) in adj_list.iter().enumerate() {
            for &v in predecessors {
                forward_adj[v].push(u);
                in_degree[u] += 1;
            }
        }

        let mut queue = VecDeque::new();
        for i in 0..adj_list.len() {
            if in_degree[i] == 0 {
                queue.push_back(i);
            }
        }

        let mut batches: Vec<Vec<usize>> = Vec::new();

        while !queue.is_empty() {
            let mut current_batch = Vec::new();
            let batch_i = batches.len();

            for _ in 0..queue.len() {
                let u = queue.pop_front().unwrap();
                current_batch.push(u);

                self.tasks[u].global_batch_index = batch_i;

                for &v in &forward_adj[u] {
                    in_degree[v] -= 1;
                    if in_degree[v] == 0 {
                        queue.push_back(v);
                    }
                }
            }
            batches.push(current_batch);
        }

        return batches;
    }

    fn get_per_queue_batches(&self, global_batches: &Vec<Vec<usize>>, adj_list: &Vec<Vec<usize>>) -> [Vec<Batch>; 3] {
        let mut per_queue_batches: [Vec<Batch>; 3] = [vec![], vec![], vec![]];

        for (i, batch) in global_batches.iter().enumerate() {
            per_queue_batches.iter_mut().for_each(|l| l.push(Batch::new(i)));

            for task in batch {
                per_queue_batches[self.tasks[*task].queue_type as usize][i].tasks.push(*task);
            }
        }

        per_queue_batches.iter_mut().for_each(|batches| batches.retain(|batch| batch.tasks.len() != 0));

        fn batches_have_dependency(src_batch: &Batch, dst_batch: &Batch, adj_list: &Vec<Vec<usize>>) -> bool {
            for &dst_task in &dst_batch.tasks {
                for &src_task in &src_batch.tasks {
                    if adj_list[dst_task].contains(&src_task) {
                        return true;
                    }
                }
            }
            return false;
        }

        // check for signals and waits from other queues
        for src_queue in 0..3 {
            let mut queue_signal = 0;

            for src_batch_index in 0..per_queue_batches[src_queue].len() {
                for other_queue in 0..3 {
                    if other_queue == src_queue {
                        continue;
                    }

                    let mut is_waited_on = false;

                    for other_batch_index in 0..per_queue_batches[other_queue].len() {
                        let src_batch = &per_queue_batches[src_queue][src_batch_index];
                        let dst_batch = &per_queue_batches[other_queue][other_batch_index];

                        if dst_batch.global_index == src_batch.global_index + 1 && batches_have_dependency(src_batch, dst_batch, &adj_list) {
                            is_waited_on = true;

                            per_queue_batches[other_queue][other_batch_index].waits.push(TimelineWait {
                                signal: queue_signal + 1,
                                queue_type: queue_from_index(src_queue),
                            });
                        }
                    }

                    if is_waited_on {
                        queue_signal += 1;
                        per_queue_batches[src_queue][src_batch_index].signal = Some(queue_signal);
                    }
                }
            }
        }

        return per_queue_batches;
    }

    // future note:
    // probably split the tasks using present and acqiure semaphores as well.
    fn assign_present_flags(&self, timelines: &Timelines, per_queue_batches: &mut [Vec<Batch>; 3]) {
        let Some(present_info) = &self.present_info else { return };

        let tl_i = timelines.image_to_timeline[present_info.swapchain_img.index as usize].expect("swapchain image never used in any task");

        let tl = &timelines.timelines[tl_i];

        let first_group = tl.groups.first().unwrap();
        let last_group = tl.groups.last().unwrap();

        let first_batch_i = first_group.members.iter().map(|m| self.tasks[m.task_index].global_batch_index).min().unwrap();
        let last_batch_i = last_group.members.iter().map(|m| self.tasks[m.task_index].global_batch_index).max().unwrap();

        let first_queue = first_group.queue as usize;
        if let Some(b) = per_queue_batches[first_queue].iter_mut().find(|b| b.global_index == first_batch_i) {
            b.wait_acquire = true;
        }

        let last_queue = last_group.queue as usize;
        if let Some(b) = per_queue_batches[last_queue].iter_mut().find(|b| b.global_index == last_batch_i) {
            b.signal_present = true;
        }
    }

    fn build_submit_scopes(per_queue_batches: [Vec<Batch>; 3]) -> [Vec<SubmitScope>; 3] {
        per_queue_batches.map(|batches| {
            let mut scopes: Vec<SubmitScope> = vec![];

            for batch in batches {
                let needs_new_scope = scopes.is_empty() || !batch.waits.is_empty() || scopes.last().unwrap().signals != 0;

                if needs_new_scope {
                    scopes.push(SubmitScope {
                        tasks: vec![batch.tasks],
                        //barriers: vec![],
                        signals: batch.signal.unwrap_or(0),
                        waits: batch.waits,
                    });
                } else {
                    let scope = scopes.last_mut().unwrap();
                    scope.tasks.push(batch.tasks);
                    scope.signals = batch.signal.unwrap_or(0);
                }
            }

            scopes
        })
    }
}

fn queue_from_index(i: usize) -> QueueType {
    return match i {
        0 => QueueType::Graphics,
        1 => QueueType::Transfer,
        2 => QueueType::Compute,
        _ => panic!(),
    };
}

#[cfg(test)]
mod test {
    use super::*;

    struct FrameData {}

    struct Resources {}

    #[test]
    fn test() {
        let mut builder = TaskGraphBuilder::<FrameData, Resources>::new();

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
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "Depth",
                queue_type: QueueType::Graphics,
                attachments: vec![Attachment::Image {
                    image: gbuffer_depth,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_WRITE,
                    layout: ImageLayout::DepthStencilAttachment,
                }],
            },
            |_, _, _| {},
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
            |_, _, _| {},
        );

        //builder.present(gbuffer_depth);

        builder.compile();
    }

    #[test]
    fn complex_graph_test() {
        let mut builder = TaskGraphBuilder::<FrameData, Resources>::new();

        let shadow_map = builder.add_transient_image(ImageDescription::default());
        let depth = builder.add_transient_image(ImageDescription::default());
        let gbuffer_a = builder.add_transient_image(ImageDescription::default());
        let gbuffer_b = builder.add_transient_image(ImageDescription::default());
        let lighting_out = builder.add_transient_image(ImageDescription::default());
        let post_fx = builder.add_transient_image(ImageDescription::default());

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
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "Culling",
                queue_type: QueueType::Compute,
                attachments: vec![Attachment::Image {
                    image: depth,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_WRITE,
                    layout: ImageLayout::General,
                }],
            },
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "GBuffer",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    // writes
                    Attachment::Image {
                        image: gbuffer_a,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::ColorAttachment,
                    },
                    Attachment::Image {
                        image: gbuffer_b,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::ColorAttachment,
                    },
                    // reads
                    Attachment::Image {
                        image: depth,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::General,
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
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "Lighting",
                queue_type: QueueType::Compute,
                attachments: vec![
                    Attachment::Image {
                        image: gbuffer_a,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::General,
                    },
                    Attachment::Image {
                        image: gbuffer_b,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::General,
                    },
                    Attachment::Image {
                        image: lighting_out,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::General,
                    },
                ],
            },
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "PostFX",
                queue_type: QueueType::Graphics,
                attachments: vec![
                    Attachment::Image {
                        image: lighting_out,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_READ,
                        layout: ImageLayout::General,
                    },
                    Attachment::Image {
                        image: post_fx,
                        image_view_desc: ImageViewDescription::default(),
                        stage: PipelineStage::TOP_OF_PIPE,
                        access: AccessType::SHADER_WRITE,
                        layout: ImageLayout::ColorAttachment,
                    },
                ],
            },
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "UI",
                queue_type: QueueType::Graphics,
                attachments: vec![Attachment::Image {
                    image: post_fx,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_READ,
                    layout: ImageLayout::ColorAttachment,
                }],
            },
            |_, _, _| {},
        );

        builder.compile();
    }

    #[test]
    fn non_adjacent_dependency_test() {
        let mut builder = TaskGraphBuilder::<FrameData, Resources>::new();

        let img = builder.add_transient_image(ImageDescription::default());

        builder.add_task(
            TaskDescription {
                name: "A",
                queue_type: QueueType::Graphics,
                attachments: vec![Attachment::Image {
                    image: img,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_WRITE,
                    layout: ImageLayout::General,
                }],
            },
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "B",
                queue_type: QueueType::Graphics,
                attachments: vec![],
            },
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "D",
                queue_type: QueueType::Compute,
                attachments: vec![Attachment::Image {
                    image: img,
                    image_view_desc: ImageViewDescription::default(),
                    stage: PipelineStage::TOP_OF_PIPE,
                    access: AccessType::SHADER_READ,
                    layout: ImageLayout::General,
                }],
            },
            |_, _, _| {},
        );

        builder.add_task(
            TaskDescription {
                name: "C",
                queue_type: QueueType::Compute,
                attachments: vec![],
            },
            |_, _, _| {},
        );

        builder.compile();
    }
}
