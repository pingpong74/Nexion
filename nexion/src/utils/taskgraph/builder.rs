use gpu_allocator::vulkan::AllocationCreateDesc;
use smallvec::{SmallVec, smallvec};

use super::*;
use crate::utils::taskgraph::{
    TaskDescription,
    resources::{ImageViewPool, Lifetime, TaskGraphResourcePool},
};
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
    device: Device,
    frames_in_flight: usize,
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
    pub(crate) kind: ResourceKind,
    pub(crate) resource_index: usize,
    pub(crate) groups: Vec<AccessGroup>,
}

struct Timelines {
    timelines: Vec<ResourceTimeline>,
    image_to_timeline: Vec<Option<usize>>,
    buffer_to_timeline: Vec<Option<usize>>,
}

// the barriers are to be ran before the task call back
// however, we need to check specefically if signal present is true, if it is true we will manually run a barrier to transition the swapchain image to PresentSrc
#[derive(Debug)]
struct Batch {
    signal: Option<u64>,
    signal_stage: PipelineStage,
    waits: Vec<TimelineWait>,
    tasks: Vec<usize>,
    global_index: usize,

    wait_acquire: bool,
    signal_present: bool,

    img_barriers: Vec<TaskImageBarrier>,
    memory_barriers: Vec<MemoryBarrier>,
}

impl Batch {
    fn new(global_index: usize) -> Batch {
        return Batch {
            signal: None,
            signal_stage: PipelineStage::NONE,
            waits: vec![],
            tasks: vec![],
            global_index: global_index,
            wait_acquire: false,
            signal_present: false,
            memory_barriers: vec![],
            img_barriers: vec![],
        };
    }
}

// future note:
// probably split the tasks using present and acqiure semaphores as well.
// functions affected: assign_present_flags and build_submit_scopes

impl<FD, R> TaskGraphBuilder<FD, R> {
    pub fn new(device: &Device, frames_in_flight: usize) -> TaskGraphBuilder<FD, R> {
        return TaskGraphBuilder {
            tasks: vec![],
            resources: TaskGraphResourcePool::new(frames_in_flight),
            present_info: None,
            device: device.clone(),
            frames_in_flight: frames_in_flight,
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
            swapchain_img: img,
            pre_signal_present_barrier: TaskImageBarrier {
                // this stuff is fixed regradless of last batch
                image_id: img,
                dst_stage: PipelineStage::BOTTOM_OF_PIPE,
                dst_access: AccessType::NONE,
                new_layout: ImageLayout::PresentSrc,
                // fill this info during assign present shit
                old_layout: ImageLayout::Undefined,
                src_access: AccessType::NONE,
                src_stage: PipelineStage::NONE,
                subresources: ImageSubresources::default(),
            },
            present_semaphore: Semaphore::null(),
            wait_semaphore: Semaphore::null(),
            fence: Fence::null(),
        });
    }

    // these resources are used in memory aliasing
    pub fn add_transient_image(&mut self, info: ImageDescription) -> TaskGraphImageId {
        return self.resources.add_transient_image(info);
    }

    pub fn add_transient_buffer(&mut self, buffer_desc: BufferDescription) -> TaskGraphBufferId {
        return self.resources.add_transient_buffer(buffer_desc);
    }

    // external resources, different resources per frame.
    pub fn add_per_frame_external_image(&mut self, images: &[ImageId]) -> TaskGraphImageId {
        return self.resources.add_per_frame_external_image(images);
    }

    pub fn add_per_frame_external_buffer(&mut self, buffers: &[BufferId]) -> TaskGraphBufferId {
        return self.resources.add_per_frame_external_buffer(buffers);
    }

    // external resources, same per frame
    pub fn add_external_image(&mut self, image: ImageId) -> TaskGraphImageId {
        return self.resources.add_external_image(image);
    }

    pub fn add_external_buffer(&mut self, buffer: BufferId) -> TaskGraphBufferId {
        return self.resources.add_external_buffer(buffer);
    }

    // owned by tg, not used for memory aliasing
    pub fn add_persistent_image(&mut self, info: ImageDescription) -> TaskGraphImageId {
        let mut images = Vec::with_capacity(self.frames_in_flight);

        for _ in 0..self.frames_in_flight {
            images.push(self.device.create_image(&info));
        }

        return self.resources.add_persistent_image(images);
    }

    pub fn add_persistent_buffer(&mut self, buffer_desc: BufferDescription) -> TaskGraphBufferId {
        let mut buffers = Vec::with_capacity(self.frames_in_flight);

        for _ in 0..self.frames_in_flight {
            buffers.push(self.device.create_buffer(&buffer_desc));
        }

        return self.resources.add_persistent_buffer(buffers);
    }

    pub fn compile(mut self, resources: R) -> ExecutableTaskGraph<FD, R> {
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

        // mem aliasing
        let (mut mem_blocks, mem_info) = self.alias_memory(&timelines);

        visualize_aliasing(&mem_blocks[0], &mem_info);

        let mut per_queue_batches = self.get_per_queue_batches(&global_task_ordering, &adj_list);
        self.generate_barriers(&timelines, &mut per_queue_batches);

        if self.present_info.is_some() {
            self.assign_present_flags(&timelines, &mut per_queue_batches);
        }

        let submit_scopes = Self::build_submit_scopes(per_queue_batches);
        self.print_submit_scopes(&submit_scopes);

        let mut image_view_pool = ImageViewPool::new();

        for task in &self.tasks {
            for attachment in &task.attachments {
                match attachment {
                    Attachment::Image {
                        image,
                        image_view_desc,
                        ..
                    } => {
                        let image = self.resources.image(image);

                        if image.images[0] == ImageId::null() {
                            continue;
                        }

                        for image in &image.images {
                            if image_view_pool.get(*image, *image_view_desc).is_none() {
                                let view = self.device.create_image_view(*image, image_view_desc);
                                image_view_pool.add(*image, *image_view_desc, view);
                            }
                        }
                    }
                    _ => continue,
                }
            }
        }

        let mut per_frame_data: SmallVec<[PerFrameData; 3]> = smallvec![];

        for f in 0..self.frames_in_flight {
            per_frame_data.push(PerFrameData {
                command_recorders: [self.device.create_command_recorder(QueueType::Graphics), self.device.create_command_recorder(QueueType::Transfer), self.device.create_command_recorder(QueueType::Compute)],
                queue_semaphores: [self.device.create_timeline_semaphore(), self.device.create_timeline_semaphore(), self.device.create_timeline_semaphore()],
                last_signaled_values: [0; 3],
                transient_memory_blocks: std::mem::take(&mut mem_blocks[f]).map(Some), // this is a Vec<[T; N]>, I want to turn it into Vec<[Option<T>; N], Here T is not clone
            });
        }

        return ExecutableTaskGraph {
            resource_pool: self.resources,
            resources: resources,
            image_view_pool: image_view_pool,
            submits: submit_scopes,
            tasks: self.tasks,
            present_info: self.present_info,
            update_views: false,
            per_frame_data: per_frame_data,
            curr_frame: 0,
            device: self.device,
        };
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

    fn print_submit_scopes(&self, submit_scopes: &[Vec<SubmitScope>; 3]) {
        for q in 0..3 {
            if submit_scopes[q].is_empty() {
                continue;
            }

            println!("{:#?}", queue_from_index(q));

            for scope in &submit_scopes[q] {
                println!("{:#?}", scope);
            }

            println!();
        }
    }

    #[allow(unused)]
    fn print_submit_scopes_minimal(&self, submit_scopes: &[Vec<SubmitScope>; 3]) {
        for q in 0..3 {
            if submit_scopes[q].is_empty() {
                continue;
            }

            println!("=== {:?} ===", queue_from_index(q));

            for (scope_i, scope) in submit_scopes[q].iter().enumerate() {
                println!("  Scope {}:", scope_i);

                // Print batches as a chain
                print!("    ");
                for (batch_i, batch) in scope.batches.iter().enumerate() {
                    print!("[");

                    for (i, &task_idx) in batch.tasks.iter().enumerate() {
                        print!("{}", self.tasks[task_idx].name);

                        if i + 1 < batch.tasks.len() {
                            print!(", ");
                        }
                    }

                    print!("]");

                    if batch_i + 1 < scope.batches.len() {
                        print!(" -> ");
                    }
                }
                println!();

                // Waits
                if !scope.waits.is_empty() {
                    println!("    waits:");
                    for wait in &scope.waits {
                        println!("      {:?}", wait);
                    }
                }

                // Signals
                println!("    signals: {} @ {:?}", scope.signals, scope.signal_stage);

                if scope.wait_acquire {
                    println!("    wait_acquire");
                }

                if scope.signal_present {
                    println!("    signal_present");
                }

                println!();
            }

            println!();
        }
    }

    // looks at lifetimes and gruops tasks togther per resources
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
                                kind: ResourceKind::Image,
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
                                kind: ResourceKind::Buffer,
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
            buffer_to_timeline,
        };
    }

    // should i not merge when queues are different??
    // not merging creates over sync...
    fn push_to_timeline(timeline: &mut ResourceTimeline, stage: PipelineStage, access: crate::AccessType, layout: ImageLayout, queue: crate::QueueType, member: GroupMember) {
        // I mean, we should just merge even diffrent types of reads too
        let can_merge = timeline.groups.last().map_or(false, |last| {
            let both_readonly = !last.access.is_write() && !access.is_write();
            let same_layout = last.layout == layout;
            //let same_queue = last.queue == queue;
            both_readonly && same_layout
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

    fn alias_memory(&mut self, timeline: &Timelines) -> (SmallVec<[[TransientMemoryBlock; 3]; 3]>, [Vec<TransientMemoryInfo>; 3]) {
        //GpuOnly, CpuToGpu, GpuToCpu
        let mut res_heaps = [Vec::new(), Vec::new(), Vec::new()];
        let mut transient_resource_heaps: SmallVec<[[TransientMemoryBlock; 3]; 3]> = smallvec![];

        // create images, calculate lifetime and put them in the correct memory bucket
        for (i, image) in self.resources.images.iter_mut().enumerate() {
            let desc = match &image.lifetime {
                Lifetime::Transient => image.transient_desc,
                _ => continue,
            };

            let mut requirements = vk::MemoryRequirements::default();

            image.images.iter_mut().for_each(|img_id| {
                let (id, req) = self.device.inner_device.create_image_no_alloc(&desc);
                requirements = req;
                img_id.id = id.id;
            });

            let index = match desc.memory_type.to_vk_flag() {
                MemoryLocation::GpuOnly => 0,
                MemoryLocation::CpuToGpu => 1,
                MemoryLocation::GpuToCpu => 2,
                _ => panic!("Not supported Unknown type!!"),
            };

            let tl_idx = timeline.image_to_timeline[i].expect("Transient image missing timeline");
            let tl = &timeline.timelines[tl_idx];

            res_heaps[index].push(TransientMemoryInfo {
                requirements: requirements,
                offset: 0,
                res_kind: ResourceKind::Image,
                res_idx: i,
                start_step: tl.groups.first().unwrap().batch_index,
                end_step: tl.groups.last().unwrap().batch_index,
            });
        }

        // create buffers, calculate lifetime and put them into the correct memory bucket
        for (i, buffer) in self.resources.buffers.iter_mut().enumerate() {
            let desc = match &buffer.lifetime {
                Lifetime::Transient => buffer.transient_desc,
                _ => continue,
            };

            let mut requirements = vk::MemoryRequirements::default();

            buffer.buffers.iter_mut().for_each(|buffer_id| {
                let (id, req) = self.device.inner_device.create_buffer_no_alloc(&desc);
                requirements = req;
                buffer_id.id = id.id;
            });

            let index = match desc.memory_type.to_vk_flag() {
                MemoryLocation::GpuOnly => 0,
                MemoryLocation::CpuToGpu => 1,
                MemoryLocation::GpuToCpu => 2,
                _ => panic!("Not supported Unknown type!!"),
            };

            let tl_idx = timeline.buffer_to_timeline[i].expect("Transient buffer missing timeline");
            let tl = &timeline.timelines[tl_idx];

            let start = tl.groups.first().unwrap().batch_index;
            let end = tl.groups.last().unwrap().batch_index;

            res_heaps[index].push(TransientMemoryInfo {
                requirements: requirements,
                offset: 0,
                res_kind: ResourceKind::Buffer,
                res_idx: i,
                start_step: start,
                end_step: end,
            });
        }

        let a = AllocationCreateDesc {
            name: "Boom",
            requirements: vk::MemoryRequirements {
                alignment: 0,
                size: 0,
                memory_type_bits: 0,
            },
            location: MemoryLocation::Unknown,
            linear: false,
            allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
        };

        let mut ad = [a.clone(), a.clone(), a.clone()];

        // now  we can assign offsets to each resource in each heap
        for (i, heap) in res_heaps.iter_mut().enumerate() {
            if heap.is_empty() {
                continue;
            }

            heap.sort_by_key(|m| (m.start_step, std::cmp::Reverse(m.requirements.size)));

            let mut active: Vec<usize> = Vec::new();
            let mut free_list: Vec<(u64, u64)> = Vec::new();

            let mut heap_size: u64 = 0;
            let mut alignment: u64 = 1;
            let mut memory_bits: u32 = 0xFFFFFFFF;

            // the actual allocation algorithmmm
            for i in 0..heap.len() {
                let start = heap[i].start_step;

                let mut j = 0;
                while j < active.len() {
                    let idx = active[j];

                    if heap[idx].end_step < start {
                        free_list.push((heap[idx].offset, heap[idx].requirements.size));
                        active.swap_remove(j);
                    } else {
                        j += 1;
                    }
                }

                free_list.sort_by_key(|&(o, _)| o);

                let mut merged: Vec<(u64, u64)> = Vec::new();
                for (offset, size) in free_list.drain(..) {
                    if let Some(last) = merged.last_mut() {
                        if last.0 + last.1 == offset {
                            last.1 += size;
                            continue;
                        }
                    }
                    merged.push((offset, size));
                }
                free_list = merged;

                let size = heap[i].requirements.size;
                let align = heap[i].requirements.alignment;

                alignment = alignment.max(heap[i].requirements.alignment);
                memory_bits &= heap[i].requirements.memory_type_bits;

                let mut best_idx: Option<usize> = None;
                let mut best_waste = u64::MAX;

                for (k, &(free_offset, free_size)) in free_list.iter().enumerate() {
                    let aligned = align_up(free_offset, align);
                    let padding = aligned - free_offset;

                    if free_size >= padding + size {
                        let waste = free_size - (padding + size);

                        if waste < best_waste {
                            best_waste = waste;
                            best_idx = Some(k);
                        }
                    }
                }

                let mut reused = false;

                if let Some(k) = best_idx {
                    let (free_offset, free_size) = free_list[k];

                    let aligned = align_up(free_offset, align);
                    let padding = aligned - free_offset;

                    heap[i].offset = aligned;

                    let mut new_blocks = Vec::new();

                    if padding > 0 {
                        new_blocks.push((free_offset, padding));
                    }

                    let remaining = free_size - (padding + size);
                    if remaining > 0 {
                        new_blocks.push((aligned + size, remaining));
                    }

                    free_list.swap_remove(k);
                    free_list.extend(new_blocks);

                    reused = true;
                }

                if !reused {
                    heap_size = align_up(heap_size, align);
                    heap[i].offset = heap_size;
                    heap_size += size;
                }

                active.push(i);
            }

            assert!(memory_bits != 0);

            ad[i] = AllocationCreateDesc {
                name: "Task graph memory heap",
                requirements: vk::MemoryRequirements {
                    alignment: alignment,
                    size: heap_size,
                    memory_type_bits: memory_bits,
                },
                location: match i {
                    0 => MemoryLocation::GpuOnly,
                    1 => MemoryLocation::CpuToGpu,
                    2 => MemoryLocation::GpuToCpu,
                    _ => panic!("This shouldmt happen"),
                },
                linear: false,
                allocation_scheme: gpu_allocator::vulkan::AllocationScheme::GpuAllocatorManaged,
            };
        }

        // create memory for frames in flight
        for _ in 0..self.frames_in_flight {
            let mut trh = [
                TransientMemoryBlock {
                    memory: Allocation::default(),
                    size: 0,
                    mem_type: MemoryLocation::GpuOnly,
                },
                TransientMemoryBlock {
                    memory: Allocation::default(),
                    size: 0,
                    mem_type: MemoryLocation::CpuToGpu,
                },
                TransientMemoryBlock {
                    memory: Allocation::default(),
                    size: 0,
                    mem_type: MemoryLocation::GpuToCpu,
                },
            ];

            for i in 0..3 {
                if res_heaps[i].is_empty() {
                    continue;
                }

                trh[i] = TransientMemoryBlock {
                    memory: unsafe { self.device.inner_device.allocator.get().as_mut().unwrap().allocate(&ad[i]).expect("Failed to allocate memory on device") },
                    size: ad[i].requirements.size,
                    mem_type: match i {
                        0 => MemoryLocation::GpuOnly,
                        1 => MemoryLocation::CpuToGpu,
                        2 => MemoryLocation::GpuToCpu,
                        _ => panic!("??"),
                    },
                };
            }

            transient_resource_heaps.push(trh);
        }

        // bind all the memory nowww yayyyyyy
        for (i, heap) in res_heaps.iter().enumerate() {
            for mem_info in heap {
                match mem_info.res_kind {
                    ResourceKind::Buffer => unsafe {
                        let buffer = self.resources.buffer_mut(&TaskGraphBufferId {
                            index: mem_info.res_idx as u32,
                        });

                        buffer.transient_mem = mem_info.clone();

                        for (f, b_id) in buffer.buffers.iter().enumerate() {
                            let buffer = (&mut *self.device.inner_device.buffer_pool.get()).get_ref(b_id.id);

                            self.device.inner_device.handle.bind_buffer_memory(buffer.handle, transient_resource_heaps[f][i].memory.memory(), transient_resource_heaps[f][i].memory.offset() + mem_info.offset).expect("Failed to bind memory");
                        }
                    },
                    ResourceKind::Image => unsafe {
                        let image = self.resources.image_mut(&TaskGraphImageId {
                            index: mem_info.res_idx as u32,
                        });

                        image.transient_mem = mem_info.clone();

                        for (f, img_id) in image.images.iter().enumerate() {
                            let image = (&mut *self.device.inner_device.image_pool.get()).get_ref(img_id.id);

                            self.device.inner_device.handle.bind_image_memory(image.handle, transient_resource_heaps[f][i].memory.memory(), transient_resource_heaps[f][i].memory.offset() + mem_info.offset).expect("Failed to bind memory");
                        }
                    },
                };
            }
        }

        return (transient_resource_heaps, res_heaps);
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
        /*for src_queue in 0..3 {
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

                            let dst_stages = self.batch_stages(dst_batch);

                            per_queue_batches[other_queue][other_batch_index].waits.push(TimelineWait {
                                signal: queue_signal + 1,
                                queue_type: queue_from_index(src_queue),
                                pipeline_stage: dst_stages,
                            });
                        }
                    }

                    if is_waited_on {
                        queue_signal += 1;

                        let sig = self.batch_stages(&per_queue_batches[src_queue][src_batch_index]);
                        per_queue_batches[src_queue][src_batch_index].signal = Some(queue_signal);
                        per_queue_batches[src_queue][src_batch_index].signal_stage = sig;
                    }
                }
            }
        } */

        for src_queue in 0..3 {
            let mut queue_signal = 0;

            for src_batch_index in 0..per_queue_batches[src_queue].len() {
                let mut batch_needs_signal = false;

                for other_queue in 0..3 {
                    if other_queue == src_queue {
                        continue;
                    }

                    for other_batch_index in 0..per_queue_batches[other_queue].len() {
                        let src_batch = &per_queue_batches[src_queue][src_batch_index];
                        let dst_batch = &per_queue_batches[other_queue][other_batch_index];

                        if dst_batch.global_index == src_batch.global_index + 1 && batches_have_dependency(src_batch, dst_batch, &adj_list) {
                            batch_needs_signal = true;

                            let dst_stages = self.batch_stages(dst_batch);

                            per_queue_batches[other_queue][other_batch_index].waits.push(TimelineWait {
                                signal: queue_signal + 1,
                                queue_type: queue_from_index(src_queue),
                                pipeline_stage: dst_stages,
                            });
                        }
                    }
                }

                if batch_needs_signal {
                    queue_signal += 1;

                    let sig = self.batch_stages(&per_queue_batches[src_queue][src_batch_index]);
                    per_queue_batches[src_queue][src_batch_index].signal = Some(queue_signal);
                    per_queue_batches[src_queue][src_batch_index].signal_stage = sig;
                }
            }
        }

        return per_queue_batches;
    }

    fn batch_stages(&self, batch: &Batch) -> PipelineStage {
        let stage = batch
            .tasks
            .iter()
            .flat_map(|&t| self.tasks[t].attachments.iter())
            .map(|a| match a {
                Attachment::Image { stage, .. } => *stage,
                Attachment::Buffer { stage, .. } => *stage,
            })
            .fold(PipelineStage::empty(), |acc, s| acc | s);

        if stage == PipelineStage::NONE { PipelineStage::ALL_COMMANDS } else { stage }
    }

    // future note:
    // probably split the tasks using present and acqiure semaphores as well.
    fn assign_present_flags(&mut self, timelines: &Timelines, per_queue_batches: &mut [Vec<Batch>; 3]) {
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

            b.img_barriers.push(TaskImageBarrier {
                src_stage: PipelineStage::TOP_OF_PIPE,
                src_access: AccessType::NONE,
                old_layout: ImageLayout::Undefined, // maybe make this undefined.....
                dst_stage: first_group.stage,
                dst_access: first_group.access,
                new_layout: first_group.layout,
                image_id: present_info.swapchain_img,
                subresources: self.get_img_view_from_group(first_group).subresources,
            });
        }

        let last_queue = last_group.queue as usize;
        if let Some(b) = per_queue_batches[last_queue].iter_mut().find(|b| b.global_index == last_batch_i) {
            b.signal_present = true;

            let subresources = self.get_img_view_from_group(last_group).subresources;

            // manually run the required barrier
            let present_info = self.present_info.as_mut().unwrap();

            present_info.pre_signal_present_barrier.old_layout = last_group.layout;
            present_info.pre_signal_present_barrier.src_access = last_group.access;
            present_info.pre_signal_present_barrier.src_stage = last_group.stage;
            present_info.pre_signal_present_barrier.subresources = subresources;
        }
    }

    // for generation of barriers, look at the time line and insert barrier between last use and current use.
    // so for each tasks execution i will need to first do all barriers and then exec the task
    fn generate_barriers(&mut self, timelines: &Timelines, per_queue_batches: &mut [Vec<Batch>; 3]) {
        fn find_batch_mut<'a>(per_queue_batches: &'a mut [Vec<Batch>; 3], queue: QueueType, batch_index: u32) -> Option<&'a mut Batch> {
            per_queue_batches[queue as usize].iter_mut().find(|b| b.global_index == batch_index as usize)
        }

        for timeline in &timelines.timelines {
            if timeline.groups.len() < 2 {
                continue;
            }

            match timeline.kind {
                ResourceKind::Image => {
                    let first = timeline.groups.first().unwrap();
                    let last = timeline.groups.last().unwrap();

                    let old_layout = if self.resources.images[timeline.resource_index].lifetime == Lifetime::Transient { ImageLayout::Undefined } else { last.layout };

                    // frame-wrap barrier: last frame's layout -> this frame's first access
                    if let Some(batch) = find_batch_mut(per_queue_batches, first.queue, first.batch_index) {
                        batch.img_barriers.push(TaskImageBarrier {
                            src_stage: last.stage,
                            src_access: last.access,
                            old_layout: old_layout,
                            dst_stage: first.stage,
                            dst_access: first.access,
                            new_layout: first.layout,
                            image_id: TaskGraphImageId {
                                index: timeline.resource_index as u32,
                            },
                            subresources: self.get_img_view_from_group(first).subresources,
                        });
                    }

                    // mid-frame transitions
                    for pair in timeline.groups.windows(2) {
                        let src = &pair[0];
                        let dst = &pair[1];

                        if let Some(batch) = find_batch_mut(per_queue_batches, dst.queue, dst.batch_index) {
                            if src.layout == dst.layout {
                                // no layout transition needed, cheaper memory barrier is enough
                                batch.memory_barriers.push(MemoryBarrier {
                                    src_stage: src.stage,
                                    src_access: src.access,
                                    dst_stage: dst.stage,
                                    dst_access: dst.access,
                                });
                            } else {
                                batch.img_barriers.push(TaskImageBarrier {
                                    src_stage: src.stage,
                                    src_access: src.access,
                                    old_layout: src.layout,
                                    dst_stage: dst.stage,
                                    dst_access: dst.access,
                                    new_layout: dst.layout,
                                    image_id: TaskGraphImageId {
                                        index: timeline.resource_index as u32,
                                    },
                                    subresources: self.get_img_view_from_group(dst).subresources,
                                });
                            }
                        }
                    }
                }

                ResourceKind::Buffer => {
                    for pair in timeline.groups.windows(2) {
                        let src = &pair[0];
                        let dst = &pair[1];

                        if let Some(batch) = find_batch_mut(per_queue_batches, dst.queue, dst.batch_index) {
                            batch.memory_barriers.push(MemoryBarrier {
                                src_stage: src.stage,
                                src_access: src.access,
                                dst_stage: dst.stage,
                                dst_access: dst.access,
                            });
                        }
                    }
                }
            }
        }
    }

    fn get_img_view_from_group<'a>(&'a self, group: &AccessGroup) -> ImageViewDescription {
        return match &self.tasks[group.members[0].task_index].attachments[group.members[0].attachment_index] {
            Attachment::Image {
                image_view_desc,
                ..
            } => *image_view_desc,
            Attachment::Buffer { .. } => panic!("expected image attachment"),
        };
    }

    fn build_submit_scopes(per_queue_batches: [Vec<Batch>; 3]) -> [Vec<SubmitScope>; 3] {
        per_queue_batches.map(|batches| {
            let mut scopes: Vec<SubmitScope> = vec![];

            for batch in batches {
                let needs_new_scope = scopes.is_empty() || !batch.waits.is_empty() || scopes.last().unwrap().signals != 0 || batch.wait_acquire || batch.signal_present;

                if needs_new_scope {
                    scopes.push(SubmitScope {
                        batches: vec![CompiledBatch {
                            tasks: batch.tasks,
                            img_barriers: batch.img_barriers,
                            memory_barriers: batch.memory_barriers,
                        }],
                        signals: batch.signal.unwrap_or(0),
                        signal_stage: batch.signal_stage,
                        waits: batch.waits,
                        wait_acquire: batch.wait_acquire,
                        signal_present: batch.signal_present,
                    });
                } else {
                    let scope = scopes.last_mut().unwrap();

                    scope.batches.push(CompiledBatch {
                        tasks: batch.tasks,
                        img_barriers: batch.img_barriers,
                        memory_barriers: batch.memory_barriers,
                    });
                    scope.signal_stage = batch.signal_stage;
                    scope.signals = batch.signal.unwrap_or(0);
                    scope.wait_acquire |= batch.wait_acquire;
                    scope.signal_present |= batch.signal_present;
                }
            }

            scopes
        })
    }
}

fn align_up(x: u64, align: u64) -> u64 {
    debug_assert!(align.is_power_of_two());
    return (x + align - 1) & !(align - 1);
}

fn visualize_aliasing(heaps: &[TransientMemoryBlock; 3], res_heaps: &[Vec<TransientMemoryInfo>; 3]) {
    let heap_names = ["GpuOnly", "CpuToGpu", "GpuToCpu"];

    for heap_idx in 0..3 {
        let heap = &heaps[heap_idx];
        let resources = &res_heaps[heap_idx];

        if resources.is_empty() {
            continue;
        }

        println!("\n╔══════════════════════════════════════════════════════╗");
        println!("║  Heap: {:10}  total size: {:10} bytes        ║", heap_names[heap_idx], heap.size);
        println!("╚══════════════════════════════════════════════════════╝");

        // --- 1. Memory Layout View (horizontal bar per resource) ---
        println!("\n  [Memory Layout]  (each char ≈ {} bytes)", (heap.size / 60).max(1));

        let bar_width: u64 = 60;
        let scale = heap.size.max(1);

        let mut sorted = resources.to_vec();
        sorted.sort_by_key(|r| r.offset);

        for res in &sorted {
            let start_char = (res.offset * bar_width / scale) as usize;
            let end_char = ((res.offset + res.requirements.size) * bar_width / scale).max(start_char as u64 + 1) as usize;
            let end_char = end_char.min(bar_width as usize);

            let kind_char = match res.res_kind {
                ResourceKind::Image => 'I',
                ResourceKind::Buffer => 'B',
            };

            let mut bar = vec![' '; bar_width as usize];
            for c in start_char..end_char {
                bar[c] = kind_char;
            }
            // mark start/end explicitly
            bar[start_char] = '[';
            if end_char > start_char {
                bar[end_char - 1] = ']';
            }

            let bar_str: String = bar.into_iter().collect();
            println!("  {:?}[{}] offset={:8} size={:8}  |{}|  steps {}..{}", res.res_kind, res.res_idx, res.offset, res.requirements.size, bar_str, res.start_step, res.end_step,);
        }

        // --- 2. Timeline View (which resources alive at each step) ---
        let max_step = resources.iter().map(|r| r.end_step).max().unwrap_or(0);
        let min_step = resources.iter().map(|r| r.start_step).min().unwrap_or(0);

        println!("\n  [Timeline]  steps {}..{}", min_step, max_step);

        // header
        print!("  step: ");
        for s in min_step..=max_step {
            print!("{:<4}", s);
        }
        println!();

        for res in &sorted {
            print!("  {:?}[{}]: ", res.res_kind, res.res_idx);
            for s in min_step..=max_step {
                if s >= res.start_step && s <= res.end_step {
                    print!("████");
                } else {
                    print!("    ");
                }
            }
            println!("  offset={} size={}", res.offset, res.requirements.size);
        }

        // --- 3. Correctness checks ---
        println!("\n  [Correctness Checks]");
        let mut errors = 0;

        // Check 1: no two resources with overlapping lifetimes overlap in memory
        for a in 0..resources.len() {
            for b in (a + 1)..resources.len() {
                let ra = &resources[a];
                let rb = &resources[b];

                let lifetimes_overlap = ra.start_step <= rb.end_step && rb.start_step <= ra.end_step;
                if !lifetimes_overlap {
                    continue;
                }

                let a_start = ra.offset;
                let a_end = ra.offset + ra.requirements.size;
                let b_start = rb.offset;
                let b_end = rb.offset + rb.requirements.size;

                let memory_overlaps = a_start < b_end && b_start < a_end;
                if memory_overlaps {
                    println!("  ❌ OVERLAP: {:?}[{}] (off={}, sz={}, steps {}..{}) overlaps {:?}[{}] (off={}, sz={}, steps {}..{})", ra.res_kind, ra.res_idx, ra.offset, ra.requirements.size, ra.start_step, ra.end_step, rb.res_kind, rb.res_idx, rb.offset, rb.requirements.size, rb.start_step, rb.end_step,);
                    errors += 1;
                }
            }
        }

        // Check 2: no resource exceeds heap bounds
        for res in resources {
            if res.offset + res.requirements.size > heap.size {
                println!("  ❌ OUT OF BOUNDS: {:?}[{}] offset={} + size={} > heap size={}", res.res_kind, res.res_idx, res.offset, res.requirements.size, heap.size);
                errors += 1;
            }
        }

        // Check 3: alignment respected
        for res in resources {
            let align = res.requirements.alignment;
            if align > 0 && res.offset % align != 0 {
                println!("  ❌ MISALIGNED: {:?}[{}] offset={} not aligned to {}", res.res_kind, res.res_idx, res.offset, align);
                errors += 1;
            }
        }

        if errors == 0 {
            println!("  ✅ All checks passed! No overlaps, no OOB, alignment ok.");
        } else {
            println!("  {} error(s) found.", errors);
        }

        // Check 4: utilization
        let used: u64 = resources.iter().map(|r| r.requirements.size).sum();
        let utilization = used as f64 / heap.size.max(1) as f64 * 100.0;
        println!("\n  Peak heap size:     {} bytes", heap.size);
        println!("  Sum of res sizes:   {} bytes", used);
        println!("  Aliasing savings:   {} bytes  ({:.1}% utilization without aliasing would be {:.1}x larger)", used.saturating_sub(heap.size), utilization, used as f64 / heap.size.max(1) as f64,);
    }
}
