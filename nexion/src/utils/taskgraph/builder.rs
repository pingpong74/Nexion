use super::{resources::*, *};

pub(crate) struct InnerTask {
    pub(crate) name: &'static str,
    pub(crate) attachments: Vec<Attachment>,
    pub(crate) queue_type: QueueType,
    pub(crate) exec: Box<dyn Fn(&mut TaskGraphInterface) + Send + Sync>,
}

pub struct TaskGraphBuilder {
    tasks: Vec<InnerTask>,
    resources: TaskGraphResourcePool,
}

impl TaskGraphBuilder {
    pub fn add_task<F: Fn(&mut TaskGraphInterface) + Send + Sync + 'static>(&mut self, task_desc: TaskDescription, callback: F) {
        self.tasks.push(InnerTask {
            name: task_desc.name,
            attachments: task_desc.attachments,
            queue_type: task_desc.queue_type,
            exec: Box::new(callback),
        });
    }

    pub fn add_external_image(&mut self) {}
}
