use crate::utils::taskgraph::resources::TaskGraphResourcePool;

use super::{executable::TaskGraphInterface, resources::Attachment};

pub struct Pass {
    pub name: &'static str,
    pub attachments: Vec<Attachment>,
    pub exec: Box<dyn Fn(&mut TaskGraphInterface)>,
}

pub struct TaskGraphBuilder {
    passes: Vec<Pass>,
    resources: TaskGraphResourcePool,
}
