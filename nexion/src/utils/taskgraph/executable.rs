use super::{
    InnerTask, PresentInfo, SubmitScope,
    resources::{ImageViewPool, TaskGraphResourcePool},
};

pub struct ExecutableTaskGraph<FD, R> {
    pub(crate) resources: TaskGraphResourcePool,
    pub(crate) image_views: ImageViewPool,
    pub(crate) submits: [Vec<SubmitScope>; 3],
    pub(crate) tasks: Vec<InnerTask<FD, R>>,
    pub(crate) present_info: Option<PresentInfo>,
}

impl<FD, R> ExecutableTaskGraph<FD, R> {
    pub fn execute(&mut self) {}
}
