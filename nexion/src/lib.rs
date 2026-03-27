pub(crate) mod backend;
pub mod core;
pub mod definations;
pub mod utils;

use std::fs;
use std::path::Path;

pub use core::{commands::*, device::*, gpu_resources::*, instance::*, swapchain::*};
pub use definations::{commands::*, core::*, gpu_resources::*, pipelines::*};

// For copying the nexion.slang file to your directory.

const NEXION_SHADER: &str = include_str!("nexion.slang");

pub fn add_shader_directory(path: &str) {
    let dir = Path::new(path);
    if !dir.exists() {
        println!("Directory provied doesn't exist, attempting to create the directory");
        fs::create_dir_all(dir).expect("Failed to create the directory");
    }

    let output = dir.join("nexion.slang");
    fs::write(output, NEXION_SHADER).expect("Failed to write nexion.slang to the requested directory");
}

//Macros here
//
// Vertex macro

#[macro_export]
macro_rules! vertex {
    (
        $name:ident {
            input_rate: $rate:ident,
            $( $field:ident : $ty:ty ),* $(,)?
        }
    ) => {
        #[repr(C)]
        #[derive(Copy, Clone)]
        pub struct $name {
            $( pub $field: $ty, )*
        }

        impl $name {
            pub fn vertex_input_description() -> $crate::VertexInputDescription {
                use std::mem;
                use std::ptr;

                let mut location = 0u32;
                let mut attributes = Vec::new();
                // Create a "ghost" instance to calculate offsets
                let dummy = mem::MaybeUninit::<Self>::uninit();
                let base_ptr = dummy.as_ptr();
                $(
                    // Use addr_of! to find where the field would be in memory
                    // Safety: We never actually dereference/read the memory.
                    let field_offset = unsafe {
                        let field_ptr = ptr::addr_of!((*base_ptr).$field);
                        (field_ptr as usize - base_ptr as usize) as u32
                    };
                    attributes.push($crate::VertexAttribute {
                        location,
                        binding: 0,
                        format: <$ty as $crate::VertexFormat>::FORMAT,
                        offset: field_offset,
                    });
                    location += 1;
                )*

                let _ = location;

                $crate::VertexInputDescription {
                    bindings: vec![
                        $crate::VertexBinding {
                            binding: 0,
                            stride: mem::size_of::<Self>() as u32,
                            input_rate: $crate::VertexInputRate::$rate,
                        }
                    ],
                    attributes,
                }
            }
        }
    };
}

vertex!(Vert { input_rate: Vertex, t: f32, t2: [f32; 3] });
