#![no_std]

// the feature `layout_for_ptr` has been stable since 1.99.0 and no longer requires an attribute to enable
// #![feature(layout_for_ptr)]

#![feature(allocator_ext)]
#![feature(ptr_alignment_type)]
#![feature(slice_ptr_get)]
#![feature(try_trait_v2)]

// To allow smart pointers to do things like `Box::new(dyn x)`
#![feature(coerce_unsized)]
#![feature(unsize)]

// To calculate the offset from DST in SharedInner
// #![feature(ptr_as_uninit)]
// #![feature(ptr_metadata)]

// We always pull in `std` during tests, because it's just easier
// to write tests when you can assume you're on a capable platform
#[cfg(test)]
extern crate std;

// We only use this for alloc::alloc::Global
extern crate alloc;

mod alloc_utils_;
mod owned_;
mod shared_;

pub use owned_::{Owned, XtMallocOwned};
pub use shared_::{Shared, Weak, XtMallocShared};

pub mod x_deps {
    pub use abs_mm;
    pub use atomex;
}
