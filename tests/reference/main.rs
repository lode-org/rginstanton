//! Values computed by the GPRidge C++ units, reproduced by this crate.
//!
//! `README.md` says how the numbers in the `.txt` files were made and how
//! closely each unit agrees with them.
mod arcs;
mod bands;
mod baths;
mod determinants;
#[path = "../common/gaussian_process.rs"]
mod gaussian_process;
mod geodesics;
mod gp;
mod paths;
mod rates;
mod read;
mod ring_rates;
mod segments;
