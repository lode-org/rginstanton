//! Evaluate the same geometry twice through a cached classical engine.
use ndarray::array;
use rginstanton::{PointSurface, rgpot::RgpotSurface};
use rgpot_core::engine::EnginePotential;
use std::{env, error::Error, fs, path::PathBuf};

fn main() -> Result<(), Box<dyn Error>> {
    let paths: Vec<PathBuf> = env::args_os().skip(1).map(PathBuf::from).collect();
    let [plugin, parameters, cache] = paths.as_slice() else {
        return Err("usage: rgpot_surface CLASSICAL_ENGINE BUILTIN_PARAMS CACHE".into());
    };
    // The user supplies an rgpot C ABI engine and its serialized configuration.
    let mut engine = unsafe { EnginePotential::load(plugin, &fs::read(parameters)?) }?;
    engine.set_cache(Some(cache))?;
    let surface = RgpotSurface::new(
        engine,
        vec![18, 18],
        [20., 0., 0., 0., 20., 0., 0., 0., 20.],
    )?;
    let coordinates = array![0., 0., 0., 4., 0., 0.];
    for _ in 0..2 {
        let (energy, gradient) = surface.eval(coordinates.view())?;
        println!("E = {energy} eV, gradient = {gradient} eV/Å");
    }
    let counts = surface.cache_counts()?;
    println!("{} computed, {} served", counts.computed, counts.served);
    Ok(())
}
