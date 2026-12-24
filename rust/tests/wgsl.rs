fn check(name: &str, src: &str) {
    let m = naga::front::wgsl::parse_str(src)
        .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    );
    v.validate(&m).unwrap_or_else(|e| panic!("{name}: {:?}", e));
    for ep in &m.entry_points {
        println!("{name} entry: {:?} {:?}", ep.stage, ep.name);
    }
}

#[test]
fn wgsl_validates() {
    check("pbr.wgsl", include_str!("../shaders/pbr.wgsl"));
    check(
        "light_cull.wgsl",
        include_str!("../shaders/light_cull.wgsl"),
    );
    check("gi_hiz.wgsl", include_str!("../shaders/gi_hiz.wgsl"));
    check("gi_voxel.wgsl", include_str!("../shaders/gi_voxel.wgsl"));
    check(
        "gi_resolve.wgsl",
        include_str!("../shaders/gi_resolve.wgsl"),
    );
    check(
        "gi_composite.wgsl",
        include_str!("../shaders/gi_composite.wgsl"),
    );
}
