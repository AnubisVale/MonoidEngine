#[test]
fn wgsl_validates() {
    let src = include_str!("../src/pbr.wgsl");
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
    let mut v = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty());
    v.validate(&m).unwrap_or_else(|e| panic!("{:?}", e));
    for ep in &m.entry_points { println!("entry: {:?} {:?}", ep.stage, ep.name); }
}
